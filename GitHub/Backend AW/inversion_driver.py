from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from config import Config
from data_loader import load_gravity_csv, load_mt_station_csv, load_all_edi, align_and_select_freq
from grid_builder import Grid2D, build_smoothness_first_order, active_mask_from_station_x
from forward_grav_qiang2023 import build_gravity_kernel, dpred_mgal
from inv_grav_linear import invert_density_contrast_lsqr, solve_gravity_tikhonov, solve_gravity_cgls_iter
from forward_mt_zhou_effective_gn import solve_mt_forward
from objective_joint import phi_gravity, phi_mt_from_arrays, phi_smooth, corr_map_phi_grad, cross_gradient_phi_grad
from utils_plot import save_gravity_curve, save_mt_panel, save_section, save_cm_scatter, save_xg_map, save_map_with_profile, save_convergence_plot

EPS = 1e-12

def _log(msg: str) -> None:
    print(msg, flush=True)

def _smooth2d(M: np.ndarray, steps: int = 1, strength: float = 0.2) -> np.ndarray:
    """
    Simple iterative neighbor-averaging smoother (no scipy dependency).
    strength in [0,1]: 0=no smoothing, 1=full neighbor average.
    """
    A = M.copy()
    nz, nx = A.shape
    for _ in range(max(0, int(steps))):
        B = A.copy()
        # 4-neighbor average
        B[1:-1, 1:-1] = 0.25 * (A[1:-1, :-2] + A[1:-1, 2:] + A[:-2, 1:-1] + A[2:, 1:-1])
        A = (1.0 - strength) * A + strength * B
    return A

def run_all(cfg: Config) -> None:
    root = Path(cfg.paths.root)
    out_root = root / cfg.paths.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    _log("[RUN] Loading data ...")
    gobs = load_gravity_csv(root / cfg.paths.gravity_csv)
    stations = load_mt_station_csv(root / cfg.paths.mt_station_csv, root / cfg.paths.gravity_csv)
    edi_map = load_all_edi(root / cfg.paths.edi_dir)

    _log(f"[DATA] Gravity: Ng={gobs.x_m.size}")
    _log(f"[DATA] Stations: N={len(stations)} | EDI loaded: N={len(edi_map)}")

    st_obs = [s for s in stations if s.station_id in edi_map]
    if len(st_obs) == 0:
        raise RuntimeError("No stations matched EDI IDs. Check MT Station Coordinate.csv ID column vs EDI DATAID/filename.")
    st_ids = [s.station_id for s in st_obs]

    # Build common frequency grid (robust)
    freq_hz, edi_use = align_and_select_freq(edi_map, st_ids, cfg.mt.max_freqs)
    _log(f"[DATA] MT freqs: used={freq_hz.size}")

    Ns = len(st_obs); Nf = freq_hz.size
    obs_te_rhoa = np.zeros((Ns, Nf)); obs_tm_rhoa = np.zeros((Ns, Nf))
    obs_te_ph   = np.zeros((Ns, Nf)); obs_tm_ph   = np.zeros((Ns, Nf))
    stx = np.zeros(Ns)
    for i, s in enumerate(st_obs):
        o = edi_use[s.station_id]
        obs_te_rhoa[i, :] = o.rhoa_TE
        obs_tm_rhoa[i, :] = o.rhoa_TM
        obs_te_ph[i, :]   = o.ph_TE_deg
        obs_tm_ph[i, :]   = o.ph_TM_deg
        stx[i] = s.x_m - gobs.x0_orig  # align to gravity x=0

    # Grid & operators
    grid = Grid2D(nx=cfg.grid.nx, nz=cfg.grid.nz, dx=cfg.grid.dx, dz=cfg.grid.dz)
    x_edges = grid.x_edges()
    z_edges = grid.z_edges()
    # Smoothness matrices
    D_grav = build_smoothness_first_order(cfg.grid.nx, cfg.grid.nz, cfg.grid.dx, cfg.grid.dz, alpha_x=1.0, alpha_z=1.0)
    D_mt = build_smoothness_first_order(cfg.grid.nx, cfg.grid.nz, cfg.grid.dx, cfg.grid.dz, alpha_x=cfg.mt.smooth_alpha_x, alpha_z=cfg.mt.smooth_alpha_z)

    # Gravity kernel cache
    cache_dir = out_root / "cache"
    cache_dir.mkdir(exist_ok=True)
    cache_path = cache_dir / f"grav_kernel_nx{cfg.grid.nx}_nz{cfg.grid.nz}_Ng{gobs.x_m.size}_W{int(cfg.grav.y_width_m)}.npz"
    _log("[KERNEL] Gravity kernel build/load ...")
    kernel = build_gravity_kernel(gobs.x_m, x_edges, z_edges, cfg.grav.y_width_m, cache_path=cache_path)
    _log(f"[KERNEL] Kz shape={kernel.Kz.shape} | finite={np.isfinite(kernel.Kz).all()}")

    # Depth weights implementation (Grav: boost deep structure)
    z_centers = grid.z_centers()
    depth_w_1d = (z_centers + cfg.grav.depth_weight_z0) ** (cfg.grav.depth_weight_beta / 2.0)
    depth_w_1d /= depth_w_1d[0]
    depth_weights = np.repeat(depth_w_1d, cfg.grid.nx)
    _log(f"[GRAV] Depth weighting (CORRECTED): beta={cfg.grav.depth_weight_beta}, max_w={depth_weights.max():.1e} at bottom")

    # Models
    m_den = np.full(grid.nC(), cfg.grav.rho0_gcc, dtype=float)
    m_res = np.full(grid.nC(), np.log10(cfg.mt.rho_bg_ohmm), dtype=float)

    # MT update mask (near stations)
    if getattr(cfg.mt, "active_all", False):
        active_mask = np.ones(grid.nC(), dtype=bool)
    else:
        active_mask = active_mask_from_station_x(grid, stx, cfg.mt.active_x_window_m, cfg.mt.coarsen_z)

    # Station -> nearest x-index mapping
    st_idx = {sid: int(np.argmin(np.abs(grid.x_centers() - x))) for sid, x in zip(st_ids, stx)}

    # outputs
    out_g = out_root / "01_single_gravity"; out_g.mkdir(exist_ok=True)
    out_m = out_root / "02_single_mt"; out_m.mkdir(exist_ok=True)
    out_j = out_root / "03_joint"; out_j.mkdir(exist_ok=True)

    # ---------------------
    # A) Single gravity
    # ---------------------
    _log("[STAGE] Single Gravity (Direct Tikhonov)")
    
    if getattr(gobs, 'x_raw_sorted', None) is not None:
         save_map_with_profile(out_g, gobs.x_raw_sorted, gobs.y_raw_sorted, gobs.cba_mgal, "Gravity Observation Map (Sorted)")
    
    # Detrend
    if cfg.grav.gravity_use_detrend:
        x = gobs.x_m.astype(float)
        x0 = float(x[0]); x1 = float(x[-1])
        x_scaled = (x - x0) / max(x1 - x0, 1.0)
        Atrend = np.vstack([np.ones_like(x_scaled), x_scaled]).T
        b0, b1 = np.linalg.lstsq(Atrend, gobs.cba_mgal, rcond=None)[0]
        trend = b0 + b1 * x_scaled
        g_obs_dt = gobs.cba_mgal - trend
        _log(f"[GRAV] Detrend ON: b0={b0:.3e} mGal, b1={b1:.3e} mGal")
    else:
        g_obs_dt = gobs.cba_mgal
        _log(f"[GRAV] Detrend OFF: Using RAW CBA for inversion.")

    Gz_mgal = kernel.Kz * 1e5
    alpha = cfg.grav.alpha_smooth
    _log(f"[GRAV] Solving with alpha={alpha}")

    max_iter_cgls = int(getattr(cfg.grav, "max_lsqr_iter", 100))
    yield_every = 5
    
    rms_history_g = []
    iter_history_g = []
    
    if cfg.plot.save_every_iter:
        save_gravity_curve(out_g, 0, gobs.x_m, g_obs_dt, np.zeros_like(g_obs_dt), 
                           title="Single Gravity (Iter 0)", dpi=cfg.plot.dpi)
        save_section(out_g, 0, x_edges, z_edges, m_den.reshape((cfg.grid.nz, cfg.grid.nx)),
                     title="Density (g/cc) Iter 0", cbar="density (g/cc)",
                     cmap=cfg.plot.cmap_gravity, vmin=cfg.plot.den_vmin, vmax=cfg.plot.den_vmax,
                     dpi=cfg.plot.dpi, fname="density")

    iterator = solve_gravity_cgls_iter(
        G=Gz_mgal,
        d_obs=g_obs_dt,
        D=D_grav,
        alpha=alpha,
        max_iter=max_iter_cgls,
        yield_every=yield_every,
        depth_weights=depth_weights
    )
    
    drho_final = np.zeros(grid.nC())
    
    for it_cgls, drho_curr_phys, rnorm_curr in iterator:
        m_den = cfg.grav.rho0_gcc + drho_curr_phys / 1000.0
        m_den = np.clip(m_den, cfg.grav.rho_min_gcc, cfg.grav.rho_max_gcc)
        drho_plot = (m_den - cfg.grav.rho0_gcc) * 1000.0
        
        _, gz_calc = dpred_mgal(kernel, drho_plot)
        phi_curr = phi_gravity(g_obs_dt, gz_calc, cfg.grav.sigma_mgal)
        rms = np.sqrt(phi_curr / len(g_obs_dt)) * cfg.grav.sigma_mgal
        
        rms_history_g.append(rms)
        iter_history_g.append(it_cgls)
        
        _log(f"[GRAV] CGLS Iter {it_cgls:03d} | Data Resid Norm={rnorm_curr:.3e} | Phi={phi_curr:.3e} | RMS={rms:.3f}")
        
        if cfg.plot.save_every_iter:
            save_gravity_curve(out_g, it_cgls, gobs.x_m, g_obs_dt, gz_calc,
                               title=f"Single Gravity (CGLS {it_cgls}) | RMS={rms:.2f}", dpi=cfg.plot.dpi)
            save_section(out_g, it_cgls, x_edges, z_edges, m_den.reshape((cfg.grid.nz, cfg.grid.nx)),
                         title=f"Density (g/cc) Iter {it_cgls}", cbar="density (g/cc)",
                         cmap=cfg.plot.cmap_gravity, vmin=cfg.plot.den_vmin, vmax=cfg.plot.den_vmax,
                         dpi=cfg.plot.dpi, fname="density")
        
        drho_final = drho_plot

    save_convergence_plot(out_g, iter_history_g, rms_history_g, ["Gravity RMS"], "Single Gravity Convergence", dpi=cfg.plot.dpi)
    _log(f"[GRAV] Finished CGLS Stage.")


    # ---------------------
    # B) Single MT
    # ---------------------
    _log("[STAGE] Single MT (effective-GN forward + implicit Jacobian)")
    
    for it in range(cfg.joint.n_iter_mt_single):
        pred = solve_mt_forward(freq_hz=freq_hz, st_idx=st_idx, log10_rho_model=m_res,
                                nx=cfg.grid.nx, nz=cfg.grid.nz, dz=cfg.grid.dz,
                                log10_rho_min=cfg.mt.log10_rho_min, log10_rho_max=cfg.mt.log10_rho_max)

        cal_te_rhoa = np.zeros((Ns, Nf)); cal_tm_rhoa = np.zeros((Ns, Nf))
        cal_te_ph   = np.zeros((Ns, Nf)); cal_tm_ph   = np.zeros((Ns, Nf))
        for i, sid in enumerate(st_ids):
            p = pred[sid]
            cal_te_rhoa[i, :] = p.rhoa_TE
            cal_tm_rhoa[i, :] = p.rhoa_TM
            cal_te_ph[i, :]   = p.ph_TE_deg
            cal_tm_ph[i, :]   = p.ph_TM_deg

        phi0 = phi_mt_from_arrays(
            obs_te_rhoa, obs_te_ph, obs_tm_rhoa, obs_tm_ph,
            cal_te_rhoa, cal_te_ph, cal_tm_rhoa, cal_tm_ph,
            cfg.mt.sigma_log10_rhoa, cfg.mt.sigma_phase_deg,
        )

        grad = np.zeros_like(m_res)
        m2d = m_res.reshape((cfg.grid.nz, cfg.grid.nx))
        zc = (np.arange(cfg.grid.nz) + 0.5) * cfg.grid.dz
        xc = grid.x_centers()
        Lx = float(getattr(cfg.mt, "geom_spread_m", 0.0))
        grad2d = grad.reshape((cfg.grid.nz, cfg.grid.nx))

        for istn, sid in enumerate(st_ids):
            ix = st_idx[sid]
            if Lx <= 0.0:
                wx = np.zeros(cfg.grid.nx, dtype=float); wx[ix] = 1.0
            else:
                dx = (xc - xc[ix])
                wx = np.exp(-0.5 * (dx / Lx) ** 2)
                wx = wx / (np.sum(wx) + EPS)
            col = m2d[:, ix]
            r_te = (np.log10(np.maximum(cal_te_rhoa[istn], 1e-12)) - np.log10(np.maximum(obs_te_rhoa[istn], 1e-12)))
            r_tm = (np.log10(np.maximum(cal_tm_rhoa[istn], 1e-12)) - np.log10(np.maximum(obs_tm_rhoa[istn], 1e-12)))
            r = (r_te + r_tm) * 0.5 / max(cfg.mt.sigma_log10_rhoa, 1e-6)
            rho_med = float(10.0 ** np.median(col))
            for fi, f in enumerate(freq_hz):
                delta = 503.0 * np.sqrt(max(rho_med, 1e-12) / max(f, 1e-12))
                w = np.exp(-zc / max(delta, 1.0))
                w = w / (np.sum(w) + EPS)
                grad_col = r[fi] * w 
                grad2d[:, :] += grad_col[:, None] * wx[None, :]

        phi_s, grad_s = phi_smooth(D_mt, m_res, alpha=1.0)
        gtot = grad + grad_s
        gtot[~active_mask] = 0.0

        m_res = m_res - cfg.mt.step * gtot
        m_res = np.clip(m_res, cfg.mt.log10_rho_min, cfg.mt.log10_rho_max)

        _log(f"[MT] it={it:02d} phi={phi0:.3e} | ||g||={np.linalg.norm(gtot):.3e} | phi_s={phi_s:.3e}")

        if cfg.plot.save_every_iter:
            save_mt_panel(out_m, it, st_ids, freq_hz, obs_te_rhoa, cal_te_rhoa, obs_tm_rhoa, cal_tm_rhoa,
                          obs_te_ph, cal_te_ph, obs_tm_ph, cal_tm_ph, dpi=cfg.plot.dpi)
            save_section(out_m, it, x_edges, z_edges, m_res.reshape((cfg.grid.nz, cfg.grid.nx)),
                         title="log10 Resistivity (ohm-m)", cbar="log10 rho",
                         cmap=cfg.plot.cmap_mt, vmin=cfg.plot.logr_vmin, vmax=cfg.plot.logr_vmax,
                         dpi=cfg.plot.dpi, fname="resistivity")


    # ---------------------
    # C) Joint-XG from scratch
    # ---------------------
    if getattr(cfg.joint, "run_xg_from_scratch", True) and cfg.joint.n_iter_joint > 0:
        _log("[STAGE] Joint-XG from scratch (simultaneous updates + data misfit + smoothness + cross-gradient)")
        out_jx = out_root / "04_joint_xg_from_scratch"
        out_jx.mkdir(exist_ok=True)

        m_den_j = np.full(grid.nC(), cfg.grav.rho0_gcc, dtype=float)
        m_res_j = np.full(grid.nC(), np.log10(cfg.mt.rho_bg_ohmm), dtype=float) 
        active_mask_j = np.ones(grid.nC(), dtype=bool)

        step_res = float(getattr(cfg.joint, "step_res", cfg.mt.step))
        den_xg_target = float(getattr(cfg.joint, "den_xg_target_deltamax", 0.005))
        step_den_xg_min = float(getattr(cfg.joint, "step_den_xg_min", 1e-8))
        step_den_xg_max = float(getattr(cfg.joint, "step_den_xg_max", 1e6))
        
        rms_hist_g = []
        iter_j_hist = []
        
        # Save Iter 0
        if cfg.plot.save_every_iter:
            drho_j0 = (m_den_j - cfg.grav.rho0_gcc) * 1000.0
            _, gz_0 = dpred_mgal(kernel, drho_j0)
            pred0 = solve_mt_forward(freq_hz=freq_hz, st_idx=st_idx, log10_rho_model=m_res_j,
                                     nx=cfg.grid.nx, nz=cfg.grid.nz, dz=cfg.grid.dz,
                                     log10_rho_min=cfg.mt.log10_rho_min, log10_rho_max=cfg.mt.log10_rho_max)
            cal_te_r0 = np.zeros((Ns, Nf)); cal_tm_r0 = np.zeros((Ns, Nf))
            cal_te_p0 = np.zeros((Ns, Nf)); cal_tm_p0 = np.zeros((Ns, Nf))
            for i, sid in enumerate(st_ids):
                p = pred0[sid]
                cal_te_r0[i, :] = p.rhoa_TE; cal_tm_r0[i, :] = p.rhoa_TM
                cal_te_p0[i, :] = p.ph_TE_deg; cal_tm_p0[i, :] = p.ph_TM_deg
                
            save_gravity_curve(out_jx, 0, gobs.x_m, g_obs_dt, gz_0, title="Joint Gravity (Iter 0)", dpi=cfg.plot.dpi)
            save_section(out_jx, 0, x_edges, z_edges, m_den_j.reshape((cfg.grid.nz, cfg.grid.nx)), title="Density 0", cbar="g/cc", cmap=cfg.plot.cmap_gravity, vmin=cfg.plot.den_vmin, vmax=cfg.plot.den_vmax, dpi=cfg.plot.dpi, fname="density")
            save_mt_panel(out_jx, 0, st_ids, freq_hz, obs_te_rhoa, cal_te_r0, obs_tm_rhoa, cal_tm_r0, obs_te_ph, cal_te_p0, obs_tm_ph, cal_tm_p0, dpi=cfg.plot.dpi)
            save_section(out_jx, 0, x_edges, z_edges, m_res_j.reshape((cfg.grid.nz, cfg.grid.nx)), title="Resistivity 0", cbar="log10", cmap=cfg.plot.cmap_mt, vmin=cfg.plot.logr_vmin, vmax=cfg.plot.logr_vmax, dpi=cfg.plot.dpi, fname="resistivity")

        for it in range(1, cfg.joint.n_iter_joint + 1):
            # Gravity: Direct Solve
            drho_j0 = (m_den_j - cfg.grav.rho0_gcc) * 1000.0
            _, gz_pre = dpred_mgal(kernel, drho_j0)
            r_g = g_obs_dt - gz_pre

            alpha_joint = cfg.grav.alpha_smooth

            dm_g, n_iter_g, rnorm_g = solve_gravity_tikhonov(
                G=Gz_mgal,
                d_obs=r_g,
                D=D_grav,
                alpha=alpha_joint,
                m0=drho_j0,
                depth_weights=depth_weights
            )
            
            drho_lsqr = drho_j0 + cfg.grav.relax_eta * dm_g
            m_den_lsqr = cfg.grav.rho0_gcc + drho_lsqr / 1000.0
            m_den_lsqr = np.clip(m_den_lsqr, cfg.grav.rho_min_gcc, cfg.grav.rho_max_gcc)

            # STABILIZATION: Force post-smoothing
            M = m_den_lsqr.reshape((cfg.grid.nz, cfg.grid.nx))
            M = _smooth2d(M, steps=1, strength=0.1)
            m_den_lsqr = M.ravel()

            # MT Forward
            pred = solve_mt_forward(freq_hz=freq_hz, st_idx=st_idx, log10_rho_model=m_res_j,
                                    nx=cfg.grid.nx, nz=cfg.grid.nz, dz=cfg.grid.dz,
                                    log10_rho_min=cfg.mt.log10_rho_min, log10_rho_max=cfg.mt.log10_rho_max)
            cal_te_rhoa = np.zeros((Ns, Nf)); cal_tm_rhoa = np.zeros((Ns, Nf))
            cal_te_ph   = np.zeros((Ns, Nf)); cal_tm_ph   = np.zeros((Ns, Nf))
            for i, sid in enumerate(st_ids):
                p = pred[sid]
                cal_te_rhoa[i, :] = p.rhoa_TE; cal_tm_rhoa[i, :] = p.rhoa_TM
                cal_te_ph[i, :] = p.ph_TE_deg; cal_tm_ph[i, :] = p.ph_TM_deg

            phi_mt = phi_mt_from_arrays(obs_te_rhoa, obs_te_ph, obs_tm_rhoa, obs_tm_ph, cal_te_rhoa, cal_te_ph, cal_tm_rhoa, cal_tm_ph, cfg.mt.sigma_log10_rhoa, cfg.mt.sigma_phase_deg)

            grad_mt = np.zeros_like(m_res_j)
            m2d = m_res_j.reshape((cfg.grid.nz, cfg.grid.nx))
            zc = (np.arange(cfg.grid.nz) + 0.5) * cfg.grid.dz
            xc = grid.x_centers()
            Lx = float(getattr(cfg.mt, "geom_spread_m", 0.0))
            grad2d = grad_mt.reshape((cfg.grid.nz, cfg.grid.nx))
            
            for istn, sid in enumerate(st_ids):
                ix = st_idx[sid]
                if Lx <= 0.0: wx = np.zeros(cfg.grid.nx); wx[ix] = 1.0
                else:
                     dx = (xc - xc[ix])
                     wx = np.exp(-0.5 * (dx / Lx) ** 2)
                     wx = wx / (np.sum(wx) + EPS)
                col = m2d[:, ix]
                r_te = (np.log10(np.maximum(cal_te_rhoa[istn], 1e-12)) - np.log10(np.maximum(obs_te_rhoa[istn], 1e-12)))
                r_tm = (np.log10(np.maximum(cal_tm_rhoa[istn], 1e-12)) - np.log10(np.maximum(obs_tm_rhoa[istn], 1e-12)))
                r = (r_te + r_tm) * 0.5 / max(cfg.mt.sigma_log10_rhoa, 1e-6)
                rho_med = float(10.0 ** np.median(col))
                for fi, f in enumerate(freq_hz):
                    delta = 503.0 * np.sqrt(max(rho_med, 1e-12) / max(f, 1e-12))
                    w = np.exp(-zc / max(delta, 1.0)); w /= (np.sum(w) + EPS)
                    grad2d[:, :] += (r[fi] * w)[:, None] * wx[None, :]

            phi_s_mt, g_s_mt = phi_smooth(D_mt, m_res_j, alpha=1.0)
            
            # XG
            phi_xg, gR_xg, gD_xg, tmap = cross_gradient_phi_grad(m_res_j, m_den_lsqr, cfg.grid.nx, cfg.grid.nz, cfg.grid.dx, cfg.grid.dz)
            
             # Joint Updates
            g_den_xg = cfg.joint.gamma_xg * gD_xg
            g_res = grad_mt + g_s_mt + cfg.joint.gamma_xg * gR_xg

            g_den_xg[~active_mask_j] = 0.0
            g_res[~active_mask_j] = 0.0

            gmax_xg = float(np.max(np.abs(g_den_xg)))
            if gmax_xg > 0.0:
                step_den_xg_eff = den_xg_target / (gmax_xg + 1e-30)
                step_den_xg_eff = float(np.clip(step_den_xg_eff, step_den_xg_min, step_den_xg_max))
            else:
                step_den_xg_eff = 0.0

            m_den_j = np.clip(m_den_lsqr - step_den_xg_eff * g_den_xg, cfg.grav.rho_min_gcc, cfg.grav.rho_max_gcc)
            m_res_j = np.clip(m_res_j - step_res * g_res, cfg.mt.log10_rho_min, cfg.mt.log10_rho_max)

            # Log
            drho_j = (m_den_j - cfg.grav.rho0_gcc) * 1000.0
            _, gz_cal = dpred_mgal(kernel, drho_j)
            phi_g = phi_gravity(g_obs_dt, gz_cal, cfg.grav.sigma_mgal)
            rms_g = np.sqrt(phi_g/len(g_obs_dt)) * cfg.grav.sigma_mgal
            rms_hist_g.append(rms_g)
            iter_j_hist.append(it)
            
            _log(f"[JOINT-XG] it={it:02d} phi_g={phi_g:.3e} RMS={rms_g:.2f} phi_mt={phi_mt:.3e} phi_xg={phi_xg:.3e}")

            if cfg.plot.save_every_iter:
                save_gravity_curve(out_jx, it, gobs.x_m, g_obs_dt, gz_cal, title=f"Joint-XG Gravity iter {it}", dpi=cfg.plot.dpi)
                save_mt_panel(out_jx, it, st_ids, freq_hz, obs_te_rhoa, cal_te_rhoa, obs_tm_rhoa, cal_tm_rhoa, obs_te_ph, cal_te_ph, obs_tm_ph, cal_tm_ph, dpi=cfg.plot.dpi)
                save_section(out_jx, it, x_edges, z_edges, m_den_j.reshape((cfg.grid.nz, cfg.grid.nx)), title="Density", cbar="g/cc", cmap=cfg.plot.cmap_gravity, vmin=cfg.plot.den_vmin, vmax=cfg.plot.den_vmax, dpi=cfg.plot.dpi, fname="density")
                save_section(out_jx, it, x_edges, z_edges, m_res_j.reshape((cfg.grid.nz, cfg.grid.nx)), title="Resistivity", cbar="log10", cmap=cfg.plot.cmap_mt, vmin=cfg.plot.logr_vmin, vmax=cfg.plot.logr_vmax, dpi=cfg.plot.dpi, fname="resistivity")
                save_xg_map(out_jx, it, x_edges, z_edges, tmap, dpi=cfg.plot.dpi, cmap=cfg.plot.cmap_gravity)
                save_cm_scatter(out_jx, it, m_res_j, m_den_j, dpi=cfg.plot.dpi)
        
        save_convergence_plot(out_jx, iter_j_hist, rms_hist_g, ["Gravity RMS"], "Joint Gravity Convergence", dpi=cfg.plot.dpi)

        # Export data for Orange Data Mining
        _log("[EXPORT] Creating CSV files for Orange Data Mining...")
        
        # Export Gravity-focused data (all grid cells)
        xc = grid.x_centers()
        zc = grid.z_centers()
        X_grid, Z_grid = np.meshgrid(xc, zc)
        X_flat = X_grid.ravel()
        Z_flat = Z_grid.ravel()
        Depth_flat = Z_flat.copy()
        
        df_gravity = pd.DataFrame({
            'X_m': X_flat,
            'Z_m': Z_flat,
            'Depth_m': Depth_flat,
            'Log10_Resistivity': m_res_j,
            'Density_gcc': m_den_j
        })
        csv_grav_path = out_jx / "data_for_orange_gravity.csv"
        df_gravity.to_csv(csv_grav_path, index=False)
        _log(f"[EXPORT] Saved: {csv_grav_path}")
        
        # Export MT-focused data (only near stations for cleaner clustering)
        # Use active mask to filter cells near stations
        if not getattr(cfg.mt, "active_all", False):
            mask_mt = active_mask_from_station_x(grid, stx, cfg.mt.active_x_window_m, cfg.mt.coarsen_z)
        else:
            mask_mt = np.ones(grid.nC(), dtype=bool)
        
        df_mt = pd.DataFrame({
            'X_m': X_flat[mask_mt],
            'Z_m': Z_flat[mask_mt],
            'Depth_m': Depth_flat[mask_mt],
            'Log10_Resistivity': m_res_j[mask_mt],
            'Density_gcc': m_den_j[mask_mt]
        })
        csv_mt_path = out_jx / "data_for_orange_mt.csv"
        df_mt.to_csv(csv_mt_path, index=False)
        _log(f"[EXPORT] Saved: {csv_mt_path}")

    _log("[DONE] Finished all stages")
