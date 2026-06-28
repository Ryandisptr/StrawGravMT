import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from config import make_config
from data_loader import load_gravity_csv, load_mt_station_csv, load_all_edi, align_and_select_freq
from grid_builder import Grid2D, build_smoothness_first_order, active_mask_from_station_x
from forward_grav_qiang2023 import build_gravity_kernel, dpred_mgal
from forward_mt_zhou_effective_gn import solve_mt_forward
from inv_grav_linear import solve_gravity_cgls_iter
from objective_joint import phi_gravity, phi_smooth, phi_mt_from_arrays

def run_lcurve_analysis():
    cfg = make_config()
    root = Path(cfg.paths.root)
    out_dir = root / "output" / "l_curve_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== L-Curve Analysis Started ===")

    # --- 1. Load Data & Setup (Same as main) ---
    print("[1/5] Loading Data...")
    gobs = load_gravity_csv(root / cfg.paths.gravity_csv)
    stations = load_mt_station_csv(root / cfg.paths.mt_station_csv)
    edi_map = load_all_edi(root / cfg.paths.edi_dir)
    st_obs = [s for s in stations if s.station_id in edi_map]
    st_ids = [s.station_id for s in st_obs]
    freq_hz, edi_use = align_and_select_freq(edi_map, st_ids, cfg.mt.max_freqs)
    
    # MT Data Arrays
    Ns = len(st_obs); Nf = freq_hz.size
    obs_te_rhoa = np.zeros((Ns, Nf)); obs_tm_rhoa = np.zeros((Ns, Nf))
    obs_te_ph   = np.zeros((Ns, Nf)); obs_tm_ph   = np.zeros((Ns, Nf))
    stx = np.zeros(Ns)
    for i, s in enumerate(st_obs):
        o = edi_use[s.station_id]
        obs_te_rhoa[i, :] = o.rhoa_TE; obs_tm_rhoa[i, :] = o.rhoa_TM
        obs_te_ph[i, :]   = o.ph_TE_deg; obs_tm_ph[i, :] = o.ph_TM_deg
        stx[i] = s.x_m - gobs.x0_orig

    # Grid & Operators
    print("[2/5] Building Grid & Operators...")
    grid = Grid2D(nx=cfg.grid.nx, nz=cfg.grid.nz, dx=cfg.grid.dx, dz=cfg.grid.dz)
    D = build_smoothness_first_order(cfg.grid.nx, cfg.grid.nz, cfg.grid.dx, cfg.grid.dz)
    
    # Gravity Kernel
    cache_path = root / "output" / "cache" / f"grav_kernel_nx{cfg.grid.nx}_nz{cfg.grid.nz}_W{int(cfg.grav.y_width_m)}.npz"
    kernel = build_gravity_kernel(gobs.x_m, grid.x_edges(), grid.z_edges(), cfg.grav.y_width_m, cache_path=cache_path)
    Gz_mgal = kernel.Kz * 1e5
    
    # --- 2. Gravity L-Curve Sweep ---
    print("\n[3/5] Running Gravity Alpha Sweep...")
    # Detrend data
    if cfg.grav.gravity_use_detrend:
        # Simple linear detrend
        p = np.polyfit(gobs.x_m, gobs.cba_mgal, 1)
        g_data = gobs.cba_mgal - np.polyval(p, gobs.x_m)
    else:
        g_data = gobs.cba_mgal

    # Alphas to test (Log scale: 0.1 to 100)
    alphas_g = np.logspace(-1, 2.5, 10) # 0.1 to ~300
    
    misfits_g = []
    roughness_g = []
    
    for alpha in alphas_g:
        print(f"  > Testing alpha_g = {alpha:.2f}...", end="", flush=True)
        # Solve CGLS (Fast)
        m_sol = np.zeros(grid.nC())
        # Run enough iterations to converge
        iterator = solve_gravity_cgls_iter(Gz_mgal, g_data, D, alpha, max_iter=30, yield_every=30)
        for _, m_curr, _ in iterator: # only gets last one
            m_sol = m_curr
            
        # Calculate Metrics
        # Misfit (Data Norm)
        gx = Gz_mgal @ m_sol
        resid = g_data - gx
        norm_d = np.linalg.norm(resid)
        
        # Roughness (Model Norm)
        norm_m = np.linalg.norm(D @ m_sol)
        
        misfits_g.append(norm_d)
        roughness_g.append(norm_m)
        print(f" Done. |d|={norm_d:.2f}, |Lm|={norm_m:.2f}")

    # Plot Gravity L-Curve
    plt.figure(figsize=(8, 6))
    plt.loglog(roughness_g, misfits_g, 'b-o', linewidth=2)
    for i, a in enumerate(alphas_g):
        plt.text(roughness_g[i], misfits_g[i], f"{a:.1f}", fontsize=9)
    plt.xlabel("Model Roughness ||Dm||")
    plt.ylabel("Data Residual ||Gm - d||")
    plt.title("Gravity L-Curve (Varying Alpha)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.savefig(out_dir / "l_curve_gravity.png", dpi=150)
    plt.close()
    print("  => Saved l_curve_gravity.png")

    # --- 3. MT L-Curve Sweep ---
    print("\n[4/5] Running MT Alpha Sweep...")
    
    # --- 3. MT L-Curve Sweep (Robust with Scipy L-BFGS-B) ---
    print("\n[4/5] Running MT Alpha Sweep (Robust Solver)...")
    import scipy.optimize as spopt
    
    # Setup MT
    st_idx = {sid: int(np.argmin(np.abs(grid.x_centers() - x))) for sid, x in zip(st_ids, stx)}
    if getattr(cfg.mt, "active_all", False):
        active_mask = np.ones(grid.nC(), dtype=bool)
    else:
        active_mask = active_mask_from_station_x(grid, stx, cfg.mt.active_x_window_m, cfg.mt.coarsen_z)

    # Alphas to test (Log scale: Small range as requested)
    # 1e-5 to 10.0
    alphas_mt = np.logspace(-5, 1, 15) 
    
    misfits_mt = []
    roughness_mt = []
    
    # Pre-calculate things for objective function
    m0_res = np.full(grid.nC(), np.log10(cfg.mt.rho_bg_ohmm), dtype=float)
    
    # Helper: Objective Function for Scipy
    def mt_objective(m_vec, alpha_val):
        # 1. Forward
        pred = solve_mt_forward(freq_hz, st_idx, m_vec, grid.nx, grid.nz, grid.dz, -10, 10)
        
        # 2. Data Misfit & Gradient
        phi_d = 0.0
        grad_d = np.zeros_like(m_vec)
        grad2d = grad_d.reshape((grid.nz, grid.nx))
        zc = (np.arange(grid.nz) + 0.5) * grid.dz
        
        # Gather predicted arrays
        c_te_r = np.zeros((Ns, Nf)); c_tm_r = np.zeros((Ns, Nf))
        for i, sid in enumerate(st_ids):
            p = pred[sid]
            c_te_r[i] = p.rhoa_TE; c_tm_r[i] = p.rhoa_TM

        for istn, sid in enumerate(st_ids):
            ix = st_idx[sid]
            # Misfit
            r_te = (np.log10(np.maximum(c_te_r[istn], 1e-12)) - np.log10(np.maximum(obs_te_rhoa[istn], 1e-12)))
            r_tm = (np.log10(np.maximum(c_tm_r[istn], 1e-12)) - np.log10(np.maximum(obs_tm_rhoa[istn], 1e-12)))
            phi_d += np.sum(r_te**2 + r_tm**2)
            
            # Gradient approx (Skin depth)
            r = (r_te + r_tm) * 0.5
            grad_col = np.zeros(grid.nz)
            # constant approx rho for skin depth to enable fast gradient
            rho_med = 100.0 
            for fi, f in enumerate(freq_hz):
                delta = 503.0 * np.sqrt(rho_med/f)
                w = np.exp(-zc/delta)
                grad_col += r[fi] * w
            grad2d[:, ix] += grad_col
            
        # 3. Model Roughness & Gradient
        phi_m, grad_m = phi_smooth(D, m_vec, alpha=1.0) # raw roughness
        
        total_phi = phi_d + alpha_val * phi_m
        total_grad = grad_d + alpha_val * grad_m
        
        # Zero out inactive gradient
        total_grad[~active_mask] = 0.0
        return total_phi, total_grad

    for alpha in alphas_mt:
        print(f"  > Testing alpha_mt = {alpha:.1e}...", end="", flush=True)
        
        # Run L-BFGS-B
        # Limit maxiter to roughly simulate what we do in production (but ensures convergence locally)
        res = spopt.minimize(
            fun=mt_objective,
            x0=m0_res,
            args=(alpha,),
            method='L-BFGS-B',
            jac=True,
            bounds=[(cfg.mt.log10_rho_min, cfg.mt.log10_rho_max)] * grid.nC(),
            options={'maxiter': 50, 'ftol': 1e-9, 'disp': False}
        )
        
        m_final = res.x
        
        # Calculate Final Component Metrics (Decoupled)
        # We need raw phi_d and raw phi_m
        phi_total, _ = mt_objective(m_final, 0.0) # get phi_d only
        _, grad_m_raw = phi_smooth(D, m_final, alpha=1.0)
        phi_m_final, _ = phi_smooth(D, m_final, alpha=1.0) # raw phi_m
        
        misfits_mt.append(phi_total) # phi_d
        roughness_mt.append(phi_m_final) # phi_m
        print(f" Done. Phi_d={phi_total:.2e}, Phi_m={phi_m_final:.2e}")

    # Plot MT L-Curve (Small Alpha)
    plt.figure(figsize=(8, 6))
    
    # Just plot everything directly
    plt.loglog(roughness_mt, misfits_mt, 'b-o', linewidth=2, markersize=8)
    
    for i, a in enumerate(alphas_mt):
         # label every point for detail
         plt.annotate(f"{a:.1e}", (roughness_mt[i], misfits_mt[i]), xytext=(5, 5), textcoords='offset points', fontsize=8)
             
    plt.xlabel("Model Roughness ||Dm||")
    plt.ylabel("Data Misfit ||d_pre - d_obs||")
    plt.title("MT L-Curve (Small Alpha Range)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.savefig(out_dir / "l_curve_mt_small.png", dpi=150)
    plt.close()
    
    print("\n[DEBUG] Small Alpha Plot Coordinates:")
    for x, y, a in zip(roughness_mt, misfits_mt, alphas_mt):
         print(f"  Alpha={a:.1e} -> X={x:.4e}, Y={y:.4e}")
         
    print("  => Saved l_curve_mt_small.png")
    print("  => Saved l_curve_mt.png")

    # Plot MT L-Curve
    plt.figure(figsize=(8, 6))
    plt.loglog(roughness_mt, misfits_mt, 'r-o', linewidth=2)
    for i, a in enumerate(alphas_mt):
        plt.text(roughness_mt[i], misfits_mt[i], f"{a:.1e}", fontsize=9)
    plt.xlabel("Model Roughness ||Dm||^2")
    plt.ylabel("Data Misfit ||d_pre - d_obs||^2")
    plt.title("MT L-Curve (Varying Alpha)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.savefig(out_dir / "l_curve_mt.png", dpi=150)
    plt.close()
    print("  => Saved l_curve_mt.png")
    
    print("\n=== Analysis Complete ===")
    print(f"Check results in: {out_dir}")

if __name__ == "__main__":
    run_lcurve_analysis()
