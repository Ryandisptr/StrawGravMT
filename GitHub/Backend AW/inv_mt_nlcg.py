from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import Tuple, List, Optional, Dict
import time
import matplotlib.pyplot as plt
from pathlib import Path

from config import make_config, Config
from data_loader import MtObs

# Constants
MU0 = 4e-7 * np.pi

@dataclass
class NLCGStats:
    iter: int
    phi_d: float
    phi_m: float
    tau: float
    rms: float
    step_len: float

class MtSingleFreqPDE:
    """
    Solves 2D MT PDE for a single frequency.
    Handles TE (Ey) and TM (Hx) modes.
    """
    def __init__(self, nx: int, nz: int, dx: float, dz: float, freq: float, rho_bg: float = 100.0):
        self.nx = nx
        self.nz = nz
        self.dx = dx
        self.dz = dz
        self.freq = freq
        self.omega = 2.0 * np.pi * freq
        self.rho_bg = rho_bg
        self.n_cells = nx * nz
        self.Z_bg = (1.0 + 1.0j) * np.sqrt(self.omega * MU0 * rho_bg / 2.0)

    def _get_indices(self):
        # 0 to n_cells-1
        return np.arange(self.n_cells).reshape(self.nz, self.nx)

    def build_system_te(self, sigma: np.ndarray) -> Tuple[sp.csr_matrix, np.ndarray]:
        """
        TE Mode: Solve for Ex (Electric field along strike).
        PDE: d²Ex/dz² + d²Ex/dx² + i*ω*μ₀*σ*Ex = 0
        BCs:
          Top, Bottom, Left, Right: Dirichlet set to 1D analytic background field
        """
        nx, nz = self.nx, self.nz
        dx, dz = self.dx, self.dz
        w = self.omega

        # Background wavenumber (1D half-space)
        # Note: PDE + i*w*MU0*sig*Ex=0 corresponds to e^{-iwt} convention.
        # Thus, k0 = (1 - 1j) * sqrt(w * MU0 * sig / 2)
        sig_bg = 1.0 / self.rho_bg
        k0 = (1.0 - 1.0j) * np.sqrt(0.5 * w * MU0 * sig_bg)

        idx = self._get_indices()

        rows, cols, data = [], [], []
        rhs = np.zeros(self.n_cells, dtype=complex)

        odx2 = 1.0 / dx**2
        odz2 = 1.0 / dz**2

        for iz in range(nz):
            # Depth of the cell center
            z_c = (iz + 0.5) * dz
            # 1D background field at this depth
            E_bg = np.exp(-k0 * z_c)
            
            for ix in range(nx):
                p = idx[iz, ix]
                sig = sigma[p]

                # ---- Boundaries ----
                # If cell is on any of the 4 edges, apply Dirichlet BC
                if iz == 0 or iz == nz - 1 or ix == 0 or ix == nx - 1:
                    rows.append(p); cols.append(p); data.append(1.0)
                    rhs[p] = E_bg
                    continue

                # ---- Interior ----
                term_diag = -2*odx2 - 2*odz2 + 1j * w * MU0 * sig
                rows.append(p); cols.append(p); data.append(term_diag)
                rows.append(p); cols.append(idx[iz, ix-1]); data.append(odx2)
                rows.append(p); cols.append(idx[iz, ix+1]); data.append(odx2)
                rows.append(p); cols.append(idx[iz-1, ix]); data.append(odz2)
                rows.append(p); cols.append(idx[iz+1, ix]); data.append(odz2)

        A = sp.csr_matrix((data, (rows, cols)), shape=(self.n_cells, self.n_cells))
        return A, rhs


    def build_system_tm(self, sigma: np.ndarray) -> Tuple[sp.csr_matrix, np.ndarray]:
        """
        TM Mode: Solve for Hx (Magnetic field along strike).
        PDE: d/dz(rho*dHx/dz) + d/dx(rho*dHx/dx) + i*ω*μ₀*Hx = 0
        BCs:
          Top, Bottom, Left, Right: Dirichlet set to 1D analytic background field
        """
        nx, nz = self.nx, self.nz
        dx, dz = self.dx, self.dz
        w = self.omega
        rho = 1.0 / (sigma + 1e-15)

        sig_bg = 1.0 / self.rho_bg
        k0 = (1.0 - 1.0j) * np.sqrt(0.5 * w * MU0 * sig_bg)

        idx = self._get_indices()

        odx2 = 1.0 / dx**2
        odz2 = 1.0 / dz**2

        rows, cols, data = [], [], []
        rhs = np.zeros(self.n_cells, dtype=complex)

        for iz in range(nz):
            z_c = (iz + 0.5) * dz
            H_bg = np.exp(-k0 * z_c)
            
            for ix in range(nx):
                p = idx[iz, ix]

                # ---- Boundaries ----
                if iz == 0 or iz == nz - 1 or ix == 0 or ix == nx - 1:
                    rows.append(p); cols.append(p); data.append(1.0)
                    rhs[p] = H_bg
                    continue

                # ---- Interior: variable-coeff Laplacian ----
                def hrho(iz1, ix1):
                    q = idx[iz1, ix1]
                    return 2.0 * rho[p] * rho[q] / (rho[p] + rho[q] + 1e-20)

                rho_L = hrho(iz, ix-1)
                rho_R = hrho(iz, ix+1)
                rho_U = hrho(iz-1, ix)
                rho_D = hrho(iz+1, ix)

                term_diag = -(rho_L + rho_R)*odx2 - (rho_U + rho_D)*odz2 + 1j * w * MU0
                rows.append(p); cols.append(p); data.append(term_diag)
                rows.append(p); cols.append(idx[iz, ix-1]); data.append(rho_L * odx2)
                rows.append(p); cols.append(idx[iz, ix+1]); data.append(rho_R * odx2)
                rows.append(p); cols.append(idx[iz-1, ix]); data.append(rho_U * odz2)
                rows.append(p); cols.append(idx[iz+1, ix]); data.append(rho_D * odz2)

        A = sp.csr_matrix((data, (rows, cols)), shape=(self.n_cells, self.n_cells))
        return A, rhs


class MtNLCG:
    def __init__(self, cfg: Config, mt_data: Dict[str, MtObs]):
        self.cfg = cfg
        self.data = mt_data
        
        # Grid setup
        self.nx = cfg.grid.nx
        self.nz = cfg.grid.nz
        self.dx = cfg.grid.dx
        self.dz = cfg.grid.dz
        
        # Prepare observation vectors (Subset to common freqs)
        # For simplicity, let's assume we use all frequencies present in data
        # Note: In reality, we should align freqs.
        # Check if aligned
        station_id_list = list(mt_data.keys())
        f0 = mt_data[station_id_list[0]].freq_hz
        self.freqs = f0 
        self.stations = station_id_list
        
        # Map stations to grid indices (surface)
        self.station_indices = []
        for sid in self.stations:
            obs = mt_data[sid] # obs.x_m needed? No MtObs dataclass has station_id. 
            # Need to find station x from MtStation?
            # Wait, data_loader.load_all_edi returns MtObs which has station_id. The x is in csv.
            # I must pass station locations separately.
            self.station_indices.append(0) # Placeholder, fix in setup
            
        print(f"initialized MtNLCG with {len(self.stations)} stations, {len(self.freqs)} freqs.")

    def setup_station_indices(self, station_locs: List['MtStation']):
        """Map station physical x to grid index x"""
        self.station_indices = []
        for sid in self.stations:
            # find station obj
            st = next((s for s in station_locs if s.station_id == sid), None)
            if st:
                # Simple nearest grid Point
                # Assuming x starts at 0? define offset?
                # Config grid usually 0 to L.
                # User data might need projection. Assumed already projected in 'x_m'.
                
                # Check grid bounds
                x_grid = st.x_m
                ix = int(round(x_grid / self.dx))
                ix = max(0, min(ix, self.nx - 1))
                self.station_indices.append(ix)
            else:
                print(f"Warning: Station {sid} not found in coordinate list.")
                self.station_indices.append(0)
        self.station_indices = np.array(self.station_indices)
        
        # Build observation vectors for impedance (Z) since we need them for data misfit
        self._build_obs_data()

    def forward_solve(self, m_log10: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Run forward model.
        Returns (rho_te, ph_te, rho_tm, ph_tm) for all stations/freqs.
        Shape: (N_freq, N_stations)
        """
        sigma = 10**(-m_log10) # m is log10(resistivity), sigma = 1/rho
        
        Nf = len(self.freqs)
        Ns = len(self.stations)
        
        rho_te = np.zeros((Nf, Ns))
        ph_te = np.zeros((Nf, Ns))
        rho_tm = np.zeros((Nf, Ns))
        ph_tm = np.zeros((Nf, Ns))
        
        # Loop frequencies
        for i_f, f in enumerate(self.freqs):
            solver = MtSingleFreqPDE(self.nx, self.nz, self.dx, self.dz, f, rho_bg=self.cfg.mt.rho_bg_ohmm)
            
            # TE
            A_te, b_te = solver.build_system_te(sigma)
            # Solve A x = b
            ex = spla.spsolve(A_te, b_te)
            ex_2d = ex.reshape(self.nz, self.nx)
            
            # Compute Impedance Zxy = Ex / Hy
            # Hy = (1/iwu) * dEx/dz
            # Gradients at surface (iz=0)
            ex_surf = ex_2d[0, :]
            dex_dz = (ex_2d[1, :] - ex_2d[0, :]) / self.dz
            hy_surf = -dex_dz / (1j * solver.omega * MU0)  # Faraday
            z_te = np.conj(ex_surf / (hy_surf + 1e-20))    # Conjugate for e^{iwt} convention
            
            # Extract at stations
            z_te_st = z_te[self.station_indices]
            
            rho_te[i_f, :] = np.abs(z_te_st)**2 / (solver.omega * MU0)
            ph_te[i_f, :] = np.rad2deg(np.arctan2(z_te_st.imag, z_te_st.real))
            
            # TM 
            A_tm, b_tm = solver.build_system_tm(sigma)
            hx = spla.spsolve(A_tm, b_tm)
            hx_2d = hx.reshape(self.nz, self.nx)
            
            # Ey = -(1/sigma) * dHx/dz (Wait, Zyx = Ey/Hx)
            # (dH/dy k - dH/dz j) = sigma (Ex i + Ey j + Ez k)
            # So sigma Ey = -dHx/dz => Ey = - (1/sigma) dHx/dz
            
            hx_surf = hx_2d[0, :]
            dhx_dz = (hx_2d[1, :] - hx_2d[0, :]) / self.dz
            sig_surf = sigma.reshape(self.nz, self.nx)[0, :]
            ey_surf = - (1.0 / sig_surf) * dhx_dz          # Ampere
            z_tm = np.conj(ey_surf / (hx_surf + 1e-20))    # Conjugate for e^{iwt} convention
            
            z_tm_st = z_tm[self.station_indices]
            
            rho_tm[i_f, :] = np.abs(z_tm_st)**2 / (solver.omega * MU0)
            ph_tm[i_f, :] = np.rad2deg(np.arctan2(z_tm_st.imag, z_tm_st.real))
            
    def build_regularization(self) -> sp.csr_matrix:
        """
        Build Smoothing Matrix L (Laplacian).
        """
        nx, nz = self.nx, self.nz
        n_cells = nx * nz
        
        # Simple Laplacian
        # Row for each cell, -4 center, +1 neighbors
        rows, cols, data = [], [], []
        
        for iz in range(nz):
            for ix in range(nx):
                idx = iz * nx + ix
                # Count neighbors
                neighbors = []
                if ix > 0: neighbors.append(iz * nx + ix - 1)
                if ix < nx - 1: neighbors.append(iz * nx + ix + 1)
                if iz > 0: neighbors.append((iz - 1) * nx + ix)
                if iz < nz - 1: neighbors.append((iz + 1) * nx + ix)
                
                rows.append(idx)
                cols.append(idx)
                data.append(len(neighbors))
                
                for n_idx in neighbors:
                    rows.append(idx)
                    cols.append(n_idx)
                    data.append(-1.0)
                    
        L = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_cells))
        return L

    def _build_obs_data(self):
        self.obs_z_te = np.zeros((len(self.freqs), len(self.stations)), dtype=complex)
        self.obs_z_tm = np.zeros((len(self.freqs), len(self.stations)), dtype=complex)
        self.w_z_te = np.zeros_like(self.obs_z_te, dtype=float)
        self.w_z_tm = np.zeros_like(self.obs_z_tm, dtype=float)
        
        err_floor = 0.05
        print("Constructing Data Vectors...")
        for i_s, sid in enumerate(self.stations):
            obs = self.data[sid]
            w = 2 * np.pi * self.freqs
            
            # TE Z = sqrt(w mu rho) * exp(i phi)
            abs_z_te = np.sqrt(obs.rhoa_TE * w * MU0)
            rad_te = np.radians(obs.ph_TE_deg)
            self.obs_z_te[:, i_s] = abs_z_te * np.exp(1j * rad_te)
            self.w_z_te[:, i_s] = 1.0 / (err_floor * abs_z_te + 1e-12)
            
            # TM Zyx
            abs_z_tm = np.sqrt(obs.rhoa_TM * w * MU0)
            rad_tm = np.radians(obs.ph_TM_deg)
            self.obs_z_tm[:, i_s] = abs_z_tm * np.exp(1j * rad_tm)
            self.w_z_tm[:, i_s] = 1.0 / (err_floor * abs_z_tm + 1e-12)

    def invert(self, callback=None):
        """
        NLCG Main Loop
        """
        cfg = self.cfg.mt_nlcg
        print(f"[NLCG] Starting Inversion. MaxIter={cfg.max_iter}", flush=True)
        print(f"Tau={cfg.tau_initial}, Cooling={cfg.cooling_factor}, MaxIter={cfg.max_iter}", flush=True)
        
        # 1. Initialize Model
        # Start with Homogeneous Halfspace or Average
        # Get obs data average?
        # Default: 100 ohm-m -> m=2.0
        m = np.full(self.nx * self.nz, 2.0)
        tau = cfg.tau_initial
        
        # Data vectors already built in setup_station_indices() -> _build_obs_data()
        
        # Output setup
        out_root = Path(self.cfg.paths.root) / self.cfg.paths.out_dir
        self.save_dir = out_root / "02_single_mt"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_path = self.save_dir / "final_m_te_tm_nlcg.npy"
        
        L = self.build_regularization()
        self.L = L
        
        p = np.zeros_like(m)
        g_old = np.zeros_like(m)
        p_old = np.zeros_like(m)
        
        for it in range(1, cfg.max_iter + 1):
            # A. Forward
            rho_te, ph_te, rho_tm, ph_tm, Z_pred_te, Z_pred_tm = self.forward_solve_chk(m)
            
            # B. Residuals & RMS
            res_te = (Z_pred_te - self.obs_z_te) * self.w_z_te
            res_tm = (Z_pred_tm - self.obs_z_tm) * self.w_z_tm
            
            rms_data = np.sqrt((np.sum(np.abs(res_te)**2) + np.sum(np.abs(res_tm)**2)) / (2 * res_te.size))
            
            # Model Norm
            Lm = L @ m
            norm_m = np.sum(Lm**2)
            
            phi_d = 0.5 * (np.sum(np.abs(res_te)**2) + np.sum(np.abs(res_tm)**2))
            phi_s = 0.5 * tau * norm_m
            phi = phi_d + phi_s
            
            if it == 1: alpha = 0.0
            
            if it % 1 == 0:
                print(f"[NLCG] iter={it:03d} | Phi={phi:.2e} (d={phi_d:.2e}, s={phi_s:.2e}) | RMS={rms_data:.2f}% | Step={alpha:.1e}", flush=True)
            
            # C. Gradient
            # Pass unweighted residuals?
            # Gradient function expects dPhi/dZ?
            # Phi = 0.5 * |W(Z-d)|^2
            # dPhi/dZ = W^T W (Z-d) = W^2 * (Z-d) = W * res
            # Actually, compute_gradient needs to know W etc.
            # Lets pass weighted residual: W*res = W^2(Z-d)
            # No, pass (Z-d) and Weights separately?
            # compute_gradient calculates: J.T * (W.T W (Z-d))
            # Let's pass the "Forcing term" for adjoint: W^2 (Z-d).
            
            # Term dPhi/dZ* (conjugate)
            # r_w = W (Z - d)
            # grad_Z = W^T r_w = W^2 (Z-d)
            # Use conjugate for complex implementation?
            
            grad_forcing_te = (self.w_z_te**2) * (Z_pred_te - self.obs_z_te)
            grad_forcing_tm = (self.w_z_tm**2) * (Z_pred_tm - self.obs_z_tm)
            
            g_data = self.compute_gradient_data(m, grad_forcing_te, grad_forcing_tm, Z_pred_te, Z_pred_tm)
            g_reg = L.T @ (L @ m)
            
            g = g_data + tau * g_reg
            
            # D. Search Direction (Polak-Ribiere)
            if it == 1:
                p = -g
            else:
                delta_g = g - g_old
                beta = np.dot(delta_g, g) / (np.dot(g_old, g_old) + 1e-20)
                beta = max(0, beta) # Restart if negative
                p = -g + beta * p_old
                
            g_old = g.copy()
            p_old = p.copy()
            
            # E. Armijo Backtracking Line Search
            # Desent direction slope: s = g . p  (should be < 0 for descent)
            slope = float(np.dot(g, p))
            
            alpha = 0.5          # Initial step size
            c1    = 1e-4         # Armijo sufficient-decrease constant
            max_ls = 12          # Max backtracking steps
            
            for _ls in range(max_ls):
                m_try = np.clip(m + alpha * p, -1.0, 6.0)
                _, _, _, _, Z_try_te, Z_try_tm = self.forward_solve_chk(m_try)
                res_try_te = (Z_try_te - self.obs_z_te) * self.w_z_te
                res_try_tm = (Z_try_tm - self.obs_z_tm) * self.w_z_tm
                Lm_try = L @ m_try
                phi_try = (0.5 * (np.sum(np.abs(res_try_te)**2) + np.sum(np.abs(res_try_tm)**2))
                           + 0.5 * tau * np.sum(Lm_try**2))
                # Armijo condition: phi_try <= phi + c1 * alpha * slope
                if phi_try <= phi + c1 * alpha * slope:
                    break
                alpha *= 0.5
            
            m = np.clip(m + alpha * p, -1.0, 6.0)
            
            # F. Cooling: reduce tau every few iters
            if it > 3 and it % 3 == 0:
                tau = max(cfg.min_tau, tau * cfg.cooling_factor)
                
            # G. Save intermediate model
            iter_path = self.save_path.parent / f"mt_iter_{it:03d}.npy"
            np.save(iter_path, m)
            
            if callback is not None:
                callback(m, it)
            
            # Early stop
            if rms_data <= cfg.target_rms:
                print(f"[NLCG] Target RMS {cfg.target_rms:.1f}% reached at iter {it}.", flush=True)
                break
                
        # Save Final Model
        np.save(self.save_path, m)
        print(f"[NLCG] Saved model to {self.save_path}", flush=True)

    def forward_solve_chk(self, m_log10: np.ndarray):
        """
        Forward solve returning Z as well for Residual calc.
        """
        # CLIPPING for stability
        m_log10 = np.clip(m_log10, -1.0, 6.0)
        sigma = 10**(-m_log10)
        # Prevent zero or infinite sigma
        sigma = np.clip(sigma, 1e-8, 1e2)
        
        Nf = len(self.freqs)
        Ns = len(self.stations)
        
        rho_te = np.zeros((Nf, Ns))
        ph_te = np.zeros((Nf, Ns))
        rho_tm = np.zeros((Nf, Ns))
        ph_tm = np.zeros((Nf, Ns))
        
        Z_te_pred = np.zeros((Nf, Ns), dtype=complex)
        Z_tm_pred = np.zeros((Nf, Ns), dtype=complex)
        
        for i_f, f in enumerate(self.freqs):
            solver = MtSingleFreqPDE(self.nx, self.nz, self.dx, self.dz, f, rho_bg=self.cfg.mt.rho_bg_ohmm)
            
            # TE
            A_te, b_te = solver.build_system_te(sigma)
            ex = spla.spsolve(A_te, b_te)
            ex_2d = ex.reshape(self.nz, self.nx)
            ex_surf = ex_2d[0, :]
            dex_dz = (ex_2d[1, :] - ex_2d[0, :]) / self.dz
            hy_surf = -dex_dz / (1j * solver.omega * MU0)
            z_te = np.conj(ex_surf / (hy_surf + 1e-20))
            z_te_st = z_te[self.station_indices]
            Z_te_pred[i_f, :] = z_te_st
            
            # TM 
            A_tm, b_tm = solver.build_system_tm(sigma)
            hx = spla.spsolve(A_tm, b_tm)
            hx_2d = hx.reshape(self.nz, self.nx)
            hx_surf = hx_2d[0, :]
            dhx_dz = (hx_2d[1, :] - hx_2d[0, :]) / self.dz
            sig_surf = sigma.reshape(self.nz, self.nx)[0, :]
            ey_surf = -(1.0 / sig_surf) * dhx_dz
            z_tm = np.conj(ey_surf / (hx_surf + 1e-20))
            z_tm_st = z_tm[self.station_indices]
            Z_tm_pred[i_f, :] = z_tm_st
            
            # Derived
            rho_te[i_f, :] = np.abs(z_te_st)**2 / (solver.omega * MU0)
            ph_te[i_f, :] = np.rad2deg(np.arctan2(z_te_st.imag, z_te_st.real))
            rho_tm[i_f, :] = np.abs(z_tm_st)**2 / (solver.omega * MU0)
            ph_tm[i_f, :] = np.rad2deg(np.arctan2(z_tm_st.imag, z_tm_st.real))
            
        return rho_te, ph_te, rho_tm, ph_tm, Z_te_pred, Z_tm_pred

    def compute_gradient_data(self, m, forcing_te, forcing_tm, Z_pred_te, Z_pred_tm):
        """
        Compute gradient using adjoint.
        forcing = W^2 (Z_pred - Z_obs)  [which is dPhi/dZ^*]
        """
        sigma = 10**(-m)
        grad_tot = np.zeros_like(m)
        
        # dSigma/dm = -ln(10) * sigma
        dsig_dm = -np.log(10) * sigma
        
        # Grid helper
        idx_grid = np.arange(self.nx * self.nz).reshape(self.nz, self.nx)
        
        for i_f, f in enumerate(self.freqs):
            solver = MtSingleFreqPDE(self.nx, self.nz, self.dx, self.dz, f)
            w = solver.omega
            
            # TE Adjoint
            # A_te E = b. 
            # We need E field from forward.
            A_te, b_te = solver.build_system_te(sigma)
            ex = spla.spsolve(A_te, b_te)
            ex_2d = ex.reshape(self.nz, self.nx)
            
            # Construct Adjoint Source u_te
            # dZ = (1/Hy) dEx - (Ex/Hy^2) dHy
            # Hy = C * (Ex[1] - Ex[0])
            # dHy = C * (dEx[1] - dEx[0])
            # dZ = (1/Hy) dEx0 - (Z/Hy) * C * (dEx1 - dEx0)
            #    = (1/Hy + Z*C/Hy) dEx0 - (Z*C/Hy) dEx1
            
            # Source u has non-zero at station indices (top, and top+1)
            u_te = np.zeros(self.nx * self.nz, dtype=complex)
            
            C = 1.0 / (1j * w * MU0 * self.dz)
            
            # Get fields at stations
            st_idx = self.station_indices
            
            # Recalculate Hy, Z at stations to consistent with forward
            ex_0 = ex_2d[0, st_idx]
            ex_1 = ex_2d[1, st_idx]
            hy = C * (ex_1 - ex_0)
            z = ex_0 / (hy + 1e-20)
            
            # Forcing term dL/dZ (conjugate?)
            # NLCG gradient usually Re(J^H r).
            # J^H r = A^-H * (du/dx)^H * r
            # Let's use standard u = (dZ/dE)^T * r.
            # complex conjugate if handling complex inner product.
            # Assuming real inner product for m?
            # Standard: g = Re [ lambda^T * dA/dm * x ] ??
            # Or g = Re [ lambda^H * dA/dm * x ] ??
            # Usually Re( u^H * ... ).
            
            resid_te_i = forcing_te[i_f, :] # Size Ns
            
            # Coeffs for dEx0 and dEx1
            # dZ/dEx0 = 1/Hy + Z*C/Hy = (1 + Z*C)/Hy
            # dZ/dEx1 = -Z*C/Hy
            
            term0 = (1.0 + z * C) / (hy + 1e-30)
            term1 = -(z * C) / (hy + 1e-30)
            
            # Add to source vector u at mapped indices
            # Accumulate if multiple stations share node (unlikely)
            
            # Need to map station index back to full array
            # st_idx is array of column indices.
            # Node 0: (0, ix). Node 1: (1, ix).
            
            idx_0 = idx_grid[0, st_idx]
            idx_1 = idx_grid[1, st_idx]
            
            np.add.at(u_te, idx_0, resid_te_i * term0)
            np.add.at(u_te, idx_1, resid_te_i * term1)
            
            # Solve Adjoint A.T lambda = u (or A.H?)
            # A is symmetric complex (Helmholtz). A.T = A.
            # So lambda = A^-1 u.
            
            lam_te = spla.spsolve(A_te, u_te)
            
            # Gradient sensitivity
            # g = - Re ( lambda^T * dA/dm * x )
            # dA/dsigma = diag(i w mu)
            # dA/dm = dA/dsigma * dsigma/dm
            #       = i w mu * (-ln10 * sigma)
            # element-wise: lam[i] * (i w mu) * x[i]
            
            sens_te = lam_te * (1j * w * MU0) * ex
            # sens_te vector
            
            grad_tot += np.real(sens_te * dsig_dm) # * dsigma/dm factor
            
            # TM Adjoint
            # A_tm H = b.
            A_tm, b_tm = solver.build_system_tm(sigma)
            hx = spla.spsolve(A_tm, b_tm)
            hx_2d = hx.reshape(self.nz, self.nx)
            
            # Reconstruct Z_tm at stations to be consistent
            # Hx0, Hx1
            hx_0 = hx_2d[0, st_idx]
            hx_1 = hx_2d[1, st_idx]
            
            # Sigma at surface (under stations)
            sig_surf = sigma.reshape(self.nz, self.nx)[0, st_idx]
            
            # Ey = -1/sig * (Hx1-Hx0)/dz
            ey = - (1.0 / sig_surf) * (hx_1 - hx_0) / self.dz
            z = ey / (hx_0 + 1e-20)
            
            # Forcing: resid_tm_i
            resid_tm_i = forcing_tm[i_f, :]
            
            u_tm = np.zeros(self.nx * self.nz, dtype=complex)
            
            # 1. Adjoint Source u_tm (deriv w.r.t Hx)
            # dZ = (Z/Hx) dHx0 - (1/(sig*Hx)) * 1/dz * (dHx1 - dHx0)
            #    = (Z/Hx + 1/(sig*Hx*dz)) dHx0 - (1/(sig*Hx*dz)) dHx1
            
            term_common = 1.0 / (sig_surf * hx_0 * self.dz + 1e-30)
            
            coeff_dhx0 = (z / (hx_0 + 1e-20)) + term_common
            coeff_dhx1 = -term_common
            
            np.add.at(u_tm, idx_0, resid_tm_i * coeff_dhx0)
            np.add.at(u_tm, idx_1, resid_tm_i * coeff_dhx1)
            
            # Solve Adjoint
            lam_tm = spla.spsolve(A_tm, u_tm)
            
            # Gradient sensitivity (Implicit via Hx)
            # g_impl = - Re( lambda^T * dA/dm * x )
            # A_tm depends on sigma.
            # dA/dsig. A_tm has terms like rho*k. 
            # rho = 1/sigma. d(rho)/dsig = -1/sigma^2.
            # This is complex to build analytic dA/dsig for variable coeff Laplacian.
            # Approximation: In TM, H-field is less sensitive to local sigma changes than E-field?
            # Or use FD check? No.
            # Let's use the property that typically for TM, sensitivity is computed similarly.
            # Actually, standard approach:
            # S_tm = lambda^T * dA/dm * H.
            # We implemented A_tm using rho.
            # dA/drho is easier. drho/dm = drho/dsig * dsig/dm = (-1/sig^2) * (-ln10 sig) = ln10 / sigma = ln10 * rho.
            # So dA/dm = dA/drho * (ln10 * rho).
            
            # How to compute lambda^T * dA/drho * H efficiently?
            # A_tm * H. Element (i, j) of A depends on rho.
            # Row i: ... + rho_{i-1/2} ...
            # It's a sparse matrix vector product logic locally.
            # Sens at cell k = sum_edges ( lambda_edge * deriv * H_edge ).
            # This is tedious to implement exact matrix deriv.
            # 
            # ALTERNATIVE: "Pseudo-J" or assume Rho-based parameterization?
            # Let's try a simplified sensitivity for TM based on "E-field like" behavior?
            # No, that fails for TM mode.
            
            # Let's implement the Explicit Term first (Direct dZ/dm).
            # dZ/dsig = -Z/sigma
            # dZ/dm = dZ/dsig * dsig/dm = (-Z/sig) * (-ln10 sig) = Z * ln10.
            # explicit_grad contribution at surface cells:
            # g_expl = resid * Z * ln10.
            
            g_explicit = np.zeros_like(grad_tot)
            np.add.at(g_explicit, idx_0, np.real(resid_tm_i * z * np.log(10)))
            
            grad_tot += g_explicit
            
            # Implicit Term (via Adjoint)
            # Simplification: Assume dA/dm is dominated by diagonal terms?
            # Or assume standard code implementation:
            # The sensitivity of H-mode is often related to Current density J?
            # Let's skip the exact element-wise dA/dm for now and rely on Explicit term + Approximate Implicit?
            # Actually, for 2D TM, sensitivity is often plotted and is robust.
            # Let's try to run with just Explicit Term for TM (Surf sensitivity) and see if it moves?
            # It will only update surface! That's bad. Deep structure needs implicit.
            
            # Revisit: dA/dsigma. 
            # A_tm is diffusion operator D * rho * G.
            # lambda^T D * d(rho)/dm * G H.
            # = (D^T lambda)^T * (ln10 rho) * (G H).
            # G H is approx Electric field (or Current).
            # D^T lambda is approx Adjoint Electric field.
            # So Sensitivity ~ E_adj * E_fwd * sigma?
            # Analogy to TE: S ~ E_adj * E_fwd.
            # For TM: S ~ E_y_adj * E_y_fwd + E_z_adj * E_z_fwd.
            # This is the "Reciprocity" form.
            # Current Hx formulation:
            # E_y ~ -dHx/dz * rho. E_z ~ dHx/dy * rho.
            # We can compute E fields from H and use the dot product.
            # S = Re( E_adj . E_fwd ) * dsigma/dm * volume.
            
            # Calculate E_fwd (Ey, Ez) at cell centers.
            # Hy is at nodes.
            # Ey = rho * (dHx/dz). Ez = -rho * (dHx/dy).
            # Use central difference on Hx 2D array to get J at center.
            # J_y = -dHx/dz. J_z = dHx/dy.
            
            def get_J_center(h_field):
                # h_field shape (nz, nx)
                # J_y = -(H(i, k+1) - H(i, k-1))/2dz ??
                # Staggered grid?
                # H is at integer nodes. J/E at centers implies derivatives across cell.
                # J_y[k, i] = -(H[k+1, i] + H[k+1, i+1] - H[k, i] - H[k, i+1]) / (2 dz)
                # Average top/bottom edges.
                # Simplified: J_y ~ -(H(bottom) - H(top)) / dz
                
                # Vectorized center diff
                # H is (nz, nx). But grid of cells is (nz, nx). 
                # H nodes are actually (nz, nx) in my code (collocated formulation? Staggered?).
                # My build_system_tm solves Hx at centers/nodes?
                # "p = idx[iz, ix]". 1-to-1 mapping. Co-located.
                # So Hx is at center.
                # Then derivatives are at edges.
                # We need J at center?
                # Use simple central diff of neighbors.
                
                h = h_field.reshape(self.nz, self.nx)
                
                # Y-deriv (along x axis in 2D grid logic?) No, d/dy is d/dx in pixel coords.
                # My variable names: x, z.
                # In 2D: d/dy is horizontal. d/dz is vertical.
                # (Assuming Strike is X. Profile Y. Z Vertical).
                # My code: nx, nz. x is profile.
                # TE: Ex. TM: Hx (Wait, usually H along strike).
                # If Strike is X. TM is Hy, Ex, Ez. TE is Ey, Hx, Hz.
                # My code doc says: "TM Mode: Solve for Hx". 
                # If H is along strike (x), then it's TE mode in some conventions?
                # Standard: TE = E-parallel. TM = H-parallel.
                # My TE solves Ex. Correct.
                # My TM solves Hx. Correct.
                
                # So for TM (Hx):
                # curl H = J. 
                # J_y = - dHx/dz.
                # J_z = dHx/dy. (dy is horizontal profile direction).
                
                # Calc dHx/dz (vertical deriv)
                # (H[k+1] - H[k-1])/2dz
                # Pad edges
                h_up = np.vstack([h[0:1], h[:-1]])
                h_dn = np.vstack([h[1:], h[-1:]])
                j_y = -(h_dn - h_up) / (2 * self.dz)
                
                # Calc dHx/dy (horizontal deriv - dx in my grid)
                h_L = np.hstack([h[:, 0:1], h[:, :-1]])
                h_R = np.hstack([h[:, 1:], h[:, -1:]])
                j_z = (h_R - h_L) / (2 * self.dx)
                
                return j_y, j_z

            Jy_fwd, Jz_fwd = get_J_center(ex) # Wait, ex for TE? No, hx for TM.
            Jy_fwd, Jz_fwd = get_J_center(hx)
            
            # Adjoint E-field?
            # Lambda is "Adjoint H".
            # Compute "Adjoint J" from Lambda using same operator.
            Jy_adj, Jz_adj = get_J_center(lam_tm)
            
            # Sensitivity Density = rho * (Jy_fwd * Jy_adj + Jz_fwd * Jz_adj)
            # But wait, J = sigma E. E = rho J.
            # Term is E_adj * J_fwd?
            # From Egbert 2012:
            # Sens = E_adj * E_fwd * dsigma.
            # S = (rho J_adj) * (rho J_fwd) * (-ln10 sigma)
            #   = rho * J_adj * J_fwd * (-ln10)
            
            rho_arr = 1.0 / sigma.reshape(self.nz, self.nx)
            
            sens_tm_map = rho_arr * (Jy_adj * Jy_fwd + Jz_adj * Jz_fwd) * (-np.log(10))
            
            grad_tot += np.real(sens_tm_map.flatten())
            
        return grad_tot

def run_inversion_standalone():
    """
    Setup and run NLCG with real data from config.
    """
    from data_loader import load_mt_station_csv, load_all_edi, align_and_select_freq
    from config import make_config
    
    cfg = make_config(root=".")
    # Fix paths for standalone run
    if not Path(cfg.paths.edi_dir).exists():
        if Path("Backend/edi").exists(): 
            cfg.paths.edi_dir = "Backend/edi"
            cfg.paths.mt_station_csv = "Backend/MT Station Coordinate.csv"
            cfg.paths.root = "Backend"
    
    print(f"Loading data from {cfg.paths.edi_dir}...")
    
    # Load Station Info
    stations = load_mt_station_csv(Path(cfg.paths.root) / "MT Station Coordinate.csv")
    
    # Load EDIs
    edi_map = load_all_edi(Path(cfg.paths.edi_dir))
    
    # Align frequencies
    st_ids = [s.station_id for s in stations if s.station_id in edi_map]
    freqs, data_clean = align_and_select_freq(edi_map, st_ids, max_freqs=cfg.mt.max_freqs)
    
    print(f"Selected {len(freqs)} frequencies: {freqs[:5]} ... Hz")
    
    # Init Solver
    solver = MtNLCG(cfg, data_clean)
    solver.setup_station_indices(stations)
    
    # Run
    solver.invert()

if __name__ == "__main__":
    run_inversion_standalone()


