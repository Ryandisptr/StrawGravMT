import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
from typing import Tuple, Dict
from pathlib import Path
from math import sqrt

from config import Config
from inv_mt_nlcg import MtNLCG
from grid_builder import build_smoothness_first_order

class JointXGInverter:
    def __init__(self, cfg: Config, 
                 mt_solver: MtNLCG,
                 G_mat_grav: np.ndarray,
                 L_mat_grav: sp.csr_matrix,
                 d_obs_grav: np.ndarray,
                 depth_weights_grav: np.ndarray,
                 m0_grav: np.ndarray, 
                 m0_mt: np.ndarray):
        """
        Joint Inversion using L-BFGS-B with Cross-Gradient constraints.
        
        m_grav: density (g/cc)
        m_mt: log10(rho)
        """
        self.cfg = cfg
        self.nx = cfg.grid.nx
        self.nz = cfg.grid.nz
        self.dx = cfg.grid.dx
        self.dz = cfg.grid.dz
        self.n_cells = self.nx * self.nz
        
        self.mt = mt_solver
        
        self.m0_grav = m0_grav.copy()
        self.m0_mt = m0_mt.copy()
        
        # Hyperparameters (Hardcoded for now based on user preference)
        self.lambda_mt = 1.0      # MT Data weight
        self.lambda_grav = 0.5    # Grav Data weight
        self.beta_cg = 50.0       # Cross-Gradient weight
        
        self.tau_mt = cfg.mt_nlcg.tau_initial
        self.tau_grav = getattr(cfg.grav, "alpha_smooth", 1000.0)
        
        # Build spatial gradient operators once
        self._build_spatial_gradients()
        
        # Precompute static gravity forward operator
        # GravLinearInverter operates on density contrast. 
        # m_grav here is absolute density. d_rho = m_grav - rho0
        self.G = G_mat_grav
        self.d_grav_obs = d_obs_grav
        self.W_grav_inv = depth_weights_grav
        self.L_grav = L_mat_grav
        
        self.L_mt = build_smoothness_first_order(self.nx, self.nz, self.dx, self.dz)
                                                
        self.iteration = 0
        self.out_dir = Path(cfg.paths.out_dir) / "04_joint_cg"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _build_spatial_gradients(self):
        """
        Build sparse matrices Dx and Dz for computing forward differences.
        """
        nx, nz = self.nx, self.nz
        dx, dz = self.dx, self.dz
        n_cells = self.n_cells
        
        # Dz (Derivative in z, forward difference)
        # padding bottom boundary
        rows_z, cols_z, data_z = [], [], []
        for iz in range(nz):
            for ix in range(nx):
                p = iz * nx + ix
                if iz < nz - 1:
                    p_down = (iz + 1) * nx + ix
                    rows_z.extend([p, p])
                    cols_z.extend([p, p_down])
                    data_z.extend([-1.0/dz, 1.0/dz])
                else:
                    rows_z.append(p); cols_z.append(p); data_z.append(0.0) # Boundary
        self.Dz = sp.csr_matrix((data_z, (rows_z, cols_z)), shape=(n_cells, n_cells))
        
        # Dx (Derivative in x, forward difference)
        # padding right boundary
        rows_x, cols_x, data_x = [], [], []
        for iz in range(nz):
            for ix in range(nx):
                p = iz * nx + ix
                if ix < nx - 1:
                    p_right = iz * nx + (ix + 1)
                    rows_x.extend([p, p])
                    cols_x.extend([p, p_right])
                    data_x.extend([-1.0/dx, 1.0/dx])
                else:
                    rows_x.append(p); cols_x.append(p); data_x.append(0.0)
        self.Dx = sp.csr_matrix((data_x, (rows_x, cols_x)), shape=(n_cells, n_cells))

    def compute_cross_gradient(self, m_mt: np.ndarray, m_grav: np.ndarray):
        """
        Computes the cross-gradient penalty Phi_cg and its derivatives B_mt, B_grav
        t_y = (d_mt/dz)*(d_grav/dx) - (d_mt/dx)*(d_grav/dz)
        """
        dz_mt = self.Dz @ m_mt
        dx_mt = self.Dx @ m_mt
        
        dz_grav = self.Dz @ m_grav
        dx_grav = self.Dx @ m_grav
        
        t_y = (dz_mt * dx_grav) - (dx_mt * dz_grav)
        phi_cg = np.sum(t_y**2)
        
        # Gradients: d(Phi_cg)/dm = 2 * B^T * t_y
        # B_mt * v = d(t_y)/d(m_mt) * v
        # t_y = Diag(dx_grav)*Dz*m_mt - Diag(dz_grav)*Dx*m_mt
        # B_mt = Diag(dx_grav)*Dz - Diag(dz_grav)*Dx
        
        diag_dx_grav = sp.diags(dx_grav)
        diag_dz_grav = sp.diags(dz_grav)
        B_mt = diag_dx_grav @ self.Dz - diag_dz_grav @ self.Dx
        grad_cg_mt = 2.0 * B_mt.T @ t_y
        
        diag_dx_mt = sp.diags(dx_mt)
        diag_dz_mt = sp.diags(dz_mt)
        # B_grav = Diag(dz_mt)*Dx - Diag(dx_mt)*Dz
        B_grav = diag_dz_mt @ self.Dx - diag_dx_mt @ self.Dz
        grad_cg_grav = 2.0 * B_grav.T @ t_y
        
        return phi_cg, grad_cg_mt, grad_cg_grav

    def _objective_func(self, m_joint: np.ndarray):
        """
        Calculates total objective function and its gradient for SciPy L-BFGS-B
        m_joint = [m_mt^T, m_grav^T]^T
        """
        m_mt = m_joint[:self.n_cells]
        m_grav = m_joint[self.n_cells:]
        
        # 1. MT Forward & Data Misfit
        rho_te, ph_te, rho_tm, ph_tm, Z_pred_te, Z_pred_tm = self.mt.forward_solve_chk(m_mt)
        res_te = (Z_pred_te - self.mt.obs_z_te) * self.mt.w_z_te
        res_tm = (Z_pred_tm - self.mt.obs_z_tm) * self.mt.w_z_tm
        
        phi_d_mt = 0.5 * (np.sum(np.abs(res_te)**2) + np.sum(np.abs(res_tm)**2))
        
        grad_f_te = (self.mt.w_z_te**2) * (Z_pred_te - self.mt.obs_z_te)
        grad_f_tm = (self.mt.w_z_tm**2) * (Z_pred_tm - self.mt.obs_z_tm)
        g_data_mt = self.mt.compute_gradient_data(m_mt, grad_f_te, grad_f_tm, Z_pred_te, Z_pred_tm)
        
        # MT Regularization
        Lm_mt = self.L_mt @ m_mt
        phi_s_mt = 0.5 * self.tau_mt * np.sum(Lm_mt**2)
        g_reg_mt = self.tau_mt * (self.L_mt.T @ Lm_mt)
        
        total_g_mt = self.lambda_mt * (g_data_mt + g_reg_mt)
        
        # 2. Gravity Forward & Data Misfit
        d_rho = m_grav - self.cfg.grav.rho0_gcc
        # Apply depth weights to d_rho for forward calculation 
        # System: d_pred = G @ (d_rho)
        d_pred_grav = self.G @ d_rho
        res_grav = (d_pred_grav - self.d_grav_obs)
        phi_d_grav = 0.5 * np.sum(res_grav**2)
        
        # Grav Gradient = G.T * (G*m - d_obs)
        g_data_grav = self.G.T @ res_grav
        
        # Gravity Regularization
        # 1. Smoothness
        Lm_grav = self.L_grav @ m_grav
        phi_smooth_grav = 0.5 * self.tau_grav * np.sum(Lm_grav**2)
        g_smooth_grav = self.tau_grav * (self.L_grav.T @ Lm_grav)
        
        # 2. Depth-Weighted Smallness
        # To prevent the "skin effect" (mass building up non-physically at surface),
        # we penalize the model deviation scaled by depth weights.
        # depth weights decrease with depth, so penalizing (w * delta_m)^2 
        # forces the model to put anomalies deeper.
        alpha_s = 0.5  # relative weight of smallness vs smoothness
        Wz_diag = self.W_grav_inv # 1D numpy array
        
        delta_m_grav = m_grav - self.m0_grav
        Wz_delta_m = Wz_diag * delta_m_grav
        
        phi_small_grav = 0.5 * self.tau_grav * alpha_s * np.sum(Wz_delta_m**2)
        g_small_grav = self.tau_grav * alpha_s * (Wz_diag * Wz_delta_m)  # Since Wz_diag is diagonal, (W.T W m) = W^2 m
        
        phi_s_grav = phi_smooth_grav + phi_small_grav
        g_reg_grav = g_smooth_grav + g_small_grav
        
        total_g_grav = self.lambda_grav * (g_data_grav + g_reg_grav)
        
        # 3. Cross-Gradient
        phi_cg, g_cg_mt, g_cg_grav = self.compute_cross_gradient(m_mt, m_grav)
        
        # Total Objective
        obj = (self.lambda_mt * (phi_d_mt + phi_s_mt) + 
               self.lambda_grav * (phi_d_grav + phi_s_grav) + 
               self.beta_cg * phi_cg)
               
        # Total Gradient
        grad_mt = total_g_mt + self.beta_cg * g_cg_mt
        grad_grav = total_g_grav + self.beta_cg * g_cg_grav
        grad_total = np.concatenate([grad_mt, grad_grav])
        
        if self.iteration % 1 == 0:
            print(f"[JointCG] Iter {self.iteration:03d} | Obj: {obj:.3e} | "
                  f"MT(d={phi_d_mt:.1e}) Grav(d={phi_d_grav:.1e}) CG={phi_cg:.1e}", flush=True)
            
        self.iteration += 1
        
        return obj, grad_total

    def invert(self, callback=None):
        print(f"[JointCG] Starting L-BFGS-B Optimization", flush=True)
        print(f"[JointCG] lambda_mt={self.lambda_mt}, lambda_grav={self.lambda_grav}, beta_cg={self.beta_cg}", flush=True)
        
        m_init = np.concatenate([self.m0_mt, self.m0_grav])
        
        # Bounds
        bounds_mt = [(self.cfg.mt.log10_rho_min, self.cfg.mt.log10_rho_max)] * self.n_cells
        bounds_grav = [(self.cfg.grav.rho_min_gcc, self.cfg.grav.rho_max_gcc)] * self.n_cells
        bounds = bounds_mt + bounds_grav
        
        self.iteration = 0
        
        # Run optimizer
        res = minimize(
            fun=self._objective_func,
            x0=m_init,
            method='L-BFGS-B',
            jac=True, # _objective_func returns (f, g)
            bounds=bounds,
            callback=callback,
            options={
                'disp': True,
                'maxiter': self.cfg.joint.n_iter_joint,
                'ftol': 1e-6,
                'gtol': 1e-4,
                'maxcor': 20 # L-BFGS memory history
            }
        )
        
        print(f"[JointCG] Optimization Finished. Success: {res.success}")
        print(f"[JointCG] Message: {res.message}")
        
        m_joint_final = res.x
        m_mt_final = m_joint_final[:self.n_cells]
        m_grav_final = m_joint_final[self.n_cells:]
        
        np.save(self.out_dir / "final_m_mt_joint.npy", m_mt_final)
        np.save(self.out_dir / "final_m_grav_joint.npy", m_grav_final)
        
        return m_mt_final, m_grav_final

def derivative_check(cfg, mt_solver, G_mat, L_mat, d_obs, W_inv, m0_grav, m0_mt):
    """
    Validates analytical gradients via finite differences for verification.
    """
    print("[JointCG] Running Derivative Check on Cross-Gradient Jacobian...")
    inv = JointXGInverter(cfg, mt_solver, G_mat, L_mat, d_obs, W_inv, m0_grav, m0_mt)
    
    # Pick a random cell in the middle of the grid
    mid_idx = (cfg.grid.nz // 2) * cfg.grid.nx + (cfg.grid.nx // 2)
    
    eps = 1e-6
    
    # Compute base
    phi_cg_base, g_mt_base, g_grav_base = inv.compute_cross_gradient(m0_mt, m0_grav)
    
    # Perturb MT
    m0_mt_eps = m0_mt.copy()
    m0_mt_eps[mid_idx] += eps
    phi_cg_eps, _, _ = inv.compute_cross_gradient(m0_mt_eps, m0_grav)
    
    fd_mt = (phi_cg_eps - phi_cg_base) / eps
    an_mt = g_mt_base[mid_idx]
    
    # Perturb Grav
    m0_grav_eps = m0_grav.copy()
    m0_grav_eps[mid_idx] += eps
    phi_cg_eps2, _, _ = inv.compute_cross_gradient(m0_mt, m0_grav_eps)
    
    fd_grav = (phi_cg_eps2 - phi_cg_base) / eps
    an_grav = g_grav_base[mid_idx]
    
    print(f"  MT Deriv (Cell {mid_idx}): Num={fd_mt:.6e}, An={an_mt:.6e} | Diff={abs(fd_mt-an_mt):.2e}")
    print(f"  Grav Deriv (Cell {mid_idx}): Num={fd_grav:.6e}, An={an_grav:.6e} | Diff={abs(fd_grav-an_grav):.2e}")
    
    if abs(fd_mt-an_mt) < 1e-4 and abs(fd_grav-an_grav) < 1e-4:
        print("[JointCG] [OK] Derivative check PASSED.")
        return True
    else:
        print("[JointCG] [FAIL] Derivative check FAILED.")
        return False
