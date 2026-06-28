from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

@dataclass
class LsqrResult:
    drho_kgm3: np.ndarray
    n_iter: int
    rnorm: float
    trend_b0: float = 0.0
    trend_b1: float = 0.0

def invert_density_contrast_lsqr(
    G: np.ndarray,          # (Ng, nC) in mGal/(kg/m3)
    d_obs: np.ndarray,      # (Ng,) in mGal
    sigma: float,           # scalar in mGal
    D: sp.csr_matrix,       # (nR, nC)
    alpha: float,
    damp: float,
    max_iter: int,
    x_m: Optional[np.ndarray] = None,
    # If solve_update=True, the solver returns an update dm around m0_kgm3.
    # Use this for iterative Gauss-Newton / Landweber style updates:
    #   m <- m0 + eta * dm
    m0_kgm3: Optional[np.ndarray] = None,
    solve_update: bool = False,
    # If True, include (c0 + c1*x) in the data equation and solve for it.
    # IMPORTANT: do NOT use fit_trend=True if you already detrended d_obs.
    fit_trend: bool = True,
) -> LsqrResult:
    """
    Solve:
        min || (G m + b0 + b1*x - d)/sigma ||^2 + alpha || D m ||^2
    (b0,b1) are optional "regional/trend" terms (NOT regularized).
    """
    Ng, nC = G.shape
    W = 1.0 / float(sigma)
    A1 = G * W
    b1 = d_obs * W

    if fit_trend:
        if x_m is None:
            x = np.linspace(0.0, 1.0, Ng)
        else:
            x = np.asarray(x_m, float)
            # scale to ~[0,1] to improve conditioning
            if np.ptp(x) > 0:
                x = (x - x.min()) / np.ptp(x)
        # augment with [1, x]
        A1 = np.c_[A1, np.ones(Ng)*W, x*W]
        n_unknown = nC + 2
    else:
        n_unknown = nC

    A1 = sp.csr_matrix(A1)

    if alpha > 0:
        if solve_update and m0_kgm3 is None:
            raise ValueError("solve_update=True requires m0_kgm3 (current model in kg/m^3)")

        A2 = (np.sqrt(alpha) * D).tocsr()
        # pad zeros for trend columns (no regularization)
        if fit_trend:
            A2 = sp.hstack([A2, sp.csr_matrix((A2.shape[0], 2))], format="csr")

        # Regularization RHS:
        # - absolute solve: ||D m||  -> b2 = 0
        # - update solve:   ||D(m0 + dm)|| -> D dm = -D m0
        if solve_update:
            m0 = np.asarray(m0_kgm3, dtype=float).ravel()
            if m0.size != nC:
                raise ValueError(f"m0_kgm3 length {m0.size} != nC {nC}")
            b2_core = -(np.sqrt(alpha) * (D @ m0))
            b2 = np.asarray(b2_core).ravel()
        else:
            b2 = np.zeros(A2.shape[0])
        A = sp.vstack([A1, A2], format="csr")
        b = np.r_[b1, b2]
    else:
        A = A1
        b = b1

    res = spla.lsqr(A, b, damp=float(damp), iter_lim=int(max_iter))
    xhat = res[0]
    m = xhat[:nC]
    b0 = float(xhat[nC]) if fit_trend else 0.0
    b1c= float(xhat[nC+1]) if fit_trend else 0.0
    return LsqrResult(drho_kgm3=m, n_iter=int(res[2]), rnorm=float(res[3]), trend_b0=b0, trend_b1=b1c)


def solve_gravity_tikhonov(
    G: np.ndarray | sp.csr_matrix,
    d_obs: np.ndarray,
    D: sp.csr_matrix,
    alpha: float,
    m0: Optional[np.ndarray] = None,
    depth_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int, float]:
    """
    Direct solver for Gravity with Depth Weighting.
    Solves for the physical density contrast m explicitly:
    min ||G m - d_obs||^2 + alpha^2 ||W_z D (m - m0)||^2
    """
    Ng, nC = G.shape
    if not sp.issparse(G):
        G = sp.csr_matrix(G)
        
    if depth_weights is not None:
        w_vec = np.asarray(depth_weights).ravel()
        if w_vec.size != nC:
            raise ValueError(f"depth_weights size {w_vec.size} != nC {nC}")
        
        # W_z decreases with depth so penalty costs less at depth.
        # w_vec GROWS with depth. W_z = diag(1 / w_vec).
        W_z = sp.diags(1.0 / w_vec)
        
        # Approximate row-scaling for smoothness D matrix
        # D maps nC to nR (edges). For simplicity, since D operates on z-differences,
        # weighting the columns of D (or rows roughly equally) with W_z achieves the goal
        # of reducing the penalty structurally at depth exactly as Li & Oldenburg prescribes.
        A2 = alpha * (D @ W_z) # Weighting the columns reduces penalty for deep cells natively
        G_eff = G
    else:
        G_eff = G
        A2 = alpha * D
    
    if m0 is not None:
        m0_vec = np.asarray(m0).ravel()
        b2 = - (A2 @ m0_vec)
    else:
        b2 = np.zeros(A2.shape[0])

    A_aug = sp.vstack([G_eff, A2])
    b_aug = np.concatenate([d_obs, b2])

    res = spla.lsqr(A_aug, b_aug, damp=0.0, iter_lim=2000, show=False)
    
    m_rec = res[0] # The solver now returns m_phys directly
    n_iter = res[2]
    rnorm = res[3]
    
    return m_rec, int(n_iter), float(rnorm)

def solve_gravity_cgls_iter(
    G: np.ndarray | sp.csr_matrix,
    d_obs: np.ndarray,
    D: sp.csr_matrix,
    alpha: float,
    m0: Optional[np.ndarray] = None,
    max_iter: int = 50,
    yield_every: int = 5,
    depth_weights: Optional[np.ndarray] = None,
):
    """
    CGLS with depth weighting support.
    """
    Ng, nC = G.shape
    if not sp.issparse(G):
        G = sp.csr_matrix(G)
    
    if depth_weights is not None:
        w_vec = np.asarray(depth_weights).ravel()
        W_z = sp.diags(1.0 / w_vec)
        A2 = alpha * (D @ W_z)
        G_eff = G
    else:
        G_eff = G
        A2 = alpha * D
    
    if m0 is None:
        b2 = np.zeros(A2.shape[0])
    else:
        m0_vec = np.asarray(m0).ravel()
        b2 = - (A2 @ m0_vec)

    # Operators for m_phys
    def A_dot(x):
        return np.concatenate([G_eff @ x, A2 @ x])

    def A_T_dot(y):
        y1 = y[:Ng]
        y2 = y[Ng:]
        return G_eff.T @ y1 + A2.T @ y2

    b_aug = np.concatenate([d_obs, b2])
    
    # CGLS setup
    x = np.zeros(nC)
    s = b_aug - A_dot(x)
    r = A_T_dot(s)
    p = r.copy()
    
    gamma_old = np.dot(r, r)
    
    for k in range(1, max_iter + 1):
        q = A_dot(p)
        alpha_cg = gamma_old / (np.dot(q, q) + 1e-30)
        x = x + alpha_cg * p
        s = s - alpha_cg * q
        r = A_T_dot(s)
        gamma_new = np.dot(r, r)
        beta_cg = gamma_new / (gamma_old + 1e-30)
        p = r + beta_cg * p
        gamma_old = gamma_new
        
        if k % yield_every == 0 or k == max_iter:
            res_norm = np.linalg.norm(s[:Ng])
            yield k, x, res_norm
