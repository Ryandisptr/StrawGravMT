from __future__ import annotations
from typing import Tuple
import numpy as np
import scipy.sparse as sp

EPS = 1e-12

def phi_gravity(d_obs: np.ndarray, d_cal: np.ndarray, sigma: float) -> float:
    r = (d_cal - d_obs) / float(sigma)
    r = r.ravel()
    return float(np.dot(r, r))

def _wrap_phase_deg(dphi: np.ndarray) -> np.ndarray:
    # wrap to [-180, 180]
    return (dphi + 180.0) % 360.0 - 180.0

def phi_mt_from_arrays(
    obs_te_rhoa: np.ndarray, obs_te_ph: np.ndarray,
    obs_tm_rhoa: np.ndarray, obs_tm_ph: np.ndarray,
    cal_te_rhoa: np.ndarray, cal_te_ph: np.ndarray,
    cal_tm_rhoa: np.ndarray, cal_tm_ph: np.ndarray,
    sigma_log10_rhoa: float,
    sigma_phase_deg: float,
) -> float:
    """
    MT data misfit in mixed space: log10(rhoa) + phase(deg).
    Arrays shape: (Ns, Nf)
    """
    # protect log
    def _log10(x):
        return np.log10(np.maximum(x, 1e-12))

    r1 = (_log10(cal_te_rhoa) - _log10(obs_te_rhoa)) / float(sigma_log10_rhoa)
    r2 = (_wrap_phase_deg(cal_te_ph - obs_te_ph)) / float(sigma_phase_deg)
    r3 = (_log10(cal_tm_rhoa) - _log10(obs_tm_rhoa)) / float(sigma_log10_rhoa)
    r4 = (_wrap_phase_deg(cal_tm_ph - obs_tm_ph)) / float(sigma_phase_deg)

    r = np.r_[r1.ravel(), r2.ravel(), r3.ravel(), r4.ravel()]
    return float(np.dot(r, r))

def phi_smooth(D: sp.csr_matrix, m: np.ndarray, alpha: float) -> Tuple[float, np.ndarray]:
    if alpha <= 0:
        return 0.0, np.zeros_like(m)
    v = D @ m
    phi = float(alpha * np.dot(v, v))
    grad = 2.0 * alpha * (D.T @ v)
    return phi, grad

def corr_map_fit(m1: np.ndarray, m2: np.ndarray, degree: int = 2, ridge: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit polynomial m2 ≈ f(m1) by ridge regression.
    Returns coeffs a (len=degree+1) for f(x)=a0+a1 x+... and predicted f(m1).
    """
    x = m1.ravel()
    y = m2.ravel()
    X = np.vstack([x**k for k in range(degree+1)]).T
    # ridge
    XtX = X.T @ X + ridge * np.eye(degree+1)
    Xty = X.T @ y
    a = np.linalg.solve(XtX, Xty)
    yhat = X @ a
    return a, yhat.reshape(m2.shape)

def corr_map_phi_grad(m1: np.ndarray, m2: np.ndarray, degree: int = 2, ridge: float = 1e-3) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Correspondence-map penalty:
      phi = sum (m2 - f(m1))^2
    where f is refit each call.
    """
    a, f = corr_map_fit(m1, m2, degree=degree, ridge=ridge)
    r = (m2 - f)
    phi = float(np.dot(r.ravel(), r.ravel()))
    # f'(x)
    x = m1.ravel()
    fp = np.zeros_like(x)
    for k in range(1, degree+1):
        fp += k * a[k] * x**(k-1)
    fp = fp.reshape(m1.shape)

    g2 = 2.0 * r
    g1 = -2.0 * r * fp
    return phi, g1.ravel(), g2.ravel()

def cross_gradient_phi_grad(m1: np.ndarray, m2: np.ndarray, nx: int, nz: int, dx: float, dz: float) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    2D cross-gradient (Gallardo & Meju 2004):
      t = (∂m1/∂x)(∂m2/∂z) - (∂m1/∂z)(∂m2/∂x)
      phi = sum t^2

    Returns phi, grad_m1, grad_m2, t_map (nz,nx)
    """
    M1 = m1.reshape((nz, nx))
    M2 = m2.reshape((nz, nx))

    # central diffs interior, forward/backward at boundaries
    def ddx(A):
        G = np.zeros_like(A)
        G[:, 1:-1] = (A[:, 2:] - A[:, :-2]) / (2.0 * dx)
        G[:, 0] = (A[:, 1] - A[:, 0]) / dx
        G[:, -1] = (A[:, -1] - A[:, -2]) / dx
        return G

    def ddz(A):
        G = np.zeros_like(A)
        G[1:-1, :] = (A[2:, :] - A[:-2, :]) / (2.0 * dz)
        G[0, :] = (A[1, :] - A[0, :]) / dz
        G[-1, :] = (A[-1, :] - A[-2, :]) / dz
        return G

    p = ddx(M1)
    q = ddz(M1)
    r = ddx(M2)
    s = ddz(M2)

    t = p * s - q * r
    phi = float(np.dot(t.ravel(), t.ravel()))

    # gradients (discrete divergence form)
    # g1 = -∂/∂x(2 t s) + ∂/∂z(2 t r)
    # g2 =  ∂/∂x(2 t q) - ∂/∂z(2 t p)
    A = 2.0 * t * s
    B = 2.0 * t * r
    C = 2.0 * t * q
    D = 2.0 * t * p

    g1 = -ddx(A) + ddz(B)
    g2 = ddx(C) - ddz(D)

    return phi, g1.ravel(), g2.ravel(), t
