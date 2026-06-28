from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

MU0 = 4e-7 * np.pi

@dataclass
class MtPred:
    station_id: str
    freq_hz: np.ndarray
    rhoa_TE: np.ndarray
    ph_TE_deg: np.ndarray
    rhoa_TM: np.ndarray
    ph_TM_deg: np.ndarray

def _halfspace_impedance(freq_hz: np.ndarray, rho_ohmm: np.ndarray) -> np.ndarray:
    """
    Uniform half-space impedance magnitude/phase:
      Z = (1+i) * sqrt(ω μ ρ / 2)
    so that ρa = |Z|^2 / (μ ω) = ρ and phase = 45°.
    """
    w = 2.0 * np.pi * freq_hz
    return (1.0 + 1.0j) * np.sqrt(w * MU0 * rho_ohmm / 2.0)

def _skin_depth_m(freq_hz: np.ndarray, rho_ohmm: np.ndarray) -> np.ndarray:
    # δ ≈ 503 * sqrt(ρ / f) [m] for SI units
    f = np.maximum(freq_hz, 1e-12)
    return 503.0 * np.sqrt(np.maximum(rho_ohmm, 1e-12) / f)

def solve_mt_forward(
    freq_hz: np.ndarray,
    st_idx: Dict[str, int],
    log10_rho_model: np.ndarray,   # length nC (nx*nz)
    nx: int,
    nz: int,
    dz: float,
    log10_rho_min: float,
    log10_rho_max: float,
) -> Dict[str, MtPred]:
    """
    "Zhou effective-GN style" fast forward for 2D profile:
    - We do not solve full 2D FEM here (too heavy for SPSA/iterative prototyping).
    - We compute per-station, per-frequency *effective* resistivity by depth-weighted
      average (skin-depth weighting) beneath the station column.
    - TE/TM are made slightly different by using different averaging (arithmetic vs harmonic)
      + a small lateral coupling to adjacent columns (mimics 2D effect).
    This makes predicted curves stable and in realistic ranges, enabling inversion scaffolding.
    """
    m = np.clip(log10_rho_model, log10_rho_min, log10_rho_max)
    rho = 10.0 ** m
    rho2d = rho.reshape((nz, nx))

    z = (np.arange(nz) + 0.5) * dz  # centers

    out: Dict[str, MtPred] = {}
    for sid, ix in st_idx.items():
        # small lateral neighborhood (2.5D-ish)
        iL = max(ix - 1, 0)
        iR = min(ix + 1, nx - 1)
        col0 = rho2d[:, ix]
        colL = rho2d[:, iL]
        colR = rho2d[:, iR]

        # lateral blend
        col_te = 0.6 * col0 + 0.2 * colL + 0.2 * colR
        # harmonic-like for TM
        col_tm = 1.0 / (0.6 / np.maximum(col0, 1e-12) + 0.2 / np.maximum(colL, 1e-12) + 0.2 / np.maximum(colR, 1e-12))

        rhoa_te = np.zeros_like(freq_hz, dtype=float)
        rhoa_tm = np.zeros_like(freq_hz, dtype=float)
        ph_te = np.zeros_like(freq_hz, dtype=float)
        ph_tm = np.zeros_like(freq_hz, dtype=float)

        for fi, f in enumerate(freq_hz):
            # skin depth weights
            delta_te = _skin_depth_m(np.array([f]), np.array([np.median(col_te)]))[0]
            delta_tm = _skin_depth_m(np.array([f]), np.array([np.median(col_tm)]))[0]

            w_te = np.exp(-z / max(delta_te, 1.0))
            w_tm = np.exp(-z / max(delta_tm, 1.0))

            # normalized
            w_te = w_te / np.sum(w_te)
            w_tm = w_tm / np.sum(w_tm)

            rho_eff_te = float(np.sum(w_te * col_te))
            # for TM use log-average (stabilize)
            rho_eff_tm = float(np.exp(np.sum(w_tm * np.log(np.maximum(col_tm, 1e-12)))))

            # impedance half-space
            Zte = _halfspace_impedance(np.array([f]), np.array([rho_eff_te]))[0]
            Ztm = _halfspace_impedance(np.array([f]), np.array([rho_eff_tm]))[0]

            w = 2.0 * np.pi * f
            rhoa_te[fi] = (abs(Zte) ** 2) / (MU0 * w)
            rhoa_tm[fi] = (abs(Ztm) ** 2) / (MU0 * w)
            ph_te[fi] = np.degrees(np.arctan2(Zte.imag, Zte.real))
            ph_tm[fi] = np.degrees(np.arctan2(Ztm.imag, Ztm.real))

        out[sid] = MtPred(
            station_id=sid,
            freq_hz=freq_hz.copy(),
            rhoa_TE=rhoa_te,
            ph_TE_deg=ph_te,
            rhoa_TM=rhoa_tm,
            ph_TM_deg=ph_tm,
        )
    return out


def solve_mt_forward_pde2d(
    freq_hz: np.ndarray,
    log10_rho_model: np.ndarray,
    nx: int,
    nz: int,
    dx: float,
    dz: float,
    rho_bg_ohmm: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Experimental 2D PDE forward (frequency-domain, isotropic).
    WARNING: This is a diagnostic prototype (not yet production-grade).
    - TE: solve scalar Helmholtz for Ex: ∇²Ex + i ω μ σ Ex = 0
    - TM: solve scalar equation for Hx: ∇·(1/σ ∇Hx) + i ω μ Hx = 0
    Returns (Zxy, Zyx) at the surface for each x and frequency.

    For stability we use simple Robin top boundary based on background half-space impedance,
    and Dirichlet 0 at sides/bottom.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    m = np.asarray(log10_rho_model, float).reshape((nz, nx))
    rho = 10.0 ** m
    sigma = 1.0 / np.maximum(rho, 1e-12)

    # indices
    def idx(k, i):
        return k * nx + i

    nN = nx * nz
    Zxy = np.zeros((freq_hz.size, nx), dtype=complex)
    Zyx = np.zeros((freq_hz.size, nx), dtype=complex)

    for fi, f in enumerate(freq_hz):
        w = 2.0 * np.pi * float(f)
        # background impedance for Robin BC
        Zbg = _halfspace_impedance(np.array([f]), np.array([rho_bg_ohmm]))[0]

        # ---------- TE (Ex) ----------
        rows=[]; cols=[]; vals=[]; b=np.zeros(nN, dtype=complex)
        for k in range(nz):
            for i in range(nx):
                p = idx(k,i)
                # boundary: sides & bottom Dirichlet Ex=0
                if i==0 or i==nx-1 or k==nz-1:
                    rows.append(p); cols.append(p); vals.append(1.0)
                    b[p]=0.0
                    continue
                # top Robin: (Ex(k=0)-Ex(k=1))/dz - i ω μ/Zbg Ex = 0
                if k==0:
                    rows += [p, p]
                    cols += [idx(0,i), idx(1,i)]
                    vals += [1.0/dz - 1j*w*MU0/Zbg, -1.0/dz]
                    b[p]=0.0
                    continue
                # interior Helmholtz with 5-pt Laplacian
                s = sigma[k,i]
                c0 = (-2.0/dx**2 - 2.0/dz**2) + 1j*w*MU0*s
                rows.append(p); cols.append(p); vals.append(c0)
                rows.append(p); cols.append(idx(k,i-1)); vals.append(1.0/dx**2)
                rows.append(p); cols.append(idx(k,i+1)); vals.append(1.0/dx**2)
                rows.append(p); cols.append(idx(k-1,i)); vals.append(1.0/dz**2)
                rows.append(p); cols.append(idx(k+1,i)); vals.append(1.0/dz**2)
        A = sp.coo_matrix((vals,(rows,cols)), shape=(nN,nN)).tocsr()
        # source: set one interior node to 1 to avoid trivial zero (acts like plane-wave normalization)
        src = idx(max(1,int(0.1*nz)), int(nx//2))
        b[src]=1.0+0.0j
        Ex = spla.spsolve(A,b).reshape((nz,nx))

        # surface Hy from derivative: Hy = (1/(i ω μ)) ∂Ex/∂z
        dEx_dz = (Ex[1,:] - Ex[0,:]) / dz
        Hy = dEx_dz / (1j*w*MU0 + 1e-30)
        Zxy[fi,:] = Ex[0,:] / (Hy + 1e-30)

        # ---------- TM (Hx) ----------
        rows=[]; cols=[]; vals=[]; b=np.zeros(nN, dtype=complex)
        for k in range(nz):
            for i in range(nx):
                p = idx(k,i)
                if i==0 or i==nx-1 or k==nz-1:
                    rows.append(p); cols.append(p); vals.append(1.0)
                    b[p]=0.0
                    continue
                if k==0:
                    # Robin: (Hx0-Hx1)/dz - sigma0*Zbg*Hx0 = 0
                    rows += [p, p]
                    cols += [idx(0,i), idx(1,i)]
                    vals += [1.0/dz - sigma[0,i]*Zbg, -1.0/dz]
                    b[p]=0.0
                    continue
                # variable-coefficient diffusion + mass term
                sxm = 0.5*(sigma[k,i]+sigma[k,i-1])
                sxp = 0.5*(sigma[k,i]+sigma[k,i+1])
                szm = 0.5*(sigma[k,i]+sigma[k-1,i])
                szp = 0.5*(sigma[k,i]+sigma[k+1,i])
                c0 = -(sxm+sxp)/dx**2 - (szm+szp)/dz**2 + 1j*w*MU0
                rows.append(p); cols.append(p); vals.append(c0)
                rows.append(p); cols.append(idx(k,i-1)); vals.append(sxm/dx**2)
                rows.append(p); cols.append(idx(k,i+1)); vals.append(sxp/dx**2)
                rows.append(p); cols.append(idx(k-1,i)); vals.append(szm/dz**2)
                rows.append(p); cols.append(idx(k+1,i)); vals.append(szp/dz**2)
        A = sp.coo_matrix((vals,(rows,cols)), shape=(nN,nN)).tocsr()
        b[src]=1.0+0.0j
        Hx = spla.spsolve(A,b).reshape((nz,nx))
        # surface Ey = (1/sigma) ∂Hx/∂z
        dHx_dz = (Hx[1,:] - Hx[0,:]) / dz
        Ey = dHx_dz / (sigma[0,:] + 1e-30)
        Zyx[fi,:] = Ey / (Hx[0,:] + 1e-30)

    return Zxy, Zyx
