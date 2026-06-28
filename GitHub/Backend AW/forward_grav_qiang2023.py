from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional
import numpy as np

G_CONST = 6.67430e-11  # SI
MPS2_TO_MGAL = 1e5

@dataclass
class GravityKernel:
    Kx: np.ndarray
    Kz: np.ndarray

def _prism_g_components(x1, x2, y1, y2, z1, z2) -> Tuple[float, float, float]:
    """
    Compute integral terms for gravity acceleration components of a rectangular prism
    with corners (x1,x2), (y1,y2), (z1,z2) relative to observation point.
    z positive downward.

    This is a standard closed-form used in many gravity forward implementations.
    """
    # Based on Nagy-type formula; we implement stable log/atan form.
    def _safe_log(arg: np.ndarray | float, eps: float = 1e-30):
        # r >= |arg| in these formulas so arg+ r is non-negative, but can hit 0 at corners;
        # enforce positivity to avoid log(0) -> inf -> nan propagation.
        return np.log(np.maximum(arg, eps))

    def _F(x, y, z):
        r = np.sqrt(x*x + y*y + z*z)
        r = np.maximum(r, 1e-30)
        return (
            y*_safe_log(z + r) + z*_safe_log(y + r) - x*np.arctan2(y*z, x*r)
        )

    def _G(x, y, z):
        r = np.sqrt(x*x + y*y + z*z)
        r = np.maximum(r, 1e-30)
        return (
            x*_safe_log(z + r) + z*_safe_log(x + r) - y*np.arctan2(x*z, y*r)
        )

    def _H(x, y, z):
        r = np.sqrt(x*x + y*y + z*z)
        r = np.maximum(r, 1e-30)
        return (
            x*_safe_log(y + r) + y*_safe_log(x + r) - z*np.arctan2(x*y, z*r)
        )

    # Inclusion-exclusion over 8 corners
    xs = [x1, x2]
    ys = [y1, y2]
    zs = [z1, z2]
    Ix = 0.0
    Iy = 0.0
    Iz = 0.0
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                sgn = (-1.0) ** (i + j + k)
                Ix += sgn * _F(x, y, z)
                Iy += sgn * _G(x, y, z)
                Iz += sgn * _H(x, y, z)
    return Ix, Iy, Iz

def build_gravity_kernel(
    x_obs_m: np.ndarray,
    grid_x_edges: np.ndarray,
    grid_z_edges: np.ndarray,
    y_width_m: float,
    cache_path: Optional[Path] = None,
) -> GravityKernel:
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        ver = int(d["version"]) if ("version" in d.files) else 0
        Kx = d["Kx"]; Kz = d["Kz"]
        if ver == 2 and np.isfinite(Kx).all() and np.isfinite(Kz).all():
            return GravityKernel(Kx=Kx, Kz=Kz)
        print(f"[WARN] Gravity kernel cache invalid/outdated; rebuilding: {cache_path}", flush=True)

    Ng = x_obs_m.size
    nx = grid_x_edges.size - 1
    nz = grid_z_edges.size - 1
    nC = nx * nz

    Kx = np.zeros((Ng, nC), dtype=float)
    Kz = np.zeros((Ng, nC), dtype=float)

    y1, y2 = -0.5 * y_width_m, 0.5 * y_width_m

    col = 0
    for kz in range(nz):
        z_top = grid_z_edges[kz]
        z_bot = grid_z_edges[kz + 1]
        for ix in range(nx):
            x_left = grid_x_edges[ix]
            x_right = grid_x_edges[ix + 1]
            
            x1 = x_left - x_obs_m
            x2 = x_right - x_obs_m
            z1 = z_top
            z2 = z_bot
            
            Ix, _, Iz = _prism_g_components(x1, x2, y1, y2, z1, z2)
            Kx[:, col] = G_CONST * Ix
            Kz[:, col] = G_CONST * Iz
            col += 1

    Kx = np.nan_to_num(Kx, nan=0.0, posinf=0.0, neginf=0.0)
    Kz = np.nan_to_num(Kz, nan=0.0, posinf=0.0, neginf=0.0)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, Kx=Kx, Kz=Kz, version=np.array(2, dtype=int))

    return GravityKernel(Kx=Kx, Kz=Kz)

def dpred_mgal(kernel: GravityKernel, drho_kgm3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gx = kernel.Kx @ drho_kgm3
    gz = kernel.Kz @ drho_kgm3
    return gx * MPS2_TO_MGAL, gz * MPS2_TO_MGAL
