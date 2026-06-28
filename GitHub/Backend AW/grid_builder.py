from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp

@dataclass
class Grid2D:
    nx: int
    nz: int
    dx: float
    dz: float

    def nC(self) -> int:
        return self.nx * self.nz

    def x_edges(self) -> np.ndarray:
        return np.arange(0.0, self.nx * self.dx + 1e-9, self.dx)

    def z_edges(self) -> np.ndarray:
        return np.arange(0.0, self.nz * self.dz + 1e-9, self.dz)

    def x_centers(self) -> np.ndarray:
        return (self.x_edges()[:-1] + self.x_edges()[1:]) * 0.5

    def z_centers(self) -> np.ndarray:
        return (self.z_edges()[:-1] + self.z_edges()[1:]) * 0.5

def build_smoothness_first_order(nx: int, nz: int, dx: float, dz: float, alpha_x: float = 1.0, alpha_z: float = 1.0) -> sp.csr_matrix:
    """
    First-order finite-difference roughness operator (Dx; Dz stacked).
    """
    nC = nx * nz
    rows = []
    cols = []
    vals = []
    r = 0

    def idx(k, i):  # (z, x)
        return k * nx + i

    # x differences
    for k in range(nz):
        for i in range(nx - 1):
            a = idx(k, i)
            b = idx(k, i + 1)
            rows += [r, r]
            cols += [a, b]
            vals += [-alpha_x / dx, alpha_x / dx]
            r += 1

    # z differences
    for k in range(nz - 1):
        for i in range(nx):
            a = idx(k, i)
            b = idx(k + 1, i)
            rows += [r, r]
            cols += [a, b]
            vals += [-alpha_z / dz, alpha_z / dz]
            r += 1

    D = sp.coo_matrix((vals, (rows, cols)), shape=(r, nC)).tocsr()
    return D

def active_mask_from_station_x(grid: Grid2D, stx: np.ndarray, window_m: float, coarsen_z: int) -> np.ndarray:
    """
    Active MT update mask: only update columns within +/- window_m of any station,
    and only every coarsen_z rows (to reduce DOF).
    """
    nx, nz = grid.nx, grid.nz
    xc = grid.x_centers()
    active_cols = np.zeros(nx, dtype=bool)
    for x in stx:
        active_cols |= (np.abs(xc - x) <= window_m)

    mask = np.zeros(nx * nz, dtype=bool)
    for k in range(nz):
        if (coarsen_z > 1) and (k % coarsen_z != 0):
            continue
        for i in range(nx):
            if active_cols[i]:
                mask[k * nx + i] = True
    return mask
