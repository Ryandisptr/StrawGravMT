"""
1D sanity check for the MT forward solver.
For a homogeneous halfspace of resistivity rho_bg,
the analytical impedance is:
  Z = (1+j) * sqrt(omega * mu0 * rho_bg / 2)
Check that the PDE solution matches this.
"""
import numpy as np
import sys
sys.path.insert(0, ".")
from inv_mt_nlcg import MtSingleFreqPDE, MU0

def check_1d():
    nx, nz = 30, 30
    dx = dz = 1000.0  # 1 km cells
    rho_bg = 100.0    # 100 Ohm·m halfspace
    freq = 1.0        # 1 Hz

    omega = 2.0 * np.pi * freq
    sig_bg = 1.0 / rho_bg
    sigma = np.full(nx * nz, sig_bg)

    # Analytical
    Z_analytic = (1.0 + 1.0j) * np.sqrt(omega * MU0 * rho_bg / 2.0)
    rho_analytic = np.abs(Z_analytic)**2 / (omega * MU0)
    ph_analytic  = np.degrees(np.arctan2(Z_analytic.imag, Z_analytic.real))

    print(f"Analytic  |Z|={np.abs(Z_analytic):.4e}  rho={rho_analytic:.1f} Ohm-m  phase={ph_analytic:.1f} deg")

    solver = MtSingleFreqPDE(nx, nz, dx, dz, freq, rho_bg=rho_bg)
    
    import scipy.sparse.linalg as spla

    # TE
    A_te, b_te = solver.build_system_te(sigma)
    ex = spla.spsolve(A_te, b_te)
    ex_2d = ex.reshape(nz, nx)
    col = nx // 2
    ex_surf = ex_2d[0, col]
    dex_dz  = (ex_2d[1, col] - ex_2d[0, col]) / dz
    hy_surf = dex_dz / (1j * omega * MU0)
    Z_te_num = ex_surf / (hy_surf + 1e-20)
    rho_te_num = np.abs(Z_te_num)**2 / (omega * MU0)
    ph_te_num  = np.degrees(np.arctan2(Z_te_num.imag, Z_te_num.real))
    print(f"Num TE    |Z|={np.abs(Z_te_num):.4e}  rho={rho_te_num:.1f} Ohm-m  phase={ph_te_num:.1f} deg")

    # TM
    A_tm, b_tm = solver.build_system_tm(sigma)
    hx = spla.spsolve(A_tm, b_tm)
    hx_2d = hx.reshape(nz, nx)
    hx_surf = hx_2d[0, col]
    dhx_dz  = (hx_2d[1, col] - hx_2d[0, col]) / dz
    sig_surf = sigma.reshape(nz, nx)[0, col]
    ey_surf  = -(1.0 / sig_surf) * dhx_dz
    Z_tm_num = ey_surf / (hx_surf + 1e-20)
    rho_tm_num = np.abs(Z_tm_num)**2 / (omega * MU0)
    ph_tm_num  = np.degrees(np.arctan2(Z_tm_num.imag, Z_tm_num.real))
    print(f"Num TM    |Z|={np.abs(Z_tm_num):.4e}  rho={rho_tm_num:.1f} Ohm-m  phase={ph_tm_num:.1f} deg")

    err_te = abs(rho_te_num - rho_analytic) / rho_analytic * 100
    err_tm = abs(rho_tm_num - rho_analytic) / rho_analytic * 100
    print(f"\nError TE rho: {err_te:.1f}%   TM rho: {err_tm:.1f}%")
    
    if err_te < 20 and err_tm < 20:
        print("✓ PASS: Solver is consistent with 1D analytic.")
    else:
        print("✗ FAIL: Solver does NOT match analytic — check BCs!")

if __name__ == "__main__":
    check_1d()
