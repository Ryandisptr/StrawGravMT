"""
Diagnostics for gravity kernel orientation.
Places a dense block at different X positions and checks where the gravity peaks.
Also checks the sign of the response (downward pull = positive CBA convention).
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, ".")
from forward_grav_qiang2023 import build_gravity_kernel, dpred_mgal

def test():
    nx, nz = 50, 20
    Lx, Lz = 10000.0, 2000.0
    x_edges = np.linspace(0, Lx, nx + 1)
    z_edges = np.linspace(0, Lz, nz + 1)
    obs_x   = np.linspace(0, Lx, nx + 1)

    print("Building kernel...")
    G = build_gravity_kernel(obs_x, x_edges, z_edges, y_width=20000.0)
    print(f"G shape: {G.shape}, max|G|={np.max(np.abs(G)):.4e}")

    n_cells = nx * nz

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    test_ix = [10, nx//2, nx-5]   # left, centre, right
    labels  = ["Left (ix=10)", "Centre", "Right (ix=45)"]

    for ax, ix_t, lbl in zip(axes, test_ix, labels):
        iz_t = nz // 4            # shallow block (quarter depth)
        cell_idx = iz_t * nx + ix_t   # row-major: iz outer, ix inner
        m = np.zeros(n_cells)
        m[cell_idx] = 1.0         # 1 g/cc contrast

        d = dpred_mgal(G, m)
        peak_x = obs_x[np.argmax(d)]
        cell_x = 0.5 * (x_edges[ix_t] + x_edges[ix_t + 1])

        ax.plot(obs_x, d)
        ax.axvline(cell_x, color='r', linewidth=2, label=f"Cell centre X={cell_x:.0f} m")
        ax.axvline(peak_x, color='g', linestyle='--', label=f"Peak at X={peak_x:.0f} m")
        ax.set_title(lbl + f"  →  cell @X={cell_x:.0f}, peak @X={peak_x:.0f}")
        ax.legend()
        ax.set_xlabel("Station X (m)")
        ax.set_ylabel("gz (mGal / g/cc)")

        print(f"[{lbl}] cell_X={cell_x:.0f}  peak_X={peak_x:.0f}  sign_ok={peak_x > 0}")

    plt.tight_layout()
    plt.savefig("test_kernel_debug.png", dpi=120)
    print("Saved test_kernel_debug.png")

if __name__ == "__main__":
    test()
