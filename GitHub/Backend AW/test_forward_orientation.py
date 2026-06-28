
import numpy as np
import matplotlib.pyplot as plt
from forward_grav_qiang2023 import build_gravity_kernel, dpred_mgal

def test_orientation():
    # Setup simple grid
    x_edges = np.linspace(0, 10000, 101) # 0 to 10km
    z_edges = np.linspace(0, 5000, 51)   # 0 to 5km
    obs_x = np.linspace(0, 10000, 101)   # Stations
    
    # Build kernel
    G = build_gravity_kernel(obs_x, x_edges, z_edges, y_width=20000.0)
    
    # Create model with mass at RIGHT (High X)
    # Cell indices: ix changes fastest (row major) or slowest?
    # In build_gravity_kernel: ix is inner loop of meshgrid creation but flattened?
    # X1, Z1 = np.meshgrid(x_edges[:-1], z_edges[:-1])
    # x1_all = X1.ravel()
    # Let's find index of cell at X=8000, Z=1000
    
    nx = len(x_edges) - 1
    nz = len(z_edges) - 1
    
    # Meshgrid default is 'xy' indexing: X is columns (last index), Z is rows (first index).
    # X1 shape (nz, nx).
    # Ravel flattens row by row (Z0, all X... then Z1, all X...)
    # So index = iz * nx + ix.
    
    ix_target = int(0.8 * nx) # Right side
    iz_target = int(0.2 * nz) # Shallow
    idx = iz_target * nx + ix_target
    
    m = np.zeros(nx * nz)
    m[idx] = 1.0 # 1 g/cc contrast
    
    # Forward
    d = dpred_mgal(G, m)
    
    # Plot
    plt.figure()
    plt.plot(obs_x, d, label='Response of Mass at X=8000')
    plt.axvline(x=8000, color='r', linestyle='--', label='Mass Location')
    plt.legend()
    plt.title("Test Orientation: Mass at High X")
    plt.savefig("test_orientation.png")
    print(f"Peak is at X={obs_x[np.argmax(d)]}")

if __name__ == "__main__":
    test_orientation()
