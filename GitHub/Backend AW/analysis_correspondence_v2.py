
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr, gaussian_kde
import sys

sys.path.append(".")
# Try to import config to get grid dims
from config import make_config

def plot_density_scatter(ax, x, y, title):
    # Calculate density
    xy = np.vstack([x, y])
    try:
        z = gaussian_kde(xy)(xy)
        # Sort for better plotting (dense on top)
        idx = z.argsort()
        x, y, z = x[idx], y[idx], z[idx]
        sc = ax.scatter(x, y, c=z, s=15, cmap='jet', alpha=0.6)
        # plt.colorbar(sc, ax=ax, label='Point Density') # Shared colorbar later?
    except:
        # Fallback if Singular matrix (e.g. constant values)
        sc = ax.scatter(x, y, c='b', s=15, alpha=0.6)
        
    # Fit line
    if len(x) > 2:
        m, c = np.polyfit(x, y, 1)
        r, _ = pearsonr(x, y)
        xx = np.linspace(x.min(), x.max(), 100)
        ax.plot(xx, m*xx + c, 'k--', lw=2, label=f"R = {r:.3f}")
        ax.legend(loc='upper right')
        
    ax.set_xlabel("Log10 Resistivity")
    ax.set_ylabel("Density (g/cc)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

def analyze_correspondence_v2():
    cfg = make_config(root=".")
    nx = cfg.grid.nx
    nz = cfg.grid.nz
    dz = cfg.grid.dz # Assuming uniform dz for splitting logic
    
    # Path to Real Output
    out_dir = Path("output") / "04_joint_xg_from_scratch"
    if not out_dir.exists():
        # Try full path if running from root relative
        out_dir = Path("Backend/output/04_joint_xg_from_scratch")
        
    if not out_dir.exists():
        print("Error: Output directory not found.")
        return

    print(f"[INFO] Loading models from {out_dir}...")
    try:
        m_den = np.load(out_dir / "final_m_den.npy")
        m_res = np.load(out_dir / "final_m_res.npy")
    except FileNotFoundError:
        print("Error: Model files missing.")
        return

    # Ensure shape
    if m_den.size != nx * nz:
        print(f"[WARN] Model size {m_den.size} != grid {nx}*{nz}={nx*nz}. Using flat array without depth info?")
        # If mismatch, we can't do depth splitting accurately.
        # Fallback to single plot density
        nz = 1; nx = m_den.size
        m_den_2d = m_den.reshape(1, -1)
        m_res_2d = m_res.reshape(1, -1)
        Z_depth = np.zeros_like(m_den_2d)
    else:
        m_den_2d = m_den.reshape(nz, nx)
        m_res_2d = m_res.reshape(nz, nx)
        # Create Depth Array
        # z index 0 is top
        z_vec = np.arange(nz) * dz + (dz/2)
        Z_depth = np.tile(z_vec[:, np.newaxis], (1, nx))

    # Flatten for plotting
    data_den = m_den_2d.flatten()
    data_res = m_res_2d.flatten()
    data_z = Z_depth.flatten()
    
    # Filter Background (optional, keep it clean)
    # Removing exact starting model values helps visualization
    mask_bg = (np.abs(data_res - 2.0) < 0.05) & (np.abs(data_den - 2.67) < 0.01)
    
    # Active Data
    valid = ~mask_bg
    d_den = data_den[valid]
    d_res = data_res[valid]
    d_z = data_z[valid]
    
    print(f"Analyzing {len(d_den)} active points...")
    
    # Split Shallow vs Deep
    # Threshold: 1500m (Change if needed)
    z_thresh = 1500.0
    mask_shallow = d_z < z_thresh
    mask_deep = d_z >= z_thresh
    
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. All Data
    plot_density_scatter(axs[0], d_res, d_den, "All Depths")
    
    # 2. Shallow
    if np.sum(mask_shallow) > 10:
        plot_density_scatter(axs[1], d_res[mask_shallow], d_den[mask_shallow], f"Shallow (< {z_thresh}m)")
    else:
        axs[1].text(0.5, 0.5, "No Shallow Data", ha='center')
        
    # 3. Deep
    if np.sum(mask_deep) > 10:
        plot_density_scatter(axs[2], d_res[mask_deep], d_den[mask_deep], f"Deep (>= {z_thresh}m)")
    else:
        axs[2].text(0.5, 0.5, "No Deep Data", ha='center')
        
    plt.tight_layout()
    out_path = out_dir / "analysis_correspondence_depth_split.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    analyze_correspondence_v2()
