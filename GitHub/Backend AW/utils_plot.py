from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def save_gravity_curve(out_dir: Path, it: int, x_m: np.ndarray, g_obs: np.ndarray, g_cal: np.ndarray, title: str, dpi: int = 140):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(x_m, g_obs, label="obs")
    plt.plot(x_m, g_cal, label="cal")
    plt.xlabel("Distance (m)")
    plt.ylabel("Gravity (mGal)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"gravity_curve_iter_{it:03d}.png", dpi=dpi)
    plt.close()

def save_mt_curves(out_dir: Path, it: int, sid: str, freq_hz: np.ndarray,
                   obs_te_rhoa, cal_te_rhoa, obs_tm_rhoa, cal_tm_rhoa,
                   obs_te_ph, cal_te_ph, obs_tm_ph, cal_tm_ph, dpi: int = 140):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # rhoa
    plt.figure()
    plt.semilogx(freq_hz, obs_te_rhoa, label="TE obs")
    plt.semilogx(freq_hz, cal_te_rhoa, label="TE cal")
    plt.semilogx(freq_hz, obs_tm_rhoa, label="TM obs")
    plt.semilogx(freq_hz, cal_tm_rhoa, label="TM cal")
    plt.gca().invert_xaxis()
    plt.yscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("App. resistivity (ohm-m)")
    plt.title(f"MT rhoa — {sid} (iter {it})")
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"mt_rhoa_{sid}_iter_{it:03d}.png", dpi=dpi)
    plt.close()


def save_mt_panel(out_dir: Path, it: int, station_ids: list[str], freq_hz: np.ndarray,
                  obs_te_rhoa: np.ndarray, cal_te_rhoa: np.ndarray,
                  obs_tm_rhoa: np.ndarray, cal_tm_rhoa: np.ndarray,
                  obs_te_ph: np.ndarray, cal_te_ph: np.ndarray,
                  obs_tm_ph: np.ndarray, cal_tm_ph: np.ndarray,
                  dpi: int = 140):
    """Save MT fit plots for **all stations**.

    For each station, create a single figure:
      - top: apparent resistivity (log y)
      - bottom: phase (degrees)

    This reduces image count vs separate rhoa/phase figures and avoids the
    "only MT-11" issue.

    Arrays are shaped (Ns, Nf).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Ns = len(station_ids)
    for i, sid in enumerate(station_ids):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)

        # rhoa
        ax1.semilogx(freq_hz, obs_te_rhoa[i], label="TE obs")
        ax1.semilogx(freq_hz, cal_te_rhoa[i], label="TE cal")
        ax1.semilogx(freq_hz, obs_tm_rhoa[i], label="TM obs")
        ax1.semilogx(freq_hz, cal_tm_rhoa[i], label="TM cal")
        ax1.invert_xaxis()
        ax1.set_yscale("log")
        ax1.set_ylabel("App. resistivity (ohm-m)")
        ax1.grid(True, which="both", linestyle="--", alpha=0.35)
        ax1.legend(loc="best", fontsize=9)
        ax1.set_title(f"MT fit — {sid} (iter {it})")

        # phase
        ax2.semilogx(freq_hz, obs_te_ph[i], label="TE obs")
        ax2.semilogx(freq_hz, cal_te_ph[i], label="TE cal")
        ax2.semilogx(freq_hz, obs_tm_ph[i], label="TM obs")
        ax2.semilogx(freq_hz, cal_tm_ph[i], label="TM cal")
        ax2.invert_xaxis()
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Phase (deg)")
        ax2.grid(True, which="both", linestyle="--", alpha=0.35)

        plt.tight_layout()
        fig.savefig(out_dir / f"mt_fit_{sid}_iter_{it:03d}.png", dpi=dpi)
        plt.close(fig)

def save_section(out_dir: Path, it: int, x_edges: np.ndarray, z_edges: np.ndarray, M: np.ndarray,
                 title: str, cbar: str, cmap: str, vmin: float, vmax: float, dpi: int, fname: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    # M is (nz,nx)
    plt.imshow(M, extent=[x_edges[0], x_edges[-1], z_edges[-1], z_edges[0]],
               aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.title(title)
    cb = plt.colorbar()
    cb.set_label(cbar)
    plt.tight_layout()
    plt.savefig(out_dir / f"{fname}_iter_{it:03d}.png", dpi=dpi)
    plt.close()

def save_cm_scatter(out_dir: Path, it: int, m_res: np.ndarray, m_den: np.ndarray, dpi: int = 140):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Filter out background points to focus on anomalies
    # Assuming bg rho ~ 2.0 (log10(100)) and density ~ 2.67
    # We can detect "active" cells by deviation from mean or median, 
    # but strictly speaking, background is rho=100, den=2.67.
    # Let's filter points with small gradients or small deviations.
    
    # Simple deviation filter:
    bg_res = 2.0
    bg_den = 2.67
    tol_res = 0.05 # log10 unit
    tol_den = 0.01 # g/cc
    
    mask = (np.abs(m_res - bg_res) > tol_res) | (np.abs(m_den - bg_den) > tol_den)
    
    # If too few points, show all
    if np.sum(mask) < 10:
        mask[:] = True

    plt.figure()
    plt.scatter(m_res[mask], m_den[mask], s=5, alpha=0.4, c='blue', edgecolors='none')
    # Plot background cluster as faint grey
    plt.scatter(m_res[~mask], m_den[~mask], s=1, alpha=0.05, c='grey')
    
    plt.xlabel("log10 rho (ohm-m)")
    plt.ylabel("density (g/cc)")
    plt.title(f"Correspondence map (iter {it})")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / f"corr_map_iter_{it:03d}.png", dpi=dpi)
    plt.close()

def save_xg_map(out_dir: Path, it: int, x_edges: np.ndarray, z_edges: np.ndarray, t: np.ndarray, dpi: int = 140, cmap: str = "rainbow_r"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.imshow(t, extent=[x_edges[0], x_edges[-1], z_edges[-1], z_edges[0]],
               aspect="auto", cmap=cmap, interpolation="nearest")
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.title(f"Cross-gradient t (iter {it})")
    cb = plt.colorbar()
    cb.set_label("cross-gradient t")
    plt.tight_layout()
    plt.savefig(out_dir / f"cross_grad_t_iter_{it:03d}.png", dpi=dpi)
    plt.close()

def save_map_with_profile(out_dir: Path, x_nodes: np.ndarray, y_nodes: np.ndarray, 
                          val: np.ndarray, title: str, dpi: int = 140):
    """
    Scatter plot of stations color-coded by value (CBA).
    x_nodes, y_nodes: original coordinates
    val: value to color (e.g. CBA)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(x_nodes, y_nodes, c=val, cmap="turbo", s=50, edgecolors="k", zorder=3)
    
    # Plot connecting line to show ordering
    plt.plot(x_nodes, y_nodes, "k-", alpha=0.3, zorder=2, label="Profile Path")
    
    # Annotate start and end indices
    if x_nodes.size > 0:
        plt.text(x_nodes[0], y_nodes[0], "START(0)", fontsize=9, fontweight="bold", ha="right", va="bottom")
        plt.text(x_nodes[-1], y_nodes[-1], f"END({x_nodes.size-1})", fontsize=9, fontweight="bold", ha="left", va="top")
        
    cb = plt.colorbar(sc)
    cb.set_label("CBA (mGal)")
    plt.xlabel("X / Easting")
    plt.ylabel("Y / Northing")
    plt.title(title)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend()
    plt.axison = True
    plt.gca().set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    plt.savefig(out_dir / f"{title.replace(' ', '_')}.png", dpi=dpi)
    plt.close()

def save_convergence_plot(out_dir: Path, iterations: list[int], rms_list: list[float], labels: list[str], title: str, dpi: int = 140, fname: str = "convergence"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    
    # Single or Multi-line
    # If rms_list is list of lists? No, user asked for "grafik rms tiap iterasi".
    # Assuming simple use case: plotting one metric, or I can support multiple.
    
    # Let's assume input can be list of lists or single list.
    # But usually simple plot is enough.
    # If labels has >1, expect RMS to be list of lists.
    
    if isinstance(rms_list[0], (list, np.ndarray)):
        # Multi line
        for i, ys in enumerate(rms_list):
            lbl = labels[i] if i < len(labels) else f"Metric {i}"
            plt.plot(iterations, ys, 'o-', label=lbl)
    else:
        plt.plot(iterations, rms_list, 'o-', label=labels[0] if labels else "RMS")

    plt.xlabel("Iteration")
    plt.ylabel("RMS / Misfit")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.yscale("log") # Useful for convergence
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{fname}.png", dpi=dpi)
    plt.close()


def save_lithology_map(out_dir: Path, it: int, x_edges: np.ndarray, z_edges: np.ndarray, 
                       m_res: np.ndarray, m_den: np.ndarray, dpi: int = 140):
    """
    Cluster analysis of (Res, Den) pairs to classify 'Lithology Units'.
    Uses KMeans (k=4) to group pixels.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Flatten
    X = np.column_stack((m_res.ravel(), m_den.ravel()))
    
    # Normalize features for clustering
    # (Res is 0-3.5, Den is 2.4-3.0. Scale both to 0-1)
    min_vals = X.min(axis=0)
    max_vals = X.max(axis=0)
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1.0 # avoid div/0
    X_norm = (X - min_vals) / range_vals
    
    try:
        from sklearn.cluster import KMeans
        # K=4 for 4 potential quadrants (Low/Low, Low/High, High/Low, High/High)
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_norm)
        centers = kmeans.cluster_centers_ * range_vals + min_vals # denormalize
    except ImportError:
        # Fallback if sklearn missing: Quadrant binning
        mid_res = np.mean(m_res)
        mid_den = np.mean(m_den)
        labels = np.zeros(len(m_res), dtype=int)
        # 0: LowRes, LowDen
        # 1: LowRes, HighDen
        # 2: HighRes, LowDen
        # 3: HighRes, HighDen
        labels[(m_res < mid_res) & (m_den >= mid_den)] = 1
        labels[(m_res >= mid_res) & (m_den < mid_den)] = 2
        labels[(m_res >= mid_res) & (m_den >= mid_den)] = 3
        # Centers for legend (approx)
        centers = np.array([
            [mid_res-0.5, mid_den-0.1],
            [mid_res-0.5, mid_den+0.1],
            [mid_res+0.5, mid_den-0.1],
            [mid_res+0.5, mid_den+0.1]
        ])

    nz = len(z_edges) - 1
    nx = len(x_edges) - 1
    label_map = labels.reshape((nz, nx))
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    # Discrete colormap
    import matplotlib.colors as mcolors
    cmap = plt.cm.get_cmap("Set3", 4)
    
    im = ax.imshow(label_map, extent=[x_edges[0], x_edges[-1], z_edges[-1], z_edges[0]],
                   aspect="auto", cmap=cmap, interpolation="nearest", vmin=-0.5, vmax=3.5)
    
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(f"Lithology Classification (Iter {it})")
    
    # Legend
    # Create legend handles manually based on cluster centers
    handles = []
    for i in range(4):
        # Determine strictness via center relative to global mean? 
        # Or just show numeric center in legend
        cr, cd = centers[i]
        desc = f"R:{cr:.1f}, D:{cd:.2f}"
        color = cmap(i)
        import matplotlib.patches as mpatches
        patch = mpatches.Patch(color=color, label=f"Unit {i+1} ({desc})")
        handles.append(patch)
        
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.15),
              ncol=2, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.savefig(out_dir / f"lithology_map_iter_{it:03d}.png", dpi=dpi)
    plt.close()

def save_similarity_map(out_dir: Path, it: int, x_edges: np.ndarray, z_edges: np.ndarray, 
                        m_res: np.ndarray, m_den: np.ndarray, dx: float, dz: float, dpi: int = 140):
    """
    Structural Similarity Index (Cosine of gradient angle).
    +1: Parallel (Correlated)
    -1: Anti-parallel (Anti-correlated)
     0: Uncorrelated / Orthogonal
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    nz = len(z_edges) - 1
    nx = len(x_edges) - 1
    
    # Reshape
    R = m_res.reshape((nz, nx))
    D_ = m_den.reshape((nz, nx))
    
    # Gradients
    # np.gradient returns list [grad_axis0, grad_axis1] -> [d/dz, d/dx]
    # Note: image coords (row=z, col=x), so axis0 is z, axis1 is x.
    # z increases downwards? np.gradient handles index diff.
    # We care about vector alignment, so consistent orientation is enough.
    grad_R_z, grad_R_x = np.gradient(R, dz, dx)
    grad_D_z, grad_D_x = np.gradient(D_, dz, dx)
    
    # Dot product
    dot = grad_R_x * grad_D_x + grad_R_z * grad_D_z
    
    # Magnitudes
    mag_R = np.sqrt(grad_R_x**2 + grad_R_z**2)
    mag_D = np.sqrt(grad_D_x**2 + grad_D_z**2)
    
    # Cosine Similarity
    # Avoid div/0
    EPS = 1e-30
    similarity = dot / (mag_R * mag_D + EPS)
    
    # Mask out areas with tiny gradients (noise)
    # Threshold: if gradient is < 1% of max gradient, it's flat/noise.
    threshold_R = 0.05 * np.max(mag_R)
    threshold_D = 0.05 * np.max(mag_D)
    
    mask = (mag_R < threshold_R) | (mag_D < threshold_D)
    
    # Set masked areas to NaN or 0? 
    # NaN is better for plotting transparency, but let's just make them 0 (grey)
    similarity[mask] = 0.0
    
    plt.figure()
    # Use diverging colormap (RdBu): Red=-1 (Anti), Blue=+1 (Corr), White=0
    plt.imshow(similarity, extent=[x_edges[0], x_edges[-1], z_edges[-1], z_edges[0]],
               aspect="auto", cmap="RdBu", vmin=-1.0, vmax=1.0, interpolation="nearest")
    
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.title(f"Structural Similarity (Iter {it})\nBlue=Parallel, Red=Anti-Parallel")
    cb = plt.colorbar()
    cb.set_label("Cosine Similarity")
    
    plt.tight_layout()
    plt.savefig(out_dir / f"similarity_map_iter_{it:03d}.png", dpi=dpi)
    plt.close()

def save_gradient_quiver(out_dir: Path, it: int, x_edges: np.ndarray, z_edges: np.ndarray, 
                         m_res: np.ndarray, m_den: np.ndarray, dx: float, dz: float, dpi: int = 140):
    """
    Quiver plot of spatial gradients for Resistance (Blue) and Density (Red).
    Shows alignment vectors.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    nz = len(z_edges) - 1
    nx = len(x_edges) - 1
    
    # Reshape
    R = m_res.reshape((nz, nx))
    D_ = m_den.reshape((nz, nx))
    
    # Gradients (z, x)
    gR_z, gR_x = np.gradient(R, dz, dx)
    gD_z, gD_x = np.gradient(D_, dz, dx)
    
    # Coordinate grids
    xc = (x_edges[:-1] + x_edges[1:]) * 0.5
    zc = (z_edges[:-1] + z_edges[1:]) * 0.5
    X, Z = np.meshgrid(xc, zc) # (nz, nx)
    
    # Downsample for cleaner arrows (e.g. every 3rd or 5th point)
    df = 4
    sl_z = slice(None, None, df) # full z range might be small enough? let's decimate x
    sl_x = slice(None, None, df)
    
    X_s = X[sl_z, sl_x]
    Z_s = Z[sl_z, sl_x]
    
    # Normalize vectors for visualization (we care about direction)
    def normalize(u, v):
        mag = np.sqrt(u**2 + v**2)
        # Avoid div by zero
        mag[mag < 1e-12] = 1.0
        return u/mag, v/mag
    
    # MT Vectors (Blue)
    u_R, v_R = gR_x[sl_z, sl_x], gR_z[sl_z, sl_x] 
    # Flip z for plotting? plt.quiver X,Y. Y increases UP. z increases DOWN.
    # If we plot with Y=Z, and invert axis, gradients match image derivative.
    # In matplotlib image coords, positive row index moves down.
    # gradient returns d/d_row. So +ve gradient means increasing value downwards.
    # If we plot on Y axis (depth -ve or inverted Y), a downward increase is -ve Y direction.
    # Let's just trust visualization relative to image.
    
    u_R_n, v_R_n = normalize(u_R, v_R)
    
    # Grav Vectors (Red)
    u_D, v_D = gD_x[sl_z, sl_x], gD_z[sl_z, sl_x]
    u_D_n, v_D_n = normalize(u_D, v_D)
    
    plt.figure(figsize=(10, 6))
    
    # We can plot on top of the structure (e.g. density) or just white bg.
    # Let's use white bg for clarity of arrows.
    
    # MT Arrow
    Q1 = plt.quiver(X_s, Z_s, u_R_n, v_R_n, color='blue', scale=30, width=0.003, label='MT Grad')
    
    # Grav Arrow
    Q2 = plt.quiver(X_s, Z_s, u_D_n, v_D_n, color='red', scale=30, width=0.003, label='Grav Grad', pivot='tail')
    # Slight offset? Hard to see if perfectly aligned. 
    # Maybe make one thicker/transparent?
    
    plt.gca().invert_yaxis()
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.title(f"Gradient Coupling Vectors (Iter {it})\nBlue=MT, Red=Gravity")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"gradient_quiver_iter_{it:03d}.png", dpi=dpi)
    plt.close()

def save_misfit_profile(out_dir: Path, it: int, x_nodes: np.ndarray, 
                        g_obs: np.ndarray, g_cal: np.ndarray, 
                        mt_rms_per_station: np.ndarray = None, st_x: np.ndarray = None, dpi: int = 140):
    """
    Profile plot of Gravity Misfit and MT RMS per station.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    resid_g = g_obs - g_cal
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    # Plot Gravity Residual line
    ax1.plot(x_nodes, resid_g, 'r-', label="Grav Resid (mGal)")
    ax1.axhline(0, color='k', linestyle='--', alpha=0.5)
    ax1.set_xlabel("Distance (m)")
    ax1.set_ylabel("Gravity Residual (mGal)", color='r')
    ax1.tick_params(axis='y', labelcolor='r')
    
    # Plot MT RMS bar if provided
    if mt_rms_per_station is not None and st_x is not None:
        ax2 = ax1.twinx()
        width = 500 # bar width in meters
        ax2.bar(st_x, mt_rms_per_station, width=width, color='b', alpha=0.3, label="MT RMS")
        ax2.set_ylabel("MT RMS", color='b')
        ax2.tick_params(axis='y', labelcolor='b')
        
    plt.title(f"Data Misfit Profile (Iter {it})")
    plt.tight_layout()
    plt.savefig(out_dir / f"misfit_profile_iter_{it:03d}.png", dpi=dpi)
    plt.close()
    fig.tight_layout()
    plt.savefig(out_dir / f"misfit_profile_iter_{it:03d}.png", dpi=dpi)
    plt.close()
