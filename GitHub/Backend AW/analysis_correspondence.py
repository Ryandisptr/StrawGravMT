import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

def analyze_correspondence():
    root = Path(".")
    out_dir = root / "output" / "04_joint_xg_from_scratch"
    
    # Fallback if run from parent dir
    if not out_dir.exists():
        out_dir = root / "Backend" / "output" / "04_joint_xg_from_scratch"

    den_path = out_dir / "final_m_den.npy"
    res_path = out_dir / "final_m_res.npy"
    
    if not den_path.exists() or not res_path.exists():
        print(f"[ERROR] Model files not found in {out_dir}")
        print("Please run the full Joint Inversion first to generate 'final_m_den.npy' and 'final_m_res.npy'.")
        return

    print("[INFO] Loading final models...")
    m_den = np.load(den_path)
    m_res = np.load(res_path)
    
    # Filter background? 
    # Usually we want to analyze the anomalous structure.
    # Let's filter out points that are EXACTLY at the starting model (if any) or very close.
    # But usually broad features are what we care about.
    # Let's use all points but color-code them.
    
    X = m_res.reshape(-1, 1) # Feature 1: Log Resistivity
    Y = m_den.reshape(-1, 1) # Feature 2: Density
    data = np.column_stack((m_res, m_den))

    # 1. Filter Background
    # Background: Log10(100) = 2.0, Den = 2.67
    # We remove points that are 'stuck' at starting model
    tol_res = 0.05
    tol_den = 0.01
    bg_mask = (np.abs(data[:, 0] - 2.0) < tol_res) & (np.abs(data[:, 1] - 2.67) < tol_den)
    
    n_bg = np.sum(bg_mask)
    print(f"[INFO] Filtering Background Points: Removed {n_bg} points ({(n_bg/len(data))*100:.1f}%)")
    
    data_active = data[~bg_mask]
    if len(data_active) < 50:
        print("[WARN] Too few active points. Using all data.")
        data_active = data
        
    X_active = data_active[:, 0].reshape(-1, 1)
    Y_active = data_active[:, 1].reshape(-1, 1)

    # 1. Clustering (Identify Lithological Units)
    print("[INFO] Performing K-Means Clustering (k=3) on ACTIVE points...")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data_active)
    centers = kmeans.cluster_centers_

    # 2. Plotting
    plt.figure(figsize=(10, 8))
    colors = ['r', 'b', 'g', 'm']
    
    print("\n=== CARRILLO-GALLARDO ANALYSIS ===")
    print("Interpretation of Current Joint Inversion Result:\n")

    for i in range(3):
        mask = (labels == i)
        features_x = X_active[mask]
        features_y = Y_active[mask]
        
        # Linear Regression per cluster
        if len(features_x) > 10:
            reg = LinearRegression().fit(features_x, features_y)
            slope = reg.coef_[0][0]
            intercept = reg.intercept_[0]
            r2 = reg.score(features_x, features_y)
            pearson_r, _ = pearsonr(features_x.ravel(), features_y.ravel())
            
            # Plot points
            plt.scatter(features_x, features_y, s=10, alpha=0.5, c=colors[i], label=f"Unit {i+1}")
            
            # Plot regression line
            x_line = np.linspace(features_x.min(), features_x.max(), 100).reshape(-1, 1)
            y_line = reg.predict(x_line)
            plt.plot(x_line, y_line, color=colors[i], linestyle='-', linewidth=2)
            
            print(f"LITHOLOGY UNIT {i+1}:")
            print(f"  - Points: {np.sum(mask)}")
            print(f"  - Relation: Density = {slope:.3f} * LogRes + {intercept:.3f}")
            print(f"  - Correlation (Pearson r): {pearson_r:.3f}")
            print(f"  - Linearity (R2): {r2:.3f}")
            
            # Interpretation
            if abs(pearson_r) > 0.7:
                 print("  => CONCLUSION: Strong structural correlation. Joint inversion successfully coupled these parameters.")
            elif abs(pearson_r) > 0.4:
                 print("  => CONCLUSION: Moderate correlation. Some structural similarity exists.")
            else:
                 print("  => CONCLUSION: Weak correlation. Parameters might be structurally decoupled in this unit.")
            print("")
            
    plt.xlabel("Log10 Resistivity (Ohm-m)")
    plt.ylabel("Density (g/cc)")
    plt.title("Correspondence Map Analysis (Carrillo-Gallardo Style)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    
    out_file = out_dir / "analysis_correspondence_map.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"[OUTPUT] Saved analysis plot to: {out_file}")

if __name__ == "__main__":
    analyze_correspondence()
