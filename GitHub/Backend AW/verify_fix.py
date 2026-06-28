
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from config import make_config
from data_loader import load_gravity_csv
from forward_grav_qiang2023 import build_gravity_kernel

def verify():
    root = Path(".")
    csv_path = root / "CBA.csv"
    if not csv_path.exists():
        print(f"[ERROR] {csv_path} not found")
        return

    print("Loading Gravity Data...")
    gobs = load_gravity_csv(csv_path)
    
    print(f"Loaded {gobs.x_m.size} points.")
    print(f"X range (projected): {gobs.x_m.min():.2f} to {gobs.x_m.max():.2f}")
    
    # Monotonicity check
    diffs = np.diff(gobs.x_m)
    if np.all(diffs >= 0):
        print("[PASS] Distance is monotonically increasing.")
    else:
        print("[FAIL] Distance is NOT monotonically increasing.")
        print("Negative diff indices:", np.where(diffs < 0)[0])

    # Check direction (X original vs Projected)
    if gobs.x_raw_sorted is not None:
        # Correlation between projected s and original X
        corr = np.corrcoef(gobs.x_m, gobs.x_raw_sorted)[0, 1]
        print(f"Correlation (Projected Distance vs Original X): {corr:.4f}")
        if corr > 0.8:
             print("[INFO] Projected distance correlates well with X (West-East profile?)")
        elif corr < -0.8:
             print("[INFO] Projected distance anti-correlates with X (East-West profile?)")
        else:
             print("[WARN] Profile might be North-South or diagonal.")

    # Check kernel build (dummy)
    print("Building dummy kernel to check dimensions...")
    x_edges = np.linspace(gobs.x_m.min()-1000, gobs.x_m.max()+1000, 50)
    z_edges = np.linspace(0, 5000, 20)
    try:
        kernel = build_gravity_kernel(gobs.x_m, x_edges, z_edges, y_width_m=20000.0)
        print(f"[PASS] Kernel built. Kz shape: {kernel.Kz.shape}")
    except Exception as e:
        print(f"[FAIL] Kernel build failed: {e}")

if __name__ == "__main__":
    verify()
