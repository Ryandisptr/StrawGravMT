import numpy as np
from pathlib import Path

def check_stats():
    # Robust path check (Current or Backend)
    root = Path(".")
    out_dir = root / "output" / "04_joint_xg_from_scratch"
    if not out_dir.exists():
        out_dir = root / "Backend" / "output" / "04_joint_xg_from_scratch"
        
    den_path = out_dir / "final_m_den.npy"
    res_path = out_dir / "final_m_res.npy"
    
    if not den_path.exists():
        print("Model files not found.")
        return

    m_den = np.load(den_path)
    m_res = np.load(res_path)
    
    print("=== MODEL STATISTICS ===")
    print(f"Density g/cc : Min={m_den.min():.4f}, Max={m_den.max():.4f}, Std={m_den.std():.6f}")
    print(f"Log10 Res    : Min={m_res.min():.4f}, Max={m_res.max():.4f}, Std={m_res.std():.6f}")
    
    if m_res.std() < 1e-3:
        print("\n[DIAGNOSIS] MT Model is effectively FLAT (Did not evolve).")
        print("Reason: Alpha likely too small or Step too small. Inversion stuck.")
    else:
        print("\n[DIAGNOSIS] MT Model has structure.")

if __name__ == "__main__":
    check_stats()
