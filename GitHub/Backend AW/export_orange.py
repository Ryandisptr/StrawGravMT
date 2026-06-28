
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add backend to path to load config
sys.path.append(".")
sys.path.append("Backend")
from config import make_config

def export_for_orange():
    print("=== Exporting Data for Orange Data Mining ===")
    
    # 1. Load Config for Grid Info
    try:
        cfg = make_config(root=".")
    except:
        # Fallback manual config if import fails
        print("Warning: Could not load config. Using default grid parameters.")
        class MockGrid:
            nx = 135
            nz = 50
            dx = 100.0
            dz = 100.0
        class MockCfg:
            grid = MockGrid()
        cfg = MockCfg()

    nx = cfg.grid.nx
    nz = cfg.grid.nz
    dx = cfg.grid.dx
    dz = cfg.grid.dz
    
    # 2. Path to Model
    # Try multiple paths
    root = Path(".")
    paths_to_check = [
        root / "output" / "04_joint_xg_from_scratch",
        root / "Backend" / "output" / "04_joint_xg_from_scratch"
    ]
    
    out_dir = None
    for p in paths_to_check:
        if p.exists():
            out_dir = p
            break
            
    if out_dir is None:
        print("Error: Could not find output directory '04_joint_xg_from_scratch'.")
        return

    print(f"Loading from: {out_dir}")
    
    try:
        m_den = np.load(out_dir / "final_m_den.npy")
        m_res = np.load(out_dir / "final_m_res.npy")
    except FileNotFoundError:
        print("Error: Model .npy files not found.")
        return

    # 3. Reconstruct Grid Coordinates
    # If model is flat, reshape
    if m_den.size == nx * nz:
        m_den = m_den.reshape(nz, nx)
        m_res = m_res.reshape(nz, nx)
    else:
        print(f"Warning: Model size {m_den.size} does not match grid {nx}x{nz}. Assuming flattened.")
        # Proceed with flat assumption if dimensions roughly match?
        # Or just export index.
        nx = m_den.size // nz # Try to guess nx? 
        # Safer: Export as list
        m_den = m_den.flatten()
        m_res = m_res.flatten()
        nx = 1; nz = m_den.size
    
    # Create coordinate arrays
    # X: 0 to L
    # Z: 0 to Depth (positive down?) Inversion usually Z+ down.
    x_coords = np.arange(nx) * dx
    z_coords = np.arange(nz) * dz + (dz/2) # Cell centers
    
    # Meshgrid
    X, Z = np.meshgrid(x_coords, z_coords) # result shape (nz, nx)
    
    # Flatten
    flat_X = X.flatten()
    flat_Z = Z.flatten()
    flat_Den = m_den.flatten()
    flat_Res = m_res.flatten()
    
    # 4. Create DataFrame
    df = pd.DataFrame({
        "X_m": flat_X,
        "Z_m": flat_Z,
        "Log10_Resistivity": flat_Res,
        "Density": flat_Den
    })
    
    # 5. Filter Background? 
    # User asked for "Full". So we keep everything.
    # Maybe add a "Region" label (Shallow/Deep)?
    df["Region"] = np.where(df["Z_m"] < 1500, "Shallow", "Deep")
    
    # 6. Save
    save_path = out_dir / "data_for_orange.csv"
    
    # Header format for Orange? 
    # Orange accepts standard CSV using first row as header.
    # Usually works fine.
    
    df.to_csv(save_path, index=False)
    print(f"Successfully exported {len(df)} rows.")
    print(f"File saved to: {save_path.resolve()}")

if __name__ == "__main__":
    export_for_orange()
