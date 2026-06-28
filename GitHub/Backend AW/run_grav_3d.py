import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from util_grd import read_surfer7
from inv_grav_3d import FastGrav3D, Grav3DInversion

def run_pipeline():
    print("=== 3D GRAVITY INVERSION PIPELINE ===")
    
    # 1. Load Data
    grd_path = r"C:\Ryan\YUUAI\Tugas Akhir\TA_S1_Ryandi_Joint Inversion MT-Gravity\02. Gravity\CBA.grd"
    csv_path = r"C:\Ryan\YUUAI\Tugas Akhir\TA_S1_Ryandi_Joint Inversion MT-Gravity\02. Gravity\CBA.csv"
    
    print("Loading 3D Anomaly Map...")
    nx, ny, x_min, x_max, y_min, y_max, dx, dy, cba_obs = read_surfer7(grd_path)
    
    # Fill any NaNs (Surfer blanking values) with mean or 0 to allow FFT to work
    cba_obs = np.where(np.isnan(cba_obs) | (cba_obs > 1e30), np.nanmean(cba_obs[cba_obs < 1e30]), cba_obs)
    # Transpose so it matches our engine shape of (nx, ny)
    cba_obs = cba_obs.T
    
    print(f"Data Grid: {nx}x{ny}. Map bounds: X({x_min:.1f} - {x_max:.1f}), Y({y_min:.1f} - {y_max:.1f})")
    
    # 2. Build 3D Mesh
    nz = 50
    z_max = 5000.0  # 5 km depth
    dz = z_max / nz
    dz_arr = np.full(nz, dz) 
    
    print(f"Depth Config: {nz} layers, max_z={z_max:.1f} (dz={dz:.1f}m)")
    
    x_nodes = np.linspace(x_min, x_max, nx)
    y_nodes = np.linspace(y_min, y_max, ny)
    z_nodes = np.cumsum(dz_arr) - (dz / 2.0) # node centers
    
    # 3. Initialize Forward Engine & Invert
    engine = FastGrav3D(nx, ny, nz, dx, dy, dz_arr)
    
    # Set up the inversion 
    rho0 = 2.67
    alpha_s = 0.5  # Smoothing param
    inv_solver = Grav3DInversion(engine, cba_obs, rho0=rho0, alpha_s=alpha_s)
    
    # Realistic density constraints for geothermal (granite/andesite base, sediment tops)
    m_inv_3d, res = inv_solver.run_inversion(max_iter=30, bounds=(2.0, 3.2))
    
    print(f"Final 3D Model created. Min: {m_inv_3d.min():.3f}, Max: {m_inv_3d.max():.3f} g/cc")
    
    # 4. Slicing Profile 2D
    print("Loading MT Profile coordinates for Slicing...")
    df_prof = pd.read_csv(csv_path)
    
    st_x = df_prof['X'].values
    st_y = df_prof['Y'].values
    
    print(f"Interpolating along {len(st_x)} MT stations...")
    # Fix axes mapping for interpolator
    # Note: numpy shape from grid might be (ny, nx) depending on surfer order?
    # Actually surfer usually is shape (ny, nx). Let's transpose to (nx, ny, nz) to match our meshgrid design.
    # In `util_grd`, data is (ny, nx). `FastGrav3D` expects (nx, ny). We need to transpose!
    m_3d_correct = m_inv_3d # Already natively built as (nx, ny, nz) because we passed nx, ny to minimize
    
    interp = RegularGridInterpolator((x_nodes, y_nodes, z_nodes), m_3d_correct, bounds_error=False, fill_value=rho0)
    
    n_mt = len(st_x)
    m_slice_2d = np.zeros((n_mt, nz))
    
    for i in range(n_mt):
        for j in range(nz):
            point = [st_x[i], st_y[i], z_nodes[j]]
            m_slice_2d[i, j] = interp(point)[0]
    
    out_file = r"C:\Ryan\YUUAI\Tugas Akhir\TA_S1_Ryandi_Joint Inversion MT-Gravity\Backend\output\m_den_sliced_3d.npy"
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    np.save(out_file, m_slice_2d.T) # Usually shape is (nz, nx) for JointInversion engine
    
    print(f"Successfully sliced 3D model! Saved to: {out_file}")

if __name__ == "__main__":
    run_pipeline()
