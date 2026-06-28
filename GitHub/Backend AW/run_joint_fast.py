from pathlib import Path
import numpy as np
from config import Config
from grid_builder import Grid2D, build_smoothness_first_order
from forward_grav_qiang2023 import build_gravity_kernel
from inv_mt_nlcg import MtNLCG
from inv_joint_cg import JointXGInverter
from data_loader import load_gravity_csv, load_mt_station_csv, load_all_edi, align_and_select_freq

def main():
    cfg = Config()
    cfg.paths.root = "C:/Ryan/YUUAI/Tugas Akhir/TA_S1_Ryandi_Joint Inversion MT-Gravity/Backend"
    
    # 1. Load basic required data
    p_grav = Path(cfg.paths.root) / cfg.paths.gravity_csv
    p_st = Path(cfg.paths.root) / cfg.paths.mt_station_csv
    p_edi = Path(cfg.paths.root) / cfg.paths.edi_dir
    
    g_obs = load_gravity_csv(p_grav)
    st_obs_raw = load_mt_station_csv(p_st)
    st_obs = []
    for s in st_obs_raw:
        s.x_m -= g_obs.x0_orig
        st_obs.append(s)
    st_ids = [s.station_id for s in st_obs]
    
    edi_map = load_all_edi(p_edi)
    freq_hz, edi_use = align_and_select_freq(edi_map, st_ids, cfg.mt.max_freqs)
    
    grid = Grid2D(nx=cfg.grid.nx, nz=cfg.grid.nz, dx=cfg.grid.dx, dz=cfg.grid.dz)
    
    # 2. Gravity Setup
    g_obs_dt = g_obs.cba_mgal
    cache_dir = Path(cfg.paths.root) / cfg.paths.out_dir / "cache"
    cache_path = cache_dir / f"grav_kernel_nx{cfg.grid.nx}_nz{cfg.grid.nz}_W{int(cfg.grav.y_width_m)}.npz"
    G_mat = build_gravity_kernel(g_obs.x_m, grid.x_edges(), grid.z_edges(), cfg.grav.y_width_m, cache_path=cache_path)
    L_mat_grav = build_smoothness_first_order(cfg.grid.nx, cfg.grid.nz, cfg.grid.dx, cfg.grid.dz)
    
    z_centers = grid.z_centers()
    depth_w_1d = (z_centers + cfg.grav.depth_weight_z0) ** (cfg.grav.depth_weight_beta / 2.0)
    depth_w_1d /= depth_w_1d[0]
    depth_weights = np.repeat(depth_w_1d, cfg.grid.nx)
    
    # 3. MT Setup
    mt_solver = MtNLCG(cfg, edi_use)
    mt_solver.setup_station_indices(st_obs)
    
    # 4. Initial Models
    # 4a. Use homogeneous start for MT
    m0_mt = np.full(cfg.grid.nx * cfg.grid.nz, np.log10(cfg.mt.rho_bg_ohmm)) # log10(100) = 2.0
    
    # 4b. For Gravity, load the 3D sliced model if available
    print("Loading Sliced 3D Gravity Model...")
    sliced_path = Path(cfg.paths.root) / cfg.paths.out_dir / "m_den_sliced_3d.npy"
    if sliced_path.exists():
        m_grav_sliced = np.load(sliced_path) # Shape: (nx, nz)
        m0_grav = m_grav_sliced.flatten()
        print(f"Loaded 3D Sliced Gravity Model. Min: {m_grav_sliced.min():.3f}, Max: {m_grav_sliced.max():.3f}")
    else:
        print("WARNING: m_den_sliced_3d.npy not found! Defaulting to homogeneous rho0")
        m0_grav = np.full(cfg.grid.nx * cfg.grid.nz, cfg.grav.rho0_gcc) # 2.67 g/cc
    
    print("Starting Joint Inversion Test Script (Fresh Model)...", flush=True)
    cfg.joint.n_iter_joint = 30  # Run 30 iters for a proper test
    inv = JointXGInverter(cfg, mt_solver, G_mat, L_mat_grav, g_obs_dt, depth_weights, m0_grav, m0_mt)
    inv.invert()

if __name__ == "__main__":
    main()
