from pathlib import Path
import numpy as np
from config import Config
from inv_grav_linear import build_laplacian_matrix
from grid_builder import Grid2D
from forward_grav_qiang2023 import build_gravity_kernel
from inv_mt_nlcg import MtNLCG
from inv_joint_cg import derivative_check
from data_loader import load_gravity_csv, load_mt_station_csv, load_all_edi, align_and_select_freq
from config import Config

def main():
    cfg = Config()
    cfg.paths.root = "C:/Ryan/YUUAI/Tugas Akhir/TA_S1_Ryandi_Joint Inversion MT-Gravity/Backend"
    
    print("Loading data for derivative check...")
    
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
    
    # Gravity Setup
    g_obs_dt = g_obs.cba_mgal  # Simplify, no detrend for test
    # Load/Build Kz
    cache_dir = Path(cfg.paths.root) / cfg.paths.out_dir / "cache"
    cache_path = cache_dir / f"grav_kernel_nx{cfg.grid.nx}_nz{cfg.grid.nz}_W{int(cfg.grav.y_width_m)}.npz"
    
    Kz = build_gravity_kernel(g_obs.x_m, grid.x_edges(), grid.z_edges(), cfg.grav.y_width_m, cache_path=cache_path)
    G_mat = Kz
    L_mat = build_laplacian_matrix(cfg.grid.nx, cfg.grid.nz)
    
    # Depth weights implementation (Grav: boost deep structure)
    z_centers = grid.z_centers()
    depth_w_1d = (z_centers + cfg.grav.depth_weight_z0) ** (cfg.grav.depth_weight_beta / 2.0)
    depth_w_1d /= depth_w_1d[0]
    depth_weights = np.repeat(depth_w_1d, cfg.grid.nx)
    W_inv = depth_weights
    d_obs = g_obs_dt
    
    # MT Setup
    mt_solver = MtNLCG(cfg, edi_use)
    mt_solver.setup_station_indices(st_obs)
    
    # Dummy Models (Absolute)
    np.random.seed(42)
    m0_grav = np.random.uniform(2.2, 3.0, size=cfg.grid.nx * cfg.grid.nz)
    m0_mt = np.random.uniform(1.0, 3.0, size=cfg.grid.nx * cfg.grid.nz)
    
    print("Running check...")
    derivative_check(cfg, mt_solver, G_mat, L_mat, d_obs, W_inv, m0_grav, m0_mt)

if __name__ == "__main__":
    main()
