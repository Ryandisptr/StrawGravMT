from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class Paths:
    # Root folder of Backend (this script folder)
    root: str = "."
    out_dir: str = "output"
    gravity_csv: str = "CBA.dat"
    mt_station_csv: str = "Koordinat MT.txt"
    edi_dir: str = "."

@dataclass
class GridCfg:
    nx: int = 135
    nz: int = 50
    dx: float = 100.0
    dz: float = 100.0

@dataclass
class GravCfg:
    rho0_gcc: float = 2.67
    rho_min_gcc: float = 2.4
    rho_max_gcc: float = 2.9
    sigma_mgal: float = 0.2  # measurement noise (mGal)
    # Optional sigma floor used internally to prevent overfitting on underdetermined setups.
    # IMPORTANT: if this floor is set too large, the inversion can appear to "not move".
    # Set to 0 to disable and use sigma_mgal as-is.
    sigma_floor_mgal: float = 0.0
    y_width_m: float = 20000.0  # 2.5D out-of-plane width (m); tune 10–50 km if needed
    # NOTE: too-large smoothness can force the solution to behave like a regional trend
    # (nearly linear predicted curve) and suppress localized anomalies.
    # Regularization weights (Tikhonov):
    # - alpha_smooth controls lateral/vertical smoothness
    # - alpha_small damps density contrast towards 0 (i.e., rho -> rho0)
    # Start with moderate smoothness and small smallness, then tune.
    # Regularization weights (Tikhonov):
    # - alpha_smooth controls lateral/vertical smoothness
    # - alpha_small damps density contrast towards 0 (i.e., rho -> rho0)
    # Start with moderate smoothness and small smallness, then tune.
    alpha_smooth: float = 2.5
    alpha_small: float = 1e-2

    # Toggle to use raw CBA data (no detrending)
    gravity_use_detrend: bool = False

    # Optional robust (L1-like) data misfit via IRLS
    irls_n_iter: int = 0         # set >0 to enable IRLS
    irls_eps_mgal: float = 0.5   # Huber/IRLS epsilon (mGal)

    # Early-stop thresholds for the outer loop (since gravity is linear)
    stop_tol_phi_rel: float = 1e-4
    stop_tol_dm_rel: float = 1e-3
    # small damping helps stability without killing anomaly recovery
    lsqr_damp: float = 0.0
    # tighter LSQR tolerances (avoid premature "converged" with tiny iterations)
    lsqr_atol: float = 1e-12
    lsqr_btol: float = 1e-12
    lsqr_conlim: float = 1e12
    max_lsqr_iter: int = 30
    relax_eta: float = 0.1  # Balanced update
    # optional post-update smoothing (prefer 0; let regularization control smoothness)
    post_smooth_steps: int = 0
    post_smooth_strength: float = 0.2

    # Depth weighting exponent for gravity (usually 1.0 or 2.0)
    # Tuned to 3.0 to encourage verticality in Joint Inversion
    depth_weight_beta: float = 1.0
    depth_weight_z0: float = 200.0

@dataclass
class MtCfg:
    # model parameter is log10(rho ohm-m)
    rho_bg_ohmm: float = 100.0
    log10_rho_min: float = 0.0
    log10_rho_max: float = 3.5

    # data space
    sigma_log10_rhoa: float = 0.10
    sigma_phase_deg: float = 5.0
    
    # freq selection
    max_freqs: int = 40

    # effective-GN (fast) update
    n_iter: int = 30
    step: float = 0.15
    smooth_alpha_x: float = 15.0  # Strong horizontal smoothing to remove 1D station footprint
    smooth_alpha_z: float = 1.0   # Normal vertical smoothing

    # active update mask
    # - if active_all=True, allow updates everywhere so smoothness can interpolate between stations
    # - otherwise, only update in a window around station columns
    # Set to False to prevent artifacts at edges/corners where no stations exist
    active_all: bool = False
    active_x_window_m: float = 1500.0
    coarsen_z: int = 1

    # lateral "geometry spread" (m): spread 1D column sensitivities to neighbouring columns
    # to mimic 2D geometric influence along the profile.
    geom_spread_m: float = 800.0

    # optional diagnostic PDE forward (expensive)
    pde_do: bool = True
    pde_max_freqs: int = 40
    # run PDE forward every N iterations (1 = every iteration)
    pde_every: int = 1

@dataclass
class JointCfg:
    n_iter_grav_single: int = 30
    n_iter_mt_single: int = 30
    n_iter_joint: int = 30

    # correspondence map & cross-gradient
    beta_corr: float = 0.0  # pure cross-gradient (no correspondence constraint in the update)
    gamma_xg: float = 100.0   # 100.0 = EXTREME coupling to force linear correspondence
    corr_degree: int = 2
    corr_ridge: float = 1e-3

    # joint step sizes
    step_corr: float = 0.05
    step_xg: float = 0.05

    # run the "true" cross-gradient joint inversion from homogeneous models
    run_xg_from_scratch: bool = True

    # joint step sizes for simultaneous updates (tune if needed)
    step_den: float = 0.05
    step_res: float = 0.12
    
    # Density XG targeting
    den_xg_target_deltamax: float = 0.01
    step_den_xg_min: float = 1e-8
    step_den_xg_max: float = 1e6

@dataclass
class PlotCfg:
    save_every_iter: bool = True
    dpi: int = 140
    cmap_mt: str = "rainbow_r"  # MT colormap
    cmap_gravity: str = "jet"   # Gravity colormap (blue low, red high)
    # default section ranges
    den_vmin: float = 2.4
    den_vmax: float = 2.9
    logr_vmin: float = 1.0
    logr_vmax: float = 2.5

@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    grid: GridCfg = field(default_factory=GridCfg)
    grav: GravCfg = field(default_factory=GravCfg)
    mt: MtCfg = field(default_factory=MtCfg)
    joint: JointCfg = field(default_factory=JointCfg)
    plot: PlotCfg = field(default_factory=PlotCfg)

def make_config(root: str | None = None) -> Config:
    cfg = Config()
    if root is not None:
        cfg.paths.root = str(root)
        cfg.paths.edi_dir = str(root)
    return cfg
