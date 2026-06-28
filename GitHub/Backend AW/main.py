from __future__ import annotations
from pathlib import Path
from config import make_config
from inversion_driver import run_all

def main():
    root = Path(__file__).resolve().parent
    cfg = make_config(str(root))

    print("=== JOINT MT + GRAVITY BACKEND (CLEAN V3) ===", flush=True)
    print(f"[PATH] root={cfg.paths.root}", flush=True)
    print(f"[PATH] out_dir={cfg.paths.out_dir}", flush=True)
    print(f"[GRID] nx={cfg.grid.nx}, nz={cfg.grid.nz}, dx={cfg.grid.dx}, dz={cfg.grid.dz}", flush=True)
    print(f"[GRAV] rho0={cfg.grav.rho0_gcc} g/cc | sigma={cfg.grav.sigma_mgal} mGal | y_width={cfg.grav.y_width_m} m", flush=True)
    print(f"[MT] rho_bg={cfg.mt.rho_bg_ohmm} ohm-m | Nf_max={cfg.mt.max_freqs}", flush=True)
    print(f"[STAGES] grav={cfg.joint.n_iter_grav_single} mt={cfg.joint.n_iter_mt_single} joint={cfg.joint.n_iter_joint}", flush=True)

    run_all(cfg)

if __name__ == "__main__":
    main()
