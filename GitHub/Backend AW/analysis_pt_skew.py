"""
Phase Tensor Skew Analysis
Computes and visualizes the Phase Tensor Skewness (beta) to assess 2D validity.

Phase Tensor: Phi = X^-1 * Y
Skew beta = 0.5 * atan[ (Phi12 - Phi21) / (Phi11 + Phi22) ]

For 2D structures, |beta| should be small (typically < 3-5 degrees).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_mt_station_csv, load_all_edi, align_and_select_freq
from config import make_config

def compute_phase_tensor_skew(Zxx, Zxy, Zyx, Zyy):
    """
    Compute phase tensor skew (beta) in degrees.
    
    Z = X + iY (impedance tensor components)
    Phi = X^-1 * Y
    beta = 0.5 * arctan[(Phi12 - Phi21) / (Phi11 + Phi22)]
    
    Args:
        Zxx, Zxy, Zyx, Zyy: Complex impedance components (can be arrays)
    
    Returns:
        beta_deg: Skew in degrees
    """
    # Extract real and imaginary parts
    X11 = np.real(Zxx); Y11 = np.imag(Zxx)
    X12 = np.real(Zxy); Y12 = np.imag(Zxy)
    X21 = np.real(Zyx); Y21 = np.imag(Zyx)
    X22 = np.real(Zyy); Y22 = np.imag(Zyy)
    
    # Compute determinant of X
    det_X = X11 * X22 - X12 * X21
    
    # Avoid division by zero
    det_X = np.where(np.abs(det_X) < 1e-12, 1e-12, det_X)
    
    # Compute X^-1
    Xinv11 = X22 / det_X
    Xinv12 = -X12 / det_X
    Xinv21 = -X21 / det_X
    Xinv22 = X11 / det_X
    
    # Compute Phi = X^-1 * Y
    Phi11 = Xinv11 * Y11 + Xinv12 * Y21
    Phi12 = Xinv11 * Y12 + Xinv12 * Y22
    Phi21 = Xinv21 * Y11 + Xinv22 * Y21
    Phi22 = Xinv21 * Y12 + Xinv22 * Y22
    
    # Compute skew
    numerator = Phi12 - Phi21
    denominator = Phi11 + Phi22
    
    # Avoid division by zero
    denominator = np.where(np.abs(denominator) < 1e-12, 1e-12, denominator)
    
    beta_rad = 0.5 * np.arctan(numerator / denominator)
    beta_deg = np.rad2deg(beta_rad)
    
    return beta_deg

def main():
    cfg = make_config()
    root = Path(cfg.paths.root)
    
    # Load data
    print("[PTSKEW] Loading MT data...")
    stations = load_mt_station_csv(root / cfg.paths.mt_station_csv)
    edi_map = load_all_edi(root / cfg.paths.edi_dir)
    
    st_obs = [s for s in stations if s.station_id in edi_map]
    if len(st_obs) == 0:
        raise RuntimeError("No stations matched EDI IDs.")
    
    st_ids = [s.station_id for s in st_obs]
    
    # Get frequency grid
    freq_hz, edi_use = align_and_select_freq(edi_map, st_ids, cfg.mt.max_freqs)
    
    Ns = len(st_obs)
    Nf = freq_hz.size
    
    # Extract station positions
    stx = np.array([s.x_m for s in st_obs])
    
    # Compute skew for each station and frequency
    skew = np.zeros((Ns, Nf))
    
    print(f"[PTSKEW] Computing phase tensor skew for {Ns} stations x {Nf} frequencies...")
    
    for i, sid in enumerate(st_ids):
        edi_path = None
        # Find EDI file
        for fp in (root / cfg.paths.edi_dir).glob("*.edi"):
            if fp.stem.upper() == sid.upper() or sid.upper() in fp.stem.upper():
                edi_path = fp
                break
        
        if edi_path is None:
            print(f"[WARNING] EDI file not found for {sid}, skipping...")
            continue
        
        # Read EDI and parse arrays
        text = edi_path.read_text(errors="ignore")
        from data_loader import _parse_edi_arrays, _freq_from_arrays
        arr = _parse_edi_arrays(text)
        
        # Get impedance components (real/imaginary)
        if not all(k in arr for k in ("ZXXR", "ZXXI", "ZXYR", "ZXYI", "ZYXR", "ZYXI", "ZYYR", "ZYYI")):
            print(f"[WARNING] Impedance tensor incomplete for {sid}, skipping...")
            continue
        
        # Build complex impedance for all frequencies
        freq_edi = _freq_from_arrays(arr)
        Zxx_full = arr["ZXXR"] + 1j * arr["ZXXI"]
        Zxy_full = arr["ZXYR"] + 1j * arr["ZXYI"]
        Zyx_full = arr["ZYXR"] + 1j * arr["ZYXI"]
        Zyy_full = arr["ZYYR"] + 1j * arr["ZYYI"]
        
        # Match frequencies to common grid
        from data_loader import _match_freq_indices
        try:
            idx = _match_freq_indices(np.round(freq_edi, 10), freq_hz, rtol=1e-8)
            Zxx = Zxx_full[idx]
            Zxy = Zxy_full[idx]
            Zyx = Zyx_full[idx]
            Zyy = Zyy_full[idx]
        except Exception as e:
            print(f"[WARNING] Frequency matching failed for {sid}: {e}, skipping...")
            continue
        
        skew[i, :] = compute_phase_tensor_skew(Zxx, Zxy, Zyx, Zyy)
    
    # Create output directory
    out_dir = root / cfg.paths.out_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot pseudosection
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create meshgrid
    X, Y = np.meshgrid(stx, np.log10(freq_hz))
    
    # Plot
    im = ax.pcolormesh(X, Y, skew.T, cmap='RdBu_r', vmin=-10, vmax=10, shading='auto')
    
    ax.set_xlabel('Distance (m)', fontsize=12)
    ax.set_ylabel('Log10 Frequency (Hz)', fontsize=12)
    ax.set_title('Phase Tensor Skew (β) - 2D Validity Check\n|β| < 3° suggests 2D structure', fontsize=14)
    ax.invert_yaxis()
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Skew β (degrees)', fontsize=12)
    
    # Add reference lines
    ax.axhline(y=np.log10(1.0), color='k', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.axhline(y=np.log10(0.1), color='k', linestyle='--', alpha=0.3, linewidth=0.5)
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle=':')
    
    plt.tight_layout()
    plt.savefig(out_dir / 'phase_tensor_skew.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Statistics
    mean_skew = np.abs(skew).mean()
    max_skew = np.abs(skew).max()
    pct_2d = 100.0 * np.sum(np.abs(skew) < 3.0) / skew.size
    
    print(f"[PTSKEW] Results:")
    print(f"  Mean |β|: {mean_skew:.2f}°")
    print(f"  Max |β|:  {max_skew:.2f}°")
    print(f"  % with |β| < 3°: {pct_2d:.1f}% (2D validity)")
    print(f"[PTSKEW] Plot saved to: {out_dir / 'phase_tensor_skew.png'}")
    
    # Save summary
    with open(out_dir / 'phase_tensor_skew_summary.txt', 'w', encoding='utf-8') as f:
        f.write("Phase Tensor Skew Analysis\n")
        f.write("="*50 + "\n\n")
        f.write(f"Number of stations: {Ns}\n")
        f.write(f"Number of frequencies: {Nf}\n\n")
        f.write(f"Mean |β|: {mean_skew:.2f}°\n")
        f.write(f"Max |β|:  {max_skew:.2f}°\n")
        f.write(f"Percentage with |β| < 3°: {pct_2d:.1f}%\n\n")
        f.write("Interpretation:\n")
        if mean_skew < 3.0:
            f.write("- GOOD: Mean skew < 3° suggests data is generally 2D.\n")
        elif mean_skew < 5.0:
            f.write("- ACCEPTABLE: Mean skew 3-5° suggests mostly 2D with some 3D effects.\n")
        else:
            f.write("- CAUTION: Mean skew > 5° suggests significant 3D effects.\n")
        f.write("\nNote: High skew values may indicate:\n")
        f.write("  1. 3D geological structures\n")
        f.write("  2. Distortion effects (galvanic/inductive)\n")
        f.write("  3. Data quality issues\n")

if __name__ == "__main__":
    main()
