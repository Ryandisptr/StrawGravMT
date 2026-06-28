
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import re
import pandas as pd
from pathlib import Path

# Reuse config style
import sys
sys.path.append(".")
from config import make_config

def parse_edi_file(filepath):
    """
    Parse EDI file for Z tensor components.
    Returns: freq, Z (shape Nf x 2 x 2)
    """
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Helper to read data blocks
    def read_block(key):
        # Find block >KEY ...
        # logic: look for "^>KEY" then read numbers until next ">" or end
        pattern = re.compile(rf"^{key}.*?$", re.MULTILINE)
        match = pattern.search(content)
        if not match:
            return None
        
        start_idx = match.end()
        # find next >
        next_gt = content.find(">", start_idx)
        if next_gt == -1:
            block_text = content[start_idx:]
        else:
            block_text = content[start_idx:next_gt]
            
        # Parse numbers (handle Fortran D)
        block_text = block_text.replace('D', 'E')
        # find all floats
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", block_text)
        return np.array([float(x) for x in nums])

    freq = read_block(">FREQ")
    if freq is None:
        raise ValueError(f"No FREQ in {filepath}")
        
    # Read Z components
    zxxr = read_block(">ZXXR")
    zxxi = read_block(">ZXXI")
    zxyr = read_block(">ZXYR")
    zxyi = read_block(">ZXYI")
    zyxr = read_block(">ZYXR")
    zyxi = read_block(">ZYXI")
    zyyr = read_block(">ZYYR")
    zyyi = read_block(">ZYYI")
    
    if any(x is None for x in [zxxr, zxxi, zxyr, zxyi, zyxr, zyxi, zyyr, zyyi]):
        # Try to find ROT=...
        # The key might be >ZXXR ROT=ZROT
        # My simple regex might fail if line has args.
        # Adjusted regex above `^{key}.*?$` handles args.
        # But maybe they are missing?
        print(f"Warning: Full tensor missing in {filepath}. Cannot compute Phase Tensor.")
        return None, None

    # Construct Z
    # Check lengths
    n = len(freq)
    Z = np.zeros((n, 2, 2), dtype=complex)
    
    # Heuristic scaling? User code had 1e6 check.
    # Usually Z is in mV/km/nT. 
    # Phase Tensor is ratio X^-1 Y. Scaling cancels out!
    # So we DO NOT need to worry about units for Skew calc!
    
    Z[:, 0, 0] = zxxr + 1j*zxxi
    Z[:, 0, 1] = zxyr + 1j*zxyi
    Z[:, 1, 0] = zyxr + 1j*zyxi
    Z[:, 1, 1] = zyyr + 1j*zyyi
    
    return freq, Z

def compute_phase_tensor_skew(Z):
    """
    Compute Coordinate Invariant Skew (Beta) in Degrees.
    Beta = 0.5 * arctan( (Phi_xy - Phi_yx) / (Phi_xx + Phi_yy) )
    Phi = X^-1 Y
    """
    n = Z.shape[0]
    skew = np.zeros(n)
    
    for i in range(n):
        z = Z[i]
        X = z.real
        Y = z.imag
        
        try:
            X_inv = np.linalg.inv(X)
            Phi = np.dot(X_inv, Y)
            
            trace_phi = Phi[0,0] + Phi[1,1]
            skew_term = Phi[0,1] - Phi[1,0]
            
            # Caldwell et al (2004)
            beta_rad = 0.5 * np.arctan2(skew_term, trace_phi)
            beta_deg = np.degrees(beta_rad)
            
            skew[i] = np.abs(beta_deg) # Absolute skew usually plotted
            
        except np.linalg.LinAlgError:
            skew[i] = np.nan
            
    return skew

def main():
    print("=== Phase Tensor Skew Analysis ===")
    
    cfg = make_config(root=".")
    edi_dir = cfg.paths.edi_dir
    print(f"EDI Dir: {edi_dir}")
    
    edi_files = glob.glob(os.path.join(edi_dir, "*.edi"))
    if not edi_files:
        edi_files = glob.glob(os.path.join(edi_dir, "*.EDI"))
        
    print(f"Found {len(edi_files)} EDI files.")
    
    # Load Station Coords
    st_csv = cfg.paths.mt_station_csv
    if os.path.exists(st_csv):
        df_st = pd.read_csv(st_csv)
        # map ID to X
        # assume columns: ID, X_m
        # check cols
        id_col = df_st.columns[0]
        x_col = df_st.columns[1]
        
        # Normalize keys: UPPER + remove non-alnum
        def normalize_id(s):
            return re.sub(r'[^A-Z0-9]', '', str(s).upper())
            
        st_map = dict(zip(df_st[id_col].apply(normalize_id), df_st[x_col]))
        print(f"Loaded {len(st_map)} stations from CSV.")
    else:
        print("Warning: Station CSV not found. Using Index as coordinate.")
        st_map = {}
        def normalize_id(s): return s

    results = []
    
    for fp in edi_files:
        fname = os.path.basename(fp)
        sid_raw = os.path.splitext(fname)[0]
        
        freq, Z = parse_edi_file(fp)
        if Z is None:
            continue
            
        beta = compute_phase_tensor_skew(Z)
        
        # Normalize lookup
        sid_norm = normalize_id(sid_raw)
        
        # Get X coordinate
        if sid_norm in st_map:
            x_coord = st_map[sid_norm]
        else:
            print(f"Warning: Station {sid_raw} (norm={sid_norm}) not found in CSV map. Skipping.")
            continue # Skip unmapped to avoid plotting at 0.0 pileup
            
        results.append({
            "sid": sid_raw,
            "x": x_coord,
            "freq": freq,
            "beta": beta
        })

    if not results:
        print("Error: No stations matched between EDI and CSV! Aborting plot.")
        return

    # SORT by X
    if st_map:
        results.sort(key=lambda r: r["x"])
    else:
        results.sort(key=lambda r: r["sid"]) # alphanumeric sort
        # Assign dummy X
        for i, r in enumerate(results):
            r["x"] = float(i)

    # Prepare Grid for Pseudosection
    # Collect all unique freqs
    all_freqs = set()
    for r in results:
        for f in r["freq"]:
            all_freqs.add(round(f, 6))
    
    sorted_freqs = sorted(list(all_freqs), reverse=True) # High freq (shallow) to Low (deep)
    n_freq = len(sorted_freqs)
    n_st = len(results)
    
    grid_beta = np.full((n_freq, n_st), np.nan)
    x_grid = np.zeros(n_st)
    
    print(f"Plotting grid: {n_freq} freqs x {n_st} stations")
    
    for i, r in enumerate(results):
        x_grid[i] = r["x"]
        freqs = r["freq"]
        betas = r["beta"]
        
        for f, b in zip(freqs, betas):
            # find closest freq in sorted_freqs
            idx = np.argmin(np.abs(np.array(sorted_freqs) - f))
            # check tol
            if abs(sorted_freqs[idx] - f) / f < 0.1: # 10% tolerance
                grid_beta[idx, i] = b
                
    # PLOT
    out_dir = os.path.join(cfg.paths.out_dir, "analysis_real")
    os.makedirs(out_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Meshgrid (Period vs Distance)
    # Using Period (1/f) for Y axis usually
    periods = 1.0 / np.array(sorted_freqs)
    
    # We use pcolormesh. 
    # X axis: Station Locations
    # Y axis: Periods
    
    # Create edges for pcolormesh
    # simple centers to edges
    if n_st > 1:
        dx = np.diff(x_grid)/2
        x_edges = np.concatenate([[x_grid[0]-dx[0]], x_grid[:-1]+dx, [x_grid[-1]+dx[-1]]])
    else:
        x_edges = np.array([x_grid[0]-0.5, x_grid[0]+0.5])
        
    # log spacing for Y
    y_edges = np.zeros(n_freq+1)
    # Just use midpoints in log space? 
    # simple approach:
    y_centers = np.log10(periods)
    if n_freq > 1:
        dy = np.diff(y_centers)/2
        y_edges_log = np.concatenate([[y_centers[0]-dy[0]], y_centers[:-1]+dy, [y_centers[-1]+dy[-1]]])
        y_edges = 10**y_edges_log
    else:
        y_edges = np.array([periods[0]*0.9, periods[0]*1.1])
    
    X, Y = np.meshgrid(x_edges, y_edges)
    
    # grid_beta is (n_freq, n_st). pcolormesh expects (ny-1, nx-1)
    # mask nan
    Zm = np.ma.masked_invalid(grid_beta)
    
    cmap = plt.cm.jet
    # Skew > 3 is critical.
    # range 0 to 10?
    
    pc = ax.pcolormesh(X, Y, Zm, cmap=cmap, vmin=0, vmax=10, shading='flat')
    ax.set_yscale('log')
    ax.set_ylim(min(y_edges), max(y_edges))
    
    # Force X Limit to match full profile if CSV exists
    if st_map:
        all_x = list(st_map.values())
        ax.set_xlim(min(all_x)-500, max(all_x)+500)
        
    ax.invert_yaxis() # Period: Short (top) to Long (bottom)? 
                      # Usually High Freq (Short Period) is Top (Shallow).
                      # So Small Period at Top.
                      # Check invert.
    # Current: min period (top?) -> max period (bottom?)
    # If Y is Period. 10^-3 to 10^3.
    # We want 10^-3 (Shallow) at Top.
    # standard matplotlib log axis: small numbers at bottom.
    # So we invert Y axis to have Small Period (Shallow) at Top.
    ax.invert_yaxis()
    
    cb = plt.colorbar(pc, ax=ax, label="Phase Tensor Skew (deg)")
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Period (s)")
    ax.set_title("Phase Tensor Skewness Pseudosection")
    
    ax.grid(True, which='both', alpha=0.3)
    
    # Plot Station points
    ax.scatter(x_grid, [y_edges[0]]*n_st, marker='v', color='k', label='Stations')
    
    out_path = os.path.join(out_dir, "phase_tensor_skew.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    
    # VALIDATION STATS
    # Count % of data with Skew < 3 deg
    if np.sum(~np.isnan(grid_beta)) > 0:
        valid_mask = grid_beta < 3.0
        n_total = np.sum(~np.isnan(grid_beta))
        n_valid = np.sum(valid_mask)
        ratio = n_valid / n_total * 100
        
        print("\n=== Validation Statistics ===")
        print(f"Total Data Points: {n_total}")
        print(f"Points with Skew < 3 deg: {n_valid} ({ratio:.1f}%)")
        print(f"Mean Skew: {np.nanmean(grid_beta):.2f} deg")
        print("Interpretation:")
        if ratio > 70:
            print(">> MAJORITY 1D/2D. Data is VALID for 2D Inversion.")
        elif ratio > 40:
            print(">> MIXED 2D/3D. Some 3D effects present. Caution advised.")
        else:
            print(">> DOMINANT 3D. 2D Inversion may be invalid.")
            
        # Write report
        report_path = os.path.join(out_dir, "dimensionality_report.txt")
        with open(report_path, "w") as f:
            f.write("Phase Tensor Skew Analysis\n")
            f.write("==========================\n")
            f.write(f"Points < 3 deg: {ratio:.1f}%\n")
            f.write(f"Mean Skew: {np.nanmean(grid_beta):.2f} deg\n")
            
    else:
        print("No valid skew data computed.")

if __name__ == "__main__":
    main()
