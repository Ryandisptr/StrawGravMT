from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import re

@dataclass
class GravObs:
    x_m: np.ndarray
    cba_mgal: np.ndarray
    x0_orig: float

@dataclass
class MtStation:
    station_id: str
    x_m: float

@dataclass
class MtObs:
    station_id: str
    freq_hz: np.ndarray
    rhoa_TE: np.ndarray
    ph_TE_deg: np.ndarray
    rhoa_TM: np.ndarray
    ph_TM_deg: np.ndarray

# EDI files are frequently written with Fortran-style exponents using 'D' (e.g. 1.23D+02).
# If we don't handle that, parsing silently breaks (values & lengths become wrong),
# which then ruins rhoa/phase curves and any inversion using them.
_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?")

def _read_numbers(block: str) -> np.ndarray:
    # Normalize Fortran exponents to Python-friendly form.
    # Example: "1.23D+02" -> "1.23E+02".
    nums = _FLOAT_RE.findall(block)
    nums = [s.replace('D', 'E').replace('d', 'E') for s in nums]
    return np.array([float(x) for x in nums], dtype=float)

def load_gravity_csv(path: Path, smooth: bool = True) -> GravObs:
    # Try comma separated first
    df = pd.read_csv(path, sep=',', header=None)
    if df.shape[1] < 2:
        # Fallback to whitespace
        df = pd.read_csv(path, sep=r'\s+', header=None)
        
    # Drop header row if it contains strings
    try:
        df.iloc[0, 0] = float(df.iloc[0, 0])
    except ValueError:
        df = df.iloc[1:].reset_index(drop=True)
    num_cols = df.shape[1]
    
    if num_cols >= 4:
        # Column 3 is Profile Distance (distance), Column 2 is CBA (mGal)
        x = df.iloc[:, 3].to_numpy(dtype=float)
        g = df.iloc[:, 2].to_numpy(dtype=float)
    elif num_cols == 2:
        # Assume Distance, CBA
        x = df.iloc[:, 0].to_numpy(dtype=float)
        g = df.iloc[:, 1].to_numpy(dtype=float)
    elif num_cols == 3:
        # Assume X, Y, CBA -> compute distance
        x_coords = df.iloc[:, 0].to_numpy(dtype=float)
        y_coords = df.iloc[:, 1].to_numpy(dtype=float)
        g = df.iloc[:, 2].to_numpy(dtype=float)
        x = np.sqrt((x_coords - x_coords[0])**2 + (y_coords - y_coords[0])**2)
    else:
        # Fallback
        g = df.iloc[:, -1].to_numpy(dtype=float)
        x = np.arange(len(g)) * 1000.0 # 1km spacing fallback

    # Light smoothing (3-point moving average) to reduce noise
    if smooth and len(g) > 2:
        g_smooth = g.copy()
        for i in range(1, len(g) - 1):
            g_smooth[i] = (g[i-1] + g[i] + g[i+1]) / 3.0
        g = g_smooth

    x0 = float(np.min(x))
    x_shift = x - x0
    return GravObs(x_m=x_shift, cba_mgal=g.astype(float), x0_orig=x0)

def load_mt_station_csv(path: Path, cba_path: Path = None) -> List[MtStation]:
    # Try tab separated first
    df = pd.read_csv(path, sep=r'\t', header=None, engine='python')
    if df.shape[1] < 3:
        df = pd.read_csv(path, sep=',', header=None, engine='python')
    if df.shape[1] < 3:
        df = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
    
    # Read First Point of Gravity as Origin
    if cba_path is None:
        cba_path = path.parent / "CBA.dat"
        
    if cba_path and cba_path.exists():
        cba_df = pd.read_csv(cba_path, sep=',', header=None)
        if cba_df.shape[1] < 2:
            cba_df = pd.read_csv(cba_path, sep=r'\s+', header=None)
        try:
            float(cba_df.iloc[0, 0])
        except ValueError:
            cba_df = cba_df.iloc[1:].reset_index(drop=True)
            
        cba_cols = cba_df.shape[1]
        x0 = float(cba_df.iloc[0, 0]) if cba_cols >= 2 else 0.0
        y0 = float(cba_df.iloc[0, 1]) if cba_cols >= 2 else 0.0
    else:
        x0, y0 = 0.0, 0.0

    out: List[MtStation] = []
    num_cols = df.shape[1]
    for i in range(len(df)):
        sid = str(df.iloc[i, 0]).strip()
        
        try:
            if num_cols >= 5:
                x = float(df.iloc[i, 3])
                y = float(df.iloc[i, 4])
            elif num_cols >= 3:
                x = float(df.iloc[i, 1])
                y = float(df.iloc[i, 2])
            else:
                x, y = float(i*1000), 0.0
        except ValueError:
            continue # skip header row
            
        # Compute distance from Gravity Start Point perfectly matching the gravity profile X
        dist = np.sqrt((x - x0)**2 + (y - y0)**2)
        out.append(MtStation(station_id=sid, x_m=dist))
    return out

def _parse_edi_arrays(text: str) -> Dict[str, np.ndarray]:
    """
    Parse arrays in EDI file blocks like:
    >FREQ
    1 2 3 ...
    >RHOXY
    ...
    Returns dict with uppercase keys.
    """
    out: Dict[str, np.ndarray] = {}
    # Standard EDI uses ">" lines. We split by ">" and parse the header token.
    parts = text.split(">")
    for p in parts[1:]:
        header = p.strip().splitlines()[0].strip()
        key = header.split()[0].upper()
        body = "\n".join(p.splitlines()[1:])
        nums = _read_numbers(body)
        if nums.size > 0:
            out[key] = nums
    return out

def _edi_station_id(path: Path, text: str) -> str:
    # Prefer DATAID
    m = re.search(r"DATAID\s*=\s*([^\s]+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().strip('"').strip("'")
    return path.stem

def _freq_from_arrays(arr: Dict[str, np.ndarray]) -> np.ndarray:
    if "FREQ" in arr:
        f = arr["FREQ"].astype(float)
        return f
    if "PERIOD" in arr:
        p = arr["PERIOD"].astype(float)
        p = np.where(p == 0, np.nan, p)
        return 1.0 / p
    raise RuntimeError("EDI missing >FREQ or >PERIOD")

def _match_freq_indices(freq_src: np.ndarray, freq_target: np.ndarray, rtol: float = 1e-6, atol: float = 0.0) -> np.ndarray:
    """
    For each target frequency, find nearest index in source.
    """
    idx = np.empty(freq_target.size, dtype=int)
    for i, ft in enumerate(freq_target):
        j = int(np.argmin(np.abs(freq_src - ft)))
        if not np.isfinite(freq_src[j]) or (abs(freq_src[j] - ft) > (atol + rtol * abs(ft))):
            raise IndexError(f"Frequency mismatch: target={ft} not found within tol. nearest={freq_src[j]}")
        idx[i] = j
    return idx

def load_all_edi(edi_dir: Path) -> Dict[str, MtObs]:
    """
    Robust EDI loader for this project:
    - Prefer apparent resistivity & phase blocks if present:
        RHOXY, PHSXY, RHOYX, PHSYX
    - Otherwise compute from impedance Z (ZXYR/ZXYI etc) with best-effort scaling.
    """
    edi_dir = Path(edi_dir)
    files = sorted(list(edi_dir.glob("*.edi")) + list(edi_dir.glob("*.EDI")))
    if len(files) == 0:
        raise FileNotFoundError(f"No EDI files in {edi_dir}")

    out: Dict[str, MtObs] = {}
    for fp in files:
        text = fp.read_text(errors="ignore")
        sid = _edi_station_id(fp, text)
        arr = _parse_edi_arrays(text)
        freq = _freq_from_arrays(arr)

        # Prefer RHO/PHS blocks (avoid impedance unit ambiguity)
        have_rho = all(k in arr for k in ("RHOXY", "PHSXY", "RHOYX", "PHSYX"))
        if have_rho:
            rho_te = arr["RHOXY"].astype(float)
            ph_te = arr["PHSXY"].astype(float)
            rho_tm = arr["RHOYX"].astype(float)
            ph_tm = arr["PHSYX"].astype(float)
        else:
            # Impedance (real/imag) blocks
            need = ("ZXYR", "ZXYI", "ZYXR", "ZYXI")
            if not all(k in arr for k in need):
                raise RuntimeError(f"EDI {fp.name} missing RHO/PHS and missing {need}")
            zxy = arr["ZXYR"] + 1j * arr["ZXYI"]
            zyx = arr["ZYXR"] + 1j * arr["ZYXI"]

            # Heuristic scaling if Z stored in [mV/km]/[nT]
            z_scale = 1.0
            if re.search(r"MV/KM", text, flags=re.IGNORECASE) and re.search(r"NT", text, flags=re.IGNORECASE):
                z_scale = 1e6  # (mV/km)/(nT) -> ohm
            zxy = zxy * z_scale
            zyx = zyx * z_scale

            MU0 = 4e-7 * np.pi
            w = 2.0 * np.pi * freq
            rho_te = (np.abs(zxy) ** 2) / (MU0 * w)
            rho_tm = (np.abs(zyx) ** 2) / (MU0 * w)
            ph_te = np.degrees(np.arctan2(zxy.imag, zxy.real))
            ph_tm = np.degrees(np.arctan2(zyx.imag, zyx.real))

            # If absurd values, rescale (common if already in ohm but we scaled)
            med = np.nanmedian(np.r_[rho_te, rho_tm])
            if med > 1e6 and z_scale == 1e6:
                # likely already in ohm, undo scaling
                zxy = zxy / 1e6
                zyx = zyx / 1e6
                rho_te = (np.abs(zxy) ** 2) / (MU0 * w)
                rho_tm = (np.abs(zyx) ** 2) / (MU0 * w)
                ph_te = np.degrees(np.arctan2(zxy.imag, zxy.real))
                ph_tm = np.degrees(np.arctan2(zyx.imag, zyx.real))

        # sanitize
        def _fix(a, lo=1e-6, hi=1e9):
            a = np.asarray(a, float)
            a = np.nan_to_num(a, nan=np.nan, posinf=np.nan, neginf=np.nan)
            a = np.clip(a, lo, hi)
            return a

        rho_te = _fix(rho_te, 1e-3, 1e6)
        rho_tm = _fix(rho_tm, 1e-3, 1e6)
        ph_te = np.asarray(ph_te, float)
        ph_tm = np.asarray(ph_tm, float)

        out[sid] = MtObs(
            station_id=sid,
            freq_hz=np.asarray(freq, float),
            rhoa_TE=rho_te,
            ph_TE_deg=ph_te,
            rhoa_TM=rho_tm,
            ph_TM_deg=ph_tm,
        )
    return out

def align_and_select_freq(obs_map: Dict[str, MtObs], station_ids: List[str], max_freqs: int) -> Tuple[np.ndarray, Dict[str, MtObs]]:
    """
    Build a common frequency vector across selected stations with tolerance-based matching,
    then optionally downsample.
    """
    obs_list = [obs_map[sid] for sid in station_ids]
    # Use rounded freqs to build intersection robustly
    fr = np.round(obs_list[0].freq_hz.astype(float), 10)
    for o in obs_list[1:]:
        fr = np.intersect1d(fr, np.round(o.freq_hz.astype(float), 10))
    if fr.size == 0:
        raise RuntimeError("No common frequencies across EDI files (after rounding).")
    freq_common = np.sort(fr)[::-1]  # often provided high->low; keep consistent

    if freq_common.size > max_freqs:
        idx = np.linspace(0, freq_common.size - 1, max_freqs).astype(int)
        freq_use = freq_common[idx]
    else:
        freq_use = freq_common

    # Regrid each obs to freq_use
    out: Dict[str, MtObs] = {}
    for sid in station_ids:
        o = obs_map[sid]
        idx = _match_freq_indices(np.round(o.freq_hz, 10), freq_use, rtol=1e-8)
        out[sid] = MtObs(
            station_id=sid,
            freq_hz=freq_use.copy(),
            rhoa_TE=o.rhoa_TE[idx],
            ph_TE_deg=o.ph_TE_deg[idx],
            rhoa_TM=o.rhoa_TM[idx],
            ph_TM_deg=o.ph_TM_deg[idx],
        )
    return freq_use, out
