from __future__ import annotations

"""
IRBEM-driven radiation belt visualization with VERB-4D donut cloud
------------------------------------------------------------------
• Traces field lines using your working IRBEM call pattern (MagFields/Coords).
• Colors a semi-transparent 3D "donut" scatter by log10 J(L) from a VERB-4D
  forecast (.mat) or a synthetic curve if the .mat isn't found.
• Overlays Kp dashboard on the right and (optionally) ARASE orbit.

This file merges your working script with the donut integration discussed.
Edit the CONFIG section to suit your paths/models.
"""

import os
import sys
from glob import glob
from datetime import datetime, timezone
from typing import Optional
import urllib.request

from pathlib import Path
import json
import argparse

# Optional: silence legacy np.datetime64 timezone warnings
import warnings
warnings.filterwarnings("ignore", message="no explicit representation of timezones available for np.datetime64")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib import colors
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - activates 3D proj
from mpl_toolkits.mplot3d import proj3d

from IRBEM import MagFields, Coords

# --- Helper: always pass timezone-aware UTC datetimes to Coords/IRBEM ---
def _to_utc_py(ts):
    try:
        ts_pd = pd.Timestamp(ts)
        if ts_pd.tzinfo is None:
            ts_pd = ts_pd.tz_localize("UTC")
        else:
            ts_pd = ts_pd.tz_convert("UTC")
        return ts_pd.to_pydatetime()
    except Exception:
        # Fallback: assume naive means UTC
        if isinstance(ts, datetime):
            return ts.replace(tzinfo=timezone.utc)
        return pd.Timestamp(ts, tz="UTC").to_pydatetime()

# =============================================================================
# CONFIG
# =============================================================================
VERBOSE = False

# --- Fixed parameters (no env/diagnostic toggles) ---
DIAG = False           # diagnostics disabled
DIAG_DIR = "_diag"     # ignored while DIAG=False
SHOW_EARTH_ONLY = False
HIDE_DONUT = False
SHOW_EARTH = True
EARTH_OUTLINE_ON = True
MAX_POINTS = 0         # 0 = unlimited
DEBUG_SEEDS = False
SHOW_ARASE = False

#
# Volumetric cloud defaults
#
LOGJ_MIN_VISIBLE = -20.0   # with GFZ-style fixed [-20,0] color scale, keep almost all flux; fade handles dim parts
LOGJ_FADE        = 1.50    # dex over which alpha fades in

# Latitude attenuation (to avoid uniform-red strands and recover blue→cyan→green→yellow→red bands)
# We reduce flux away from the magnetic equator (dipole latitude λ), in log10 space.
# Physically this mimics smaller bounce-averaged phase space density at high |λ| for ~50° pitch angles.
LAT_ATTEN_ON = True
LAT_EQ_WIDTH_DEG = 32.0   # e-fold ~ width of bright band around equator (degrees)
LAT_POW = 2.0             # 2 = Gaussian-like; 1 = exponential-like
LAT_FLOOR = 1e-3          # min multiplicative factor to avoid -inf in log10

# L-shell taper (GFZ-like: de-emphasize far inside/outside of the peak belt)
L_TAPER_ON = True            # toggle
L_TAPER_IN_WIDTH  = 0.70     # dex width (in L) for inner side (L < L_peak)
L_TAPER_OUT_WIDTH = 1.60     # dex width (in L) for outer side (L > L_peak)
L_TAPER_POWER     = 1.6      # shape parameter; 1=exp, 2=gaussian-like
L_TAPER_FLOOR     = 1e-2     # minimum multiplicative factor to avoid -inf when log10

## DONUT_HOLLOW_RE  = 1.45    # inner cavity radius (Re) to keep Earth clearly visible (margin > 1 Re)
DONUT_REP        = 3       # clones per point before jitter
MIRROR_OCTANTS   = 4       # 1, 4, or 8; 8 = thickest cloud

# Flux-dependent replication (accentuates thickening during brightening)
REPL_BASE   = 1             # minimum copies per point
REPL_BOOST  = 3             # extra copies scaled by flux (0..REPL_BOOST)

# Nightside fade (soft looks best)
NIGHT_MASK       = True
NIGHT_MASK_MODE  = "soft"
NIGHT_SOFT_WIDTH = 10.0

# --- Radial swelling (belt inflation) controls ---
RADIAL_SWELL_ON = True          # toggle: show storm-time swelling as radial expansion, not just thickness
SWELL_BY_KP = 0.06              # multiplicative scale per Kp unit above ~3 (1.0 means +100% per Kp, so keep small)
SWELL_BY_FLUX = 0.10            # additional scale at a_base=1 (brightest flux) — up to +10% radius
SWELL_EXP = 0.8                 # nonlinearity of flux term (a_base**SWELL_EXP)
SWELL_NIGHTSIDE_ONLY = True    # if True, apply swelling only where GSM x<=0; otherwise apply globally

# Ghost faint sampling to stabilize low tail (blue/cyan) without visual weight
GHOST_POINTS_ON   = True
GHOST_N_BASE      = 20000      # number of ghost points to seed per frame
GHOST_R_RANGE     = (9.0, 11.0)  # Re, nightside shell where ghosts live
GHOST_LOGJ_VALUE  = -18.5      # very faint log10J so they map to blue/cyan

# Coordinate systems
input_system = "SM"   # model input coord for seed transforms into model
output_system = "GSM" # plotting coord
valid_coords = ["GEO", "GSE", "GSM", "SM", "MAG", "GEI"]


# Magnetic field model (as your working script)
selected_model = "T89"  # e.g., "T96", "T01", "None"

# --- Analytic dipole rendering toggle ---
# When True, the donut geometry is built from an ideal dipole in SM
# (Z aligned with dipole). We then transform SM→output_system for plotting.
USE_ANALYTIC_DIPOLE = False
DIPOLE_LAMBDA_MAX_DEG = 70.0   # stop before cusps to avoid unphysical spikes
DIPOLE_N_LAMBDA = 181          # number of latitude samples along a field line
# Equatorial half-span for field-line clipping (applied before jitter/replication)
EQ_HALFSPAN_DEG = 18.0   # keep only |lambda| <= EQ_HALFSPAN_DEG around magnetic equator

# Camera / view / limits
PLOT_XLIM = (-15.0, 15.0)
PLOT_YLIM = (-15.0, 15.0)
PLOT_ZLIM = (-10.0, 10.0)
CAMERA_ELEV = 15.0
CAMERA_AZIM = 20.0

CAM_ZOOM = 2.0
SUNLINE_MODE = "physical"  # or "static_ref"
SUNLINE_SPAN = 20.0
SUNLINE_SCREEN_TILT_DEG = +4

# Nightside masking (GSM/GSE +X is dayside). When enabled, we suppress points on the dayside
# to make the sunward hemisphere visually clear.
NIGHT_MASK = True                 # toggle on/off
NIGHT_MASK_MODE = "soft"          # "hard" (x<=0 only) or "soft" (fade across terminator)
NIGHT_SOFT_WIDTH = 10.0            # Re width of the fade from x=0 into nightside when soft

# Seeds (Sun-fixed rings in GSM)
L_shells = np.array([2.5, 2.7, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 8.5, 9.0, 10.0])
phis_deg = np.linspace(0.0, 360.0, 180, endpoint=False)

# Animation time window for Kp (will auto-align to VERB window if available)
from data_management.io.kp.read_kp_from_multiple_models import read_kp_from_multiple_models

start: Optional[datetime] = None   # auto from VERB times if None
end:   Optional[datetime] = None   # auto from VERB times if None

# --- Manual test window override (disabled by default) ---
# Enable by environment variable or by setting USE_TEST_WINDOW=True.
USE_TEST_WINDOW = bool(int(os.environ.get("TEST_WINDOW_ON", "0")))
# ISO-8601 strings (UTC). Examples: 2025-07-01T00:00Z
TEST_START_ISO = os.environ.get("TEST_START", "2025-07-01T00:00Z")
TEST_END_ISO   = os.environ.get("TEST_END",   "2025-07-03T00:00Z")

# Optional Kp override for testing
USE_FAKE_KP = bool(int(os.environ.get("KP_OVERRIDE_ON", "0")))      # toggle on/off

FAKE_KP_VALUE = float(os.environ.get("KP_OVERRIDE", "8.0"))     # Kp value to use when override is on

# Earth spin speed (visual)
EARTH_ROT_FRAMES = 24

# Earth size and donut hollow (so the cloud never occludes the planet)
EARTH_RADIUS_RE = 1.0
# Keep a fixed cavity slightly larger than Earth; no environment overrides
DONUT_HOLLOW_RE = 2.2

# --- Configurable paths (user-editable without touching code) ---
# You can provide a JSON config file with any of these keys. Default lookup order is:
# 1) Command-line --config path or IRBEM_CONFIG env var
# 2) Environment variables (e.g., export VERB4D_DIR=/path)
# 3) JSON file next to this script: Flu.config.json (if present)
# 4) Built-in safe defaults below
#
# Example Flu.config.json:
# {
#   "VERB4D_DIR": "/data/verb",
#   "VERB4D_DATE": "20250809,20250810",
#   "RT_KP_NIEMEGK_STREAM_DIR": "/data/niemegk_kp",
#   "OMNI_LOW_RES_STREAM_DIR": "/data/omni_low_res",
#   "RT_KP_ENSEMBLE_STREAM_DIR": "/data/ensemble_kp",
#   "RT_KP_SWPC_STREAM_DIR": "/data/swpc_kp",
#   "KP_ENSEMBLE_OUTPUT_DIR": "/data/ensemble_kp",
#   "ARASE_PICKLE": "/data/arase/arase_XEP_20250701to20250731_xGEO_ver4.pickle"
# }

# Built-in defaults are intentionally generic and cross-platform friendly (no usernames)
_DEFAULTS = {
    "VERB4D_DIR": "",
    "VERB4D_DATE": "",
    "RT_KP_NIEMEGK_STREAM_DIR": "",
    "OMNI_LOW_RES_STREAM_DIR": "",
    "RT_KP_ENSEMBLE_STREAM_DIR": "",
    "RT_KP_SWPC_STREAM_DIR": "",
    "KP_ENSEMBLE_OUTPUT_DIR": "",
    "ARASE_PICKLE": "",
}

# Allow a --config flag when running this script directly (optional)
# If not provided, we fall back to IRBEM_CONFIG env var or Flu.config.json in this folder.
_CONFIG_FILE_CLI = None
if __name__ == "__main__":
    try:
        _ap = argparse.ArgumentParser(add_help=False)
        _ap.add_argument("--config", type=str, default=None)
        _args, _ = _ap.parse_known_args()
        _CONFIG_FILE_CLI = _args.config
    except Exception:
        _CONFIG_FILE_CLI = None

# Resolve a config path
_SCRIPT_DIR = os.path.dirname(__file__)
_CONFIG_PATH = (
    _CONFIG_FILE_CLI
    or os.environ.get("IRBEM_CONFIG")
    or os.path.join(_SCRIPT_DIR, "Flu.config.json")
)

# Load JSON if available
_CONFIG_JSON = {}
try:
    if _CONFIG_PATH and os.path.isfile(_CONFIG_PATH):
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            _CONFIG_JSON = json.load(f) or {}
except Exception as _e_cfg:
    print(f"[config] Warning: failed to read {_CONFIG_PATH}: {_e_cfg}")
    _CONFIG_JSON = {}

# Helper: get a setting with priority ENV > JSON > DEFAULTS
_def_get = _DEFAULTS.get
_cfg_get = _CONFIG_JSON.get

def _get_setting(key: str) -> str:
    v = os.environ.get(key)
    if v is not None and str(v).strip() != "":
        return v
    v = _cfg_get(key)
    if v is not None and str(v).strip() != "":
        return str(v)
    return str(_def_get(key, ""))

# Optionally project JSON settings into environment *only if* not already set,
# so downstream code that uses os.environ.get(...) continues to work
for _k in _DEFAULTS.keys():
    if not os.environ.get(_k):
        _val = _get_setting(_k)
        if _val:
            os.environ[_k] = _val

# Friendly log (first run) to show where settings came from
try:
    if VERBOSE:
        print("[config] using:")
        for _k in sorted(_DEFAULTS.keys()):
            _src = (
                "ENV" if os.environ.get(_k) else
                "JSON" if _CONFIG_JSON.get(_k) else
                "DEFAULT"
            )
            print(f"  - {_k}: '{_get_setting(_k)}'  ({_src})")
        if _CONFIG_PATH and os.path.isfile(_CONFIG_PATH):
            print(f"[config] file: {_CONFIG_PATH}")
except Exception:
    pass

# =============================================================================
# Utilities
# =============================================================================

def dbg(msg: str):
    if VERBOSE:
        try:
            print(msg)
        except Exception:
            pass

def progress_bar(i, n, prefix="Rendering"):
    pct = int((i * 100) / max(n, 1))
    bar = f"\r{prefix}: {pct:3d}%"
    sys.stdout.write(bar)
    sys.stdout.flush()
    if i == n:
        sys.stdout.write("\n")


# --- Diagnostics helpers ---
def _ensure_dir(p):
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass

def _arr_info(name, arr):
    try:
        a = np.asarray(arr)
        return f"{name}: shape={a.shape} finite={np.isfinite(a).all()} min={np.nanmin(a):.3g} max={np.nanmax(a):.3g}"
    except Exception as e:
        return f"{name}: (unavailable: {e})"

def diag_save(fig, tag, frame=None):
    if not DIAG:
        return
    _ensure_dir(DIAG_DIR)
    suffix = f"_{frame:04d}" if frame is not None else ""
    out = os.path.join(DIAG_DIR, f"{tag}{suffix}.png")
    try:
        fig.savefig(out, dpi=120, facecolor=fig.get_facecolor())
        if VERBOSE:
            print(f"[DIAG] saved {out}")
    except Exception as e:
        if VERBOSE:
            print(f"[DIAG] save failed: {e}")


# =============================================================================
# IRBEM model + coords
# =============================================================================
# sysaxes mapping (your working mapping)
sysaxes_dict = {"GEO":1, "GSE":2, "GSM":3, "SM":4, "MAG":5, "GEI":6}
if input_system not in valid_coords or output_system not in valid_coords:
    raise ValueError(f"Invalid coordinate system: {input_system} or {output_system}")
sysaxes_index = sysaxes_dict.get(input_system, 4)
model = MagFields(kext=selected_model, options=[1,0,0,0,0], sysaxes=sysaxes_index, verbose=False)
coord = Coords(verbose=True)
print(f"Using model: {selected_model}")
print(model.sysaxes)
print(f"Analytic dipole {'ON' if USE_ANALYTIC_DIPOLE else 'OFF'} → {'analytic dipole rendering' if USE_ANALYTIC_DIPOLE else f'tracing with IRBEM: {selected_model}'}")

# =============================================================================
# Seeds in GSM (Sun-fixed)
# =============================================================================
_n_L = len(L_shells)
_n_lon = len(phis_deg)
_cmap_L = cm.get_cmap('viridis', _n_L)
COLOR_BFIELD = _cmap_L(np.linspace(0, 1, _n_L))[:, :3]

L_grid, PHI_grid = np.meshgrid(L_shells, phis_deg, indexing="ij")
phi = np.deg2rad(PHI_grid)
X_gsm = L_grid * np.cos(phi)
Y_gsm = L_grid * np.sin(phi)
Z_gsm = np.zeros_like(X_gsm)

seeds_gsm_static = np.column_stack((X_gsm.ravel(), Y_gsm.ravel(), Z_gsm.ravel()))
seeds_array = seeds_gsm_static.copy()  # placeholder, consistent naming

# -----------------------------------------------------------------------------
# Analytic dipole helper (SM frame, dipole axis = +Z)
# r(λ) = L cos^2(λ) with λ = magnetic latitude
# We generate a meridional curve and sweep by a fixed azimuth φ.
# -----------------------------------------------------------------------------

def _dipole_line_points_sm(L: float,
                           n_lambda: int = 181,
                           phi_rad: float = 0.0,
                           lambda_max_deg: float = 70.0) -> np.ndarray:
    """Return an (n,3) array of SM points along a dipole field line.
    Parameters
    ----------
    L : float
        McIlwain L shell for the line (equatorial crossing in Re).
    n_lambda : int
        Number of latitude samples along the line (symmetric about equator).
    phi_rad : float
        Fixed azimuth (around dipole axis) at which the meridional curve is swept.
    lambda_max_deg : float
        Clip latitude to avoid cusp/near-pole singularities.
    """
    lam_max = np.radians(float(lambda_max_deg))
    # Sample from -λ_max .. +λ_max (include equator)
    lam = np.linspace(-lam_max, lam_max, int(max(3, n_lambda)))
    # Dipole relation: r = L cos^2(λ)
    r = float(L) * (np.cos(lam) ** 2)
    # Convert to spherical (θ = π/2 - λ) then to Cartesian with fixed φ
    theta = (np.pi / 2.0) - lam
    sin_th = np.sin(theta)
    cos_th = np.cos(theta)
    cos_ph = np.cos(phi_rad)
    sin_ph = np.sin(phi_rad)
    x = r * sin_th * cos_ph
    y = r * sin_th * sin_ph
    z = r * cos_th
    return np.column_stack((x, y, z))

# =============================================================================
# VERB-4D loader + helpers for donut coloring
# =============================================================================
try:
    from scipy.io import loadmat
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

def _load_forecast_timeseries():
    """
    Load VERB-4D forecast with time dependence.

    Modes
    -----
    1) Directory mode (preferred): set envs
         VERB4D_DIR  -> directory containing hourly files
         VERB4D_DATE -> optional yyyymmdd (or comma-separated list) to filter days
       Expects files named like:
         Forecast_E_1_MeV_PA_50_UTC_YYYYMMDDTHHMMSS.mat

    2) Single-file fallback: uses VERB4D_MAT or the hard-coded
       latest file path if directory mode isn't set.

    Returns
    -------
    L_grid : (nL,)
    utc_py : list[datetime] length nT
    log10J_tL : (nT, nL)
    (vmin, vmax)
    """
    if not _HAS_SCIPY:
        Lg = np.linspace(2.5, 8.5, 60)
        tlist = [pd.Timestamp('2025-07-14T00:00Z').to_pydatetime()]
        log10J = 3.0 - 0.5*(Lg - 5.5)**2
        return Lg, tlist, log10J[None, :], (-0.5, 3.5)

    import re

    base_dir = os.environ.get("VERB4D_DIR", "").strip()
    date_filter = os.environ.get("VERB4D_DATE", "").strip()  # e.g. "20250809" or "20250809,20250810"

    # -------------------------
    # Directory mode
    # -------------------------
    if base_dir and os.path.isdir(base_dir):
        # Collect files (recursive to allow nested day folders)
        pat = os.path.join(base_dir, "**", "Forecast_E_1_MeV_PA_50_UTC_*.mat")
        files = [p for p in glob(pat, recursive=True) if os.path.isfile(p)]

        # Optional filter by one or multiple days
        if date_filter:
            wanted = {d.strip() for d in date_filter.split(',') if d.strip()}
            files = [p for p in files if any(d in os.path.basename(p) for d in wanted)]

        if not files:
            raise FileNotFoundError(f"No VERB .mat files found under {base_dir} (VERB4D_DATE={date_filter or 'ANY'})")

        # Parse time from filename suffix
        rx = re.compile(r"UTC_(\d{8}T\d{6})\.mat$")
        timed = []
        for p in files:
            m = rx.search(os.path.basename(p))
            if m:
                try:
                    t = pd.Timestamp(m.group(1), tz="UTC")
                    timed.append((t, p))
                except Exception:
                    pass
        if not timed:
            raise RuntimeError("Could not parse times from filenames (expect ...UTC_YYYYMMDDTHHMMSS.mat)")

        # Sort by time, build list
        timed.sort(key=lambda x: x[0])
        times_utc = [t.to_pydatetime() for t, _ in timed]

        # Load first file to get L grid size/order
        from scipy.io import loadmat as _lm
        d0 = _lm(timed[0][1], squeeze_me=True, struct_as_record=False)
        Lg = None
        for k in ("L_T89", "L_T89d", "L", "L_grid", "Lgrid", "Lstar", "L_star"):
            if k in d0:
                Lg = np.ravel(np.array(d0[k], dtype=float))
                break
        if Lg is None or Lg.size == 0:
            raise KeyError("No L grid found in first file (expected L_T89/L_T89d/L*).")
        nL = int(Lg.size)

        # Stack flux across all times (assume scalar time per file)
        stacks = []
        bad = []
        for t, fpath in timed:
            try:
                dd = _lm(fpath, squeeze_me=True, struct_as_record=False)
                F = dd.get("flux", dd.get("fluxd"))
                if F is None:
                    raise KeyError("missing flux/fluxd")
                F = np.array(F, dtype=float)
                F = np.squeeze(F)
                if F.ndim == 1:
                    F = F[None, :]
                if F.shape[-1] != nL and F.shape[0] == nL:
                    F = F.T
                if F.shape[-1] != nL:
                    raise ValueError(f"flux shape {F.shape} incompatible with nL={nL}")
                stacks.append(F[0, :])  # take single time slice per file
            except Exception as e:
                bad.append((fpath, str(e)))
        if not stacks:
            raise RuntimeError("All files failed to load flux.")
        if bad and VERBOSE:
            print(f"[VERB] {len(bad)} files skipped due to errors (showing first 3):\n  - " + "\n  - ".join(f"{b}: {e}" for b,e in bad[:3]))

        F_tL = np.vstack(stacks)  # (nT, nL)
        log10J_tL = np.log10(np.clip(F_tL, 1e-30, None)) if np.nanmax(F_tL) > 50 else F_tL

        # Robust global color limits
        try:
            lo = float(np.nanpercentile(log10J_tL, 3.0))
            hi = float(np.nanpercentile(log10J_tL, 97.0))
            if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
                lo, hi = -0.5, 3.5
        except Exception:
            lo, hi = -0.5, 3.5

        print(f"[VERB] directory: {base_dir}  files={len(timed)}  window: {times_utc[0]} → {times_utc[-1]}")
        return Lg, times_utc, log10J_tL, (lo, hi)

    # -------------------------
    # Single-file fallback
    # -------------------------
    candidates = [
        "/Users/ramsay/Downloads/Forecast_mean_ensemble_E_1_MeV_PA_50_UTC_latest.mat",
        os.environ.get("VERB4D_MAT", ""),
    ]
    mat_path = next((p for p in candidates if p and os.path.exists(p)), None)
    if not mat_path:
        Lg = np.linspace(2.5, 8.5, 60)
        tlist = [pd.Timestamp('2025-07-14T00:00Z').to_pydatetime()]
        log10J = 3.0 - 0.5*(Lg - 5.5)**2
        return Lg, tlist, log10J[None, :], (-0.5, 3.5)

    from scipy.io import loadmat
    d = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    print(f"[VERB] loaded {mat_path}")

    Lg = None
    for k in ("L_T89", "L_T89d", "L", "L_grid", "Lgrid", "Lstar", "L_star"):
        if k in d:
            Lg = np.ravel(np.array(d[k], dtype=float))
            break
    if Lg is None or Lg.size == 0:
        raise KeyError("No L grid found (expected L_T89/L_T89d/L*).")

    F = d.get("flux", d.get("fluxd"))
    if F is None:
        raise KeyError("No flux array found (expected flux/fluxd).")
    F = np.array(F, dtype=float)
    F = np.squeeze(F)
    if F.ndim == 1:
        F = F[None, :]
    if F.shape[-1] != Lg.size and F.shape[0] == Lg.size:
        F = F.T

    log10J_tL = np.log10(np.clip(F, 1e-30, None)) if np.nanmax(F) > 50 else F

    # Time axis: prefer 'times'/'timesd'; otherwise fall back to 'utc'
    def _decode_time_array(arr):
        arr = np.ravel(arr)
        if not np.issubdtype(arr.dtype, np.number):
            return pd.to_datetime(arr, utc=True).to_pydatetime().tolist()
        mx = float(np.nanmax(arr)) if arr.size else np.nan
        try:
            if mx > 1e12:      # UNIX ms
                return pd.to_datetime(arr, unit="ms", utc=True).to_pydatetime().tolist()
            elif mx > 1e9:     # UNIX s
                return pd.to_datetime(arr, unit="s", utc=True).to_pydatetime().tolist()
            elif mx > 1e5:     # MATLAB datenum
                return pd.to_datetime(arr - 719529, unit="D", utc=True).to_pydatetime().tolist()
            else:
                return pd.to_datetime(arr, utc=True).to_pydatetime().tolist()
        except Exception:
            return pd.to_datetime(arr - 719529, unit="D", utc=True).to_pydatetime().tolist()

    if "times" in d:
        utc_py = _decode_time_array(d["times"])
    elif "timesd" in d:
        utc_py = pd.to_datetime(np.ravel(d["timesd"]) - 719529, unit="D", utc=True).to_pydatetime().tolist()
    elif "utc" in d:
        utc_py = _decode_time_array(d["utc"]) 
    else:
        utc_py = [pd.Timestamp('2025-07-14T00:00Z').to_pydatetime()]

    nT = len(utc_py)
    if log10J_tL.shape[0] != nT:
        if log10J_tL.ndim >= 2 and log10J_tL.shape[1] == nT:
            log10J_tL = log10J_tL.T
        else:
            m = min(nT, log10J_tL.shape[0])
            utc_py = utc_py[:m]
            log10J_tL = log10J_tL[:m, ...]

    vmin = float(np.nanmin(log10J_tL)); vmax = float(np.nanmax(log10J_tL))
    vmin = min(vmin, -0.5); vmax = max(vmax, 3.5)

    if VERBOSE:
        print(f"[VERB] keys: L={Lg.size}, times={len(utc_py)}, flux shape={log10J_tL.shape}")
        print(f"[VERB] log10J range: [{vmin:.2f}, {vmax:.2f}]")

    return Lg, utc_py, log10J_tL, (vmin, vmax)

# Load VERB-4D forecast time series
VERB_L_GRID, VERB_UTC_LIST, VERB_LOG10J_TL, VERB_VMINMAX = _load_forecast_timeseries()
# Report VERB forecast window
if VERB_UTC_LIST:
    _verb_start = VERB_UTC_LIST[0]
    _verb_end = VERB_UTC_LIST[-1]
    print(f"[VERB] window: {_verb_start} → {_verb_end}  (nT={len(VERB_UTC_LIST)})")
else:
    print("[VERB] no time axis in .mat; using single static slice.")

# Optional clamp for quick tests: limit VERB time axis to first N hours (default 72 = 3 days)
try:
    _VERB_CLAMP_HOURS = int(os.environ.get("VERB_CLAMP_HOURS", "72"))
except Exception:
    _VERB_CLAMP_HOURS = 72
if VERB_UTC_LIST and _VERB_CLAMP_HOURS > 0 and len(VERB_UTC_LIST) > _VERB_CLAMP_HOURS:
    VERB_UTC_LIST = VERB_UTC_LIST[:_VERB_CLAMP_HOURS]
    VERB_LOG10J_TL = VERB_LOG10J_TL[:_VERB_CLAMP_HOURS, :]
    print(f"[VERB] clamped to first {_VERB_CLAMP_HOURS} hours: {VERB_UTC_LIST[0]} → {VERB_UTC_LIST[-1]} (nT={len(VERB_UTC_LIST)})")
# === Color scaling & colormap (GFZ-style fixed limits) ===
# Force a wide, stationary range so the full turbo spectrum is always visible,
# regardless of the instantaneous flux distribution.
VERB_CLIM = (-20.0, 0.0)          # log10 J
COLORMAP_NAME = "turbo"
GAMMA = 1.00                       # linear gamma for color scaling
VERB_CMAP = plt.colormaps.get(COLORMAP_NAME) 
VERB_NORM = colors.Normalize(vmin=VERB_CLIM[0], vmax=VERB_CLIM[1])

# --- GFZ-style percentile autoscale (per frame) ---
# The colorbar reflects the active frame’s range derived from data percentiles.
STRETCH_ON = True            # keep on for GFZ-like behavior
PCTL_LOW   = 2.0             # lower percentile for per-frame stretch (GFZ-like)
PCTL_HIGH  = 98.0            # upper percentile for per-frame stretch (GFZ-like)
MIN_SPAN   = 2.0             # ensure at least ~2.0 dex of hue even if data are flat
RUNNING_CLIP_TO_GLOBAL = False  # use *pure* per-frame scaling (not clamped to global [-20,0])

# Optional temporal smoothing of per-frame color limits (to reduce flicker)
SMOOTH_STRETCH = True      # enable running average of lo/hi
SMOOTH_ALPHA   = 0.30      # 0..1; higher = faster response, lower = smoother

# -----------------------------------------------------------------------------
# Color normalization helper: gently stretch by frame percentiles,
# while the colorbar stays fixed to VERB_CLIM for physical context.
# -----------------------------------------------------------------------------
_def_dummy_norm = colors.Normalize(vmin=VERB_CLIM[0], vmax=VERB_CLIM[1])


def _frame_color_norm(Jc: np.ndarray):
    """Return (norm, (lo, hi)) used to color this frame.
    GFZ-style: linear Normalize, lo/hi from percentiles, min span, no clamping to VERB_CLIM unless RUNNING_CLIP_TO_GLOBAL is True.
    """
    try:
        arr = np.asarray(Jc, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return colors.Normalize(vmin=VERB_CLIM[0], vmax=VERB_CLIM[1]), VERB_CLIM
        if not STRETCH_ON:
            return colors.Normalize(vmin=VERB_CLIM[0], vmax=VERB_CLIM[1]), VERB_CLIM
        lo = float(np.nanpercentile(arr, PCTL_LOW))
        hi = float(np.nanpercentile(arr, PCTL_HIGH))
        # enforce minimum span
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = VERB_CLIM
        else:
            if hi - lo < MIN_SPAN:
                mid = 0.5 * (hi + lo)
                lo = mid - 0.5 * MIN_SPAN
                hi = mid + 0.5 * MIN_SPAN
        if RUNNING_CLIP_TO_GLOBAL:
            lo = max(lo, VERB_CLIM[0])
            hi = min(hi, VERB_CLIM[1])
            if hi <= lo:
                lo, hi = VERB_CLIM
        # GFZ uses linear mapping per frame (MATLAB imagesc with caxis)
        return colors.Normalize(vmin=lo, vmax=hi), (lo, hi)
    except Exception:
        return colors.Normalize(vmin=VERB_CLIM[0], vmax=VERB_CLIM[1]), VERB_CLIM

# --- Running-average helper for lo/hi percentiles ---
_run_lo_hi = {"lo": None, "hi": None}

def _smooth_lo_hi(lo: float, hi: float):
    """Return smoothed (lo, hi) using an exponential moving average.
    Ensures a minimum span consistent with MIN_SPAN and preserves ordering.
    """
    try:
        if not SMOOTH_STRETCH:
            return float(lo), float(hi)
        a = float(SMOOTH_ALPHA)
        # initialize on first call
        if _run_lo_hi["lo"] is None or not np.isfinite(_run_lo_hi["lo"]):
            _run_lo_hi["lo"], _run_lo_hi["hi"] = float(lo), float(hi)
            return _run_lo_hi["lo"], _run_lo_hi["hi"]
        # EMA update
        _run_lo_hi["lo"] = (1.0 - a) * float(_run_lo_hi["lo"]) + a * float(lo)
        _run_lo_hi["hi"] = (1.0 - a) * float(_run_lo_hi["hi"]) + a * float(hi)
        # enforce minimum span and ordering
        if _run_lo_hi["hi"] - _run_lo_hi["lo"] < MIN_SPAN:
            mid = 0.5 * (_run_lo_hi["hi"] + _run_lo_hi["lo"])
            _run_lo_hi["lo"] = mid - 0.5 * MIN_SPAN
            _run_lo_hi["hi"] = mid + 0.5 * MIN_SPAN
        if _run_lo_hi["hi"] <= _run_lo_hi["lo"]:
            _run_lo_hi["lo"], _run_lo_hi["hi"] = float(lo), float(hi)
        return _run_lo_hi["lo"], _run_lo_hi["hi"]
    except Exception:
        return float(lo), float(hi)

# --- L-shell taper helper -----------------------------------------------------

def _l_shell_taper(L_local: np.ndarray, L_peak: float,
                   w_in: float, w_out: float, p: float, floor: float) -> np.ndarray:
    """Return multiplicative weights in [floor,1] that down-weight flux far from L_peak.
    Uses asymmetric generalized Gaussian distances inside/outside the peak.
    """
    L = np.asarray(L_local, dtype=float)
    L0 = float(L_peak)
    # normalized distance with asym width
    d = np.where(L < L0, (L0 - L) / max(w_in, 1e-6), (L - L0) / max(w_out, 1e-6))
    w = np.exp(- np.power(np.clip(d, 0.0, np.inf), max(p, 1e-6)))
    return np.clip(w, float(floor), 1.0)

# =============================================================================
# Kp series (auto-aligned to VERB time window) — moved after VERB so we can align/clamp

# =============================================================================
from data_management.io.kp.read_kp_from_multiple_models import read_kp_from_multiple_models

# If no explicit start/end provided, adopt the (possibly clamped) VERB window
if (start is None or end is None) and VERB_UTC_LIST:
    start = VERB_UTC_LIST[0]
    end   = VERB_UTC_LIST[-1]
# If still None (no VERB time axis), fall back to a small default window
if start is None or end is None:
    start = datetime(2025, 7, 14, tzinfo=timezone.utc)
    end   = datetime(2025, 7, 17, tzinfo=timezone.utc)

# Optional manual override for testing: let the user pick a short window
if USE_TEST_WINDOW:
    try:
        start = pd.Timestamp(TEST_START_ISO, tz="UTC").to_pydatetime()
        end   = pd.Timestamp(TEST_END_ISO,   tz="UTC").to_pydatetime()
        if VERB_UTC_LIST:
            # Clamp to what the VERB file actually contains
            v0, v1 = VERB_UTC_LIST[0], VERB_UTC_LIST[-1]
            if start < v0:
                start = v0
            if end > v1:
                end = v1
        if start >= end:
            # Ensure a non-empty window (extend by 1h)
            end = (pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=1)).to_pydatetime()
        print(f"[TEST WINDOW] Using manual override: {start} → {end}")
    except Exception as e:
        print(f"[TEST WINDOW] Failed to parse TEST_START/TEST_END: {e}. Ignoring override.")

 # Final guard: ensure start < end for Kp reader
try:
    if start >= end:
        # extend by 1 hour to satisfy downstream assertion
        end = (pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=1)).to_pydatetime()
except Exception:
    pass
print(f"[Kp] requested window: {start} → {end}")
# Read Kp for the requested window
kp_df = read_kp_from_multiple_models(start_time=start, end_time=end, download=True)
if not kp_df.empty:
    # Make dtypes numeric/time-friendly before resample
    kp_df = kp_df.infer_objects(copy=False)
    kp_df = kp_df.resample("1h").interpolate(method="time")
else:
    # Build a fallback hourly series over start..end with kp=0
    idx = pd.date_range(start, end, freq="1h", tz="UTC")
    kp_df = pd.DataFrame({"kp": np.zeros(len(idx), dtype=float)}, index=idx)

# Persist a copy next to the script for inspection
csv_path = os.path.join(os.path.dirname(__file__), "kp_data_reference.csv")
kp_df.to_csv(csv_path)
print(f"💾 Saved Kp data to {csv_path}")

# Build convenience arrays
kp_series = kp_df["kp"].astype(float).copy()
kp_times = pd.to_datetime(kp_df.index).to_pydatetime()
anim_start, anim_end = kp_times[0], kp_times[-1]
print(f"[Kp] window: {anim_start} → {anim_end}  (n={len(kp_times)} hours)")

# lightweight source tag used in output filename
kp_source_info = {"model": "default"}

def _interp_flux_L(L_grid, log10J_grid, Lq):
    Lg = np.asarray(L_grid); Jg = np.asarray(log10J_grid)
    order = np.argsort(Lg)
    return np.interp(np.asarray(Lq), Lg[order], Jg[order], left=np.nan, right=np.nan)

def _estimate_line_L_equator(pos_xyz, times_list, coord: Coords):
    """Estimate a single L for the full line via near-equatorial SM radius."""
    try:
        pos_sm = coord.transform(times_list, pos_xyz, "GEO", "SM")
    except Exception:
        try:
            pos_sm = coord.transform(times_list, pos_xyz, "GSM", "SM")
        except Exception:
            r = np.linalg.norm(pos_xyz, axis=1)
            return float(np.nanmedian(r))
    zabs = np.abs(pos_sm[:, 2])
    i0 = int(np.nanargmin(zabs))
    L_equat = float(np.hypot(pos_sm[i0,0], pos_sm[i0,1]))
    return L_equat


# =============================================================================
# Optional ARASE discovery (kept; gated by SHOW_ARASE)
# =============================================================================
try:
    from typing import TYPE_CHECKING  # noqa: F401
    from skyfield.api import load as _sf_load, EarthSatellite as _sf_EarthSatellite, wgs84 as _sf_wgs84  # noqa: F401
    HAS_SKYFIELD = True
except Exception:
    HAS_SKYFIELD = False


def _discover_arase_pickle():
    try:
        search_dirs = [
            os.path.dirname(__file__),
            os.path.expanduser("~/IRBEM/python/IRBEM"),
            os.path.expanduser("~/IRBEM/python"),
            os.path.expanduser("~/IRBEM/data/arase"),
            os.path.dirname(os.environ.get("ARASE_PICKLE", "")),
        ]
        candidates = []
        for d in search_dirs:
            if d and os.path.isdir(d):
                candidates += glob(os.path.join(d, "arase*.*pickle"))
                candidates += glob(os.path.join(d, "*arase*pickle"))
        prefer = [p for p in candidates if "xGEO" in os.path.basename(p)]
        picks = prefer or candidates
        if picks:
            picks.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return picks[0]
    except Exception:
        pass
    return None

_disc = os.environ.get("ARASE_PICKLE", "")
if (not _disc) or (not os.path.isfile(_disc)):
    _found = _discover_arase_pickle()
    if _found and VERBOSE:
        print(f"🔎 Found ARASE pickle candidate: {_found} (set ARASE_PICKLE to use)")

# =============================================================================
# Plot setup (hard-aligned layout)
# =============================================================================
import matplotlib.dates as mdates
from matplotlib.cm import ScalarMappable

# Turn off constrained_layout and drive all geometry explicitly
plt.rcParams['figure.constrained_layout.use'] = False

fig = plt.figure(figsize=(16, 9))  # wider canvas for clearer layout
fig.patch.set_facecolor('black')


# --- Dynamic yellow header (updates each frame to show the frame's UTC time) ---
def _format_header(ts):
    try:
        t = pd.Timestamp(ts).tz_convert("UTC")
    except Exception:
        t = pd.Timestamp(ts, tz="UTC")
    return f"Realtime Radiation Belt Forecast v2 — {t.strftime('%H:%M, %b %d, %Y UTC')}"

# Initialize header to the first frame time
header_artist = fig.suptitle(
    _format_header(kp_times[0] if 'kp_times' in globals() and len(kp_times) else datetime.utcnow()),
    color='yellow', fontsize=12, weight='bold'
)

# -------------------------
# OUTER GRID: 2 columns
# left  = donut + histogram + colorbar (stacked)
# right = Kp panel
# -------------------------
outer = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[3.15, 1.25])

 # Loosen margins and increase inter-panel spacing for readability
fig.subplots_adjust(left=0.055, right=0.99, top=0.965, bottom=0.12, wspace=0.08, hspace=0.0)

# -------------------------
# LEFT SUBGRID: donut (tall) + histogram (short)
# Colorbar will be an inset on the donut (vertical, left side)
# -------------------------
left = outer[0, 0].subgridspec(
    nrows=10, ncols=1,
    height_ratios=[1,1,1,1,1,1,1,1, 0.65, 0.35],  # give the histogram a little more room
    hspace=0.10
)

 # 3D donut
ax = fig.add_subplot(left[0:9, 0], projection='3d')
ax.set_facecolor('black')

# 2D overlay axes that sits exactly on top of the 3D donut axes.
# We draw Earth here so it is guaranteed to be visible above the cloud.
overlay_ax = fig.add_axes(ax.get_position(), frameon=False)
overlay_ax.set_zorder(1_000_000)  # ensure on top of the 3D artists
overlay_ax.set_axis_off()
overlay_ax.set_xlim(0, 1)
overlay_ax.set_ylim(0, 1)

#
# L-profile axis (bottom): shows VERB log10J vs L for the active frame
ax_prof = fig.add_subplot(left[9, 0])
ax_prof.set_facecolor('none')
for s in ax_prof.spines.values():
    s.set_visible(False)
ax_prof.tick_params(colors='white', labelsize=8)
ax_prof.grid(True, axis='both', linestyle=':', linewidth=0.5, alpha=0.25, color='white')
ax_prof.set_xlabel('McIlwain L', color='white', fontsize=8)
ax_prof.set_ylabel('log$_{10}$ J', color='white', fontsize=8)
# Limits will be set per frame once VERB_L_GRID is known
ax_prof.set_title('VERB profile (frame)', color='white', fontsize=8, pad=2)

# Placeholders updated per frame
_prof_line = None            # main L-profile line artist
_prof_peak_marker = None     # marker at L_peak
_prof_band = None            # shaded band for per-frame lo..hi

# Kp panel (right column)
ax_kp = fig.add_subplot(outer[0, 1])
ax_kp.set_facecolor('black')
for s in ax_kp.spines.values():
    s.set_color('white')
 # Readability: bump fonts
BASE_FS = 10
SMALL_FS = 8
ax_kp.tick_params(colors='white', labelsize=SMALL_FS)
ax_kp.set_title('Kp time series', color='white', fontsize=BASE_FS)
ax_kp.set_ylim(0, 9)
ax_kp.grid(True, axis='y', which='major', linewidth=0.5, alpha=0.25, color='white')
ax_kp.grid(False, axis='x')

# Background bands, ticks, labels (unchanged logic)
kp_numtimes = mdates.date2num(kp_times)
bands = [
    (0.0, 2.0, '#2e7d32', 'quiet'),
    (2.0, 4.0, '#558b2f', 'unsettled'),
    (4.0, 5.0, '#9e9d24', 'active'),
    (5.0, 7.0, '#f57f17', 'storm'),
    (7.0, 9.0, '#b71c1c', 'severe'),
]
for (y0, y1, col, label) in bands:
    ax_kp.axhspan(y0, y1, color=col, alpha=0.08, linewidth=0)
    ax_kp.text(kp_numtimes[-1], 0.5*(y0+y1), label, color='white', fontsize=7, ha='right', va='center', alpha=0.8)
ax_kp.fill_between(kp_numtimes, kp_series.values, 0.0, step='mid', color='#00c000', alpha=0.35)
kp_smooth = pd.Series(kp_series.values).rolling(window=3, center=True, min_periods=1).median().to_numpy()
ax_kp.plot(kp_numtimes, kp_smooth, color='#00ff66', linewidth=2.0, label='smoothed')
ax_kp.set_xlim(kp_numtimes[0], kp_numtimes[-1])
ax_kp.set_ylabel('Kp index', color='white', fontsize=BASE_FS)
ax_kp.xaxis.set_major_locator(mdates.HourLocator(interval=6))
ax_kp.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d\n%H:%M'))

vline_kp = ax_kp.axvline(kp_numtimes[0], color='yellow', linewidth=1.0, alpha=0.9)
try:
    utc_now_num = mdates.date2num(datetime.now(timezone.utc).replace(tzinfo=timezone.utc))
    if kp_numtimes[0] <= utc_now_num <= kp_numtimes[-1]:
        ax_kp.axvline(utc_now_num, color='red', linestyle='--', linewidth=1.0, alpha=0.9)
except Exception:
    pass
ax_kp.text(kp_numtimes[0], 8.6, 'GFZ nowcast', color='#00ff00', fontsize=SMALL_FS, ha='left', va='center')
ax_kp.text(kp_numtimes[-1], 8.6, 'Forecast', color='#00ff00', fontsize=SMALL_FS, ha='right', va='center')
ax_kp.set_yticks(np.arange(0, 10, 1))

# One-time colorbar: vertical, inset at the left edge of the donut panel
sm = ScalarMappable(norm=colors.Normalize(vmin=VERB_CLIM[0], vmax=VERB_CLIM[1]), cmap=VERB_CMAP)
cax = inset_axes(
    ax,
    width="2.8%", height="66%",
    loc='center left',
    bbox_to_anchor=(-0.12, 0.0, 1.0, 1.0),  # farther left for more gap to donut
    bbox_transform=ax.transAxes,
    borderpad=0.0,
)
cbar = fig.colorbar(sm, cax=cax, orientation='vertical')
cbar.ax.tick_params(colors='white', labelsize=8)
for spine in cbar.ax.spines.values():
    spine.set_color('white')
cbar.set_label('Flux  log$_{10}$ J', color='white', fontsize=9, rotation=90, labelpad=10)

# Small title over colorbar: will be updated per frame with active percentile range
stretch_text_artist = None
# =============================================================================
# Static elements (sunline, earth, axes)
# =============================================================================
import matplotlib.image as mpimg

# === Optional textured Earth (real globe) ===
EARTH_TEXTURE_ON = True
EARTH_TEXTURE_PATH = os.path.join(os.path.dirname(__file__), 'earth_texture.jpg')
EARTH_TEXTURE = None
try:
    if EARTH_TEXTURE_ON and os.path.isfile(EARTH_TEXTURE_PATH):
        EARTH_TEXTURE = mpimg.imread(EARTH_TEXTURE_PATH)
        if EARTH_TEXTURE.dtype == np.uint8:
            EARTH_TEXTURE = EARTH_TEXTURE.astype(np.float32) / 255.0
        # ensure RGB(A)
        if EARTH_TEXTURE.ndim == 2:
            EARTH_TEXTURE = np.stack([EARTH_TEXTURE]*3, axis=-1)
        if EARTH_TEXTURE.shape[-1] == 3:
            # add opaque alpha channel
            a = np.ones((*EARTH_TEXTURE.shape[:2], 1), dtype=EARTH_TEXTURE.dtype)
            EARTH_TEXTURE = np.concatenate([EARTH_TEXTURE, a], axis=-1)
except Exception as _e_tex:
    EARTH_TEXTURE = None

def _zoom_limits(lims, zoom):
    lo, hi = float(lims[0]), float(lims[1])
    c = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) / max(zoom, 1e-6)
    return (c - half, c + half)

DEBUG_ONCE = {"header": False, "frame0": False}

if not DEBUG_ONCE["header"]:
    dbg("=== IRBEM Visualization Config ===")
    dbg(f"Model: {selected_model} | sysaxes(input)={sysaxes_index} ({input_system}) → {output_system}")
    dbg(f"Camera elev={CAMERA_ELEV}°, azim={CAMERA_AZIM}°, zoom={CAM_ZOOM}")
    dbg(f"Sunline: mode={SUNLINE_MODE}, span={SUNLINE_SPAN} Re, tilt={SUNLINE_SCREEN_TILT_DEG}°")
    dbg(f"Seeds: L_shells={list(L_shells)}, longitudes={len(phis_deg)}")
    DEBUG_ONCE["header"] = True

# --- Earth textured sphere helper (single visible Earth) ---


def _draw_earth_textured(ax, rot_deg: float = 0.0):
    """Draw a single Earth sphere at 1 Re. If a texture is available, map it
    onto the sphere with an optional rotation; otherwise fall back to a dark
    solid sphere. Always render on top of the donut (high zorder, no depthshade).
    """
    r = float(EARTH_RADIUS_RE)
    # mesh in longitude (u) and colatitude (v)
    u = np.linspace(-np.pi, np.pi, 240)
    v = np.linspace(0.0, np.pi, 120)
    uu, vv = np.meshgrid(u, v, indexing='xy')
    x = r * np.cos(uu) * np.sin(vv)
    y = r * np.sin(uu) * np.sin(vv)
    z = r * np.cos(vv)

    facecolors = None
    if EARTH_TEXTURE is not None:
        # longitude rotation (eastward) in radians
        rot = np.radians(float(rot_deg))
        lon = (uu + rot)  # wrap handled below
        lat = np.pi/2 - vv  # latitude (not used explicitly)
        # map lon [-pi,pi] -> [0,W-1], v [0,pi] -> [0,H-1]
        H, W = EARTH_TEXTURE.shape[:2]
        ii = ((lon + np.pi) * (W-1) / (2*np.pi)).astype(int)
        jj = (vv * (H-1) / np.pi).astype(int)
        ii = np.clip(ii, 0, W-1)
        jj = np.clip(jj, 0, H-1)
        facecolors = EARTH_TEXTURE[jj, ii]

    if facecolors is not None:
        surf = ax.plot_surface(
            x, y, z,
            rstride=1, cstride=1,
            facecolors=facecolors,
            linewidth=0.0, antialiased=False,
            zorder=500, shade=False)
    else:
        # fallback dark globe
        surf = ax.plot_surface(
            x, y, z,
            rstride=1, cstride=1,
            color="#0a0f2d", alpha=1.0,
            edgecolor="none", linewidth=0.0,
            zorder=500, shade=False)
    return surf


# --- Earth outline helper (draw a white equatorial rim) ---
def _draw_earth_outline(ax):
    """Draw a thin white equatorial rim around the Earth so the planet
    remains visually distinct from the radiation-belt cloud.
    This draws a single, clean ring in the equatorial plane (z=0)
    with a very high zorder so it stays above the scatter.
    """
    try:
        r = float(EARTH_RADIUS_RE)
    except Exception:
        r = 1.0
    n = 256
    th = np.linspace(0.0, 2*np.pi, n, endpoint=True)
    x = r * np.cos(th)
    y = r * np.sin(th)
    z = np.zeros_like(th)
    # main rim
    ax.plot(x, y, z, color='white', linewidth=1.6, alpha=0.95, zorder=1000)
    # subtle soft halo just outside the rim (helps on bright backgrounds)
    ax.plot(1.02*x, 1.02*y, z*0.0, color='white', linewidth=0.8, alpha=0.35, zorder=999)


def draw_static_elements(ax, frame):
    ax.clear()
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')

    ax.set_title(f"{input_system} → {output_system}", color='white', fontsize=10)
    ax.view_init(elev=CAMERA_ELEV, azim=CAMERA_AZIM)
    try:
        ax.set_box_aspect((1.0, 0.85, 0.65))
    except Exception:
        pass
    _M = 1.0
    ax.set_xlim(_zoom_limits((PLOT_XLIM[0] - _M, PLOT_XLIM[1] + _M), CAM_ZOOM))
    ax.set_ylim(_zoom_limits((PLOT_YLIM[0] - _M, PLOT_YLIM[1] + _M), CAM_ZOOM))
    ax.set_zlim(_zoom_limits((PLOT_ZLIM[0] - _M, PLOT_ZLIM[1] + _M), CAM_ZOOM))

    # Earth–Sun line
    try:
        n_sl = 200
        x_sl = np.linspace(0.0, SUNLINE_SPAN, n_sl)
        sunline_gse = np.column_stack([x_sl, np.zeros(n_sl), np.zeros(n_sl)])
        if SUNLINE_MODE == "physical":
            t_list = [_to_utc_py(times[frame])] * n_sl
        else:
            t0 = times[0]
            t_list = [_to_utc_py(t0)] * n_sl
        sunline_out = coord.transform(t_list, sunline_gse, "GSE", output_system)
        if abs(SUNLINE_SCREEN_TILT_DEG) > 1e-6:
            th = np.radians(SUNLINE_SCREEN_TILT_DEG)
            Rz = np.array([[np.cos(th), -np.sin(th), 0.0],
                           [np.sin(th),  np.cos(th), 0.0],
                           [0.0,         0.0,        1.0]])
            sunline_out = (Rz @ sunline_out.T).T
        az = np.radians(CAMERA_AZIM); el = np.radians(CAMERA_ELEV)
        cam_pos = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        view_dir = -cam_pos / (np.linalg.norm(cam_pos) + 1e-12)
        sunline_out = sunline_out + 0.03 * view_dir
        ax.plot(sunline_out[:, 0], sunline_out[:, 1], sunline_out[:, 2],
                linestyle=":", linewidth=2.5, color="yellow", alpha=0.95, zorder=9)
        ax.scatter([0.0], [0.0], [0.0], s=40, c="yellow", edgecolors="black", linewidths=0.6, zorder=21)
        ip = int(0.35 * (len(sunline_out) - 1)) if len(sunline_out) > 1 else 0
        ax.text(sunline_out[ip, 0], sunline_out[ip, 1], sunline_out[ip, 2],
                'Earth–Sun line', fontsize=8, color='yellow', ha='left', va='bottom', zorder=10)
    except Exception:
        pass

    # --- Earth sphere at the origin ---
    # (removed: Earth is now drawn last in update() to always sit atop the donut)

    # Clean look
    ax.grid(False)
    for axinfo in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axinfo.pane.set_visible(False)
        except Exception:
            pass
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    if DIAG:
        diag_save(fig, "step1_static", frame)

# =============================================================================
# Robust field-line wrapper (your working pattern, generalized)
# =============================================================================

def trace_field_line_safe(model: MagFields, t_py, gsm_seed, kp_now: float, R0: float = 2.0):
    """Try several IRBEM signatures; return raw output (dict/list/ndarray)."""
    t0 = t_py
    times_list = [t0]
    seeds_list = [(float(gsm_seed[0]), float(gsm_seed[1]), float(gsm_seed[2]))]
    mag_list = [float(kp_now) * 10.0]
    # (1) dict,dict
    try:
        X = {"dateTime": t0, "x1": seeds_list[0][0], "x2": seeds_list[0][1], "x3": seeds_list[0][2]}
        mag_dict = {"Kp": float(kp_now) * 10.0}
        out = model.trace_field_line(X, mag_dict, float(R0))
        dbg("[trace] signature: dict X, dict maginput, R0")
        return out
    except Exception as e1:
        # (2) times, seeds, R0, mag_list
        try:
            out = model.trace_field_line(times_list, seeds_list, float(R0), mag_list)
            dbg("[trace] signature: times, seeds, R0, mag_list")
            return out
        except Exception as e2:
            # (3) times, seeds, sysaxes(=3 GSM), R0, mag_list
            try:
                out = model.trace_field_line(times_list, seeds_list, 3, float(R0), mag_list)
                dbg("[trace] signature: times, seeds, 3, R0, mag_list")
                return out
            except Exception as e3:
                raise RuntimeError(f"trace_field_line failed: {e1} | {e2} | {e3}")

# =============================================================================
# Animation update
# =============================================================================

times = list(pd.to_datetime(kp_df.index))

# Report the nearest VERB timestamps used for the first/last Kp frames
if VERB_UTC_LIST:
    def _nearest_verb_time(t, verb_list):
        idx = int(np.argmin([abs((t - v).total_seconds()) for v in verb_list]))
        return verb_list[idx]
    _first_map = _nearest_verb_time(pd.Timestamp(times[0]).to_pydatetime(), VERB_UTC_LIST)
    _last_map = _nearest_verb_time(pd.Timestamp(times[-1]).to_pydatetime(), VERB_UTC_LIST)
    print(f"[VERB↔Kp] first frame uses VERB ~ {_first_map}")
    print(f"[VERB↔Kp] last  frame uses VERB ~ {_last_map}")

def update(frame):
    # Progress bar for console feedback
    try:
        progress_bar(frame, len(kp_times) - 1)
    except Exception:
        pass
    # Kp
    kp_now = float(kp_df.iloc[frame]['kp'])
    if USE_FAKE_KP:
        kp_now = float(FAKE_KP_VALUE)
    # timeline cursor
    import matplotlib.dates as mdates
    curr_num = mdates.date2num(pd.Timestamp(times[frame]).to_pydatetime())
    vline_kp.set_xdata([curr_num, curr_num])

    if DIAG and frame == 0:
        print(f"[DIAG] frame0 kp={kp_now} DONUT_HOLLOW_RE={DONUT_HOLLOW_RE} limits X{PLOT_XLIM} Y{PLOT_YLIM} Z{PLOT_ZLIM}")

    draw_static_elements(ax, frame)
    if DIAG:
        diag_save(fig, "step2_after_static", frame)
    t_frame = pd.Timestamp(times[frame]).tz_convert("UTC").to_pydatetime()
    # Update dynamic header text to current frame time (UTC)
    try:
        header_artist.set_text(_format_header(t_frame))
    except Exception:
        pass
    if VERB_UTC_LIST:
        i_verb = int(np.argmin([abs((t - t_frame).total_seconds()) for t in VERB_UTC_LIST]))
    else:
        i_verb = 0
    verb_log10J_L = VERB_LOG10J_TL[i_verb, :]

    # Per-frame L_peak used by the L-shell taper (location of belt maximum)
    try:
        _imax = int(np.nanargmax(verb_log10J_L))
        L_peak = float(VERB_L_GRID[_imax])
    except Exception:
        L_peak = 5.0

    # Seeds (Sun-fixed GSM) – transform to output once for preview
    t0_utc = _to_utc_py(times[0])
    transformed_seeds = coord.transform([t0_utc]*seeds_gsm_static.shape[0],
                                        seeds_gsm_static, "GSM", output_system)
    if DEBUG_SEEDS:
        try:
            radii_dbg = np.linalg.norm(transformed_seeds, axis=1)
            norm_dbg = plt.Normalize(vmin=float(np.min(radii_dbg)), vmax=float(np.max(radii_dbg)))
            colors_dbg = cm.inferno(norm_dbg(radii_dbg))
            ax.scatter(transformed_seeds[:,0], transformed_seeds[:,1], transformed_seeds[:,2],
                       color=colors_dbg, s=6, alpha=0.7, depthshade=False, zorder=5)
        except Exception as e:
            dbg(f"[seed debug] failed: {e}")

    if not HIDE_DONUT and not SHOW_EARTH_ONLY:
        # Donut accumulators
        donut_points = []
        donut_colors = []

        # Render field lines and accumulate donut cloud
        used_seed_indices = range(0, seeds_gsm_static.shape[0], 1)
        for idx in used_seed_indices:
            gsm_seed = seeds_gsm_static[idx]
            try:
                t_py = pd.Timestamp(times[frame]).to_pydatetime()

                # Determine seed L and longitude from the GSM ring seed
                L_seed = float(np.hypot(gsm_seed[0], gsm_seed[1]))
                phi_seed = float(np.arctan2(gsm_seed[1], gsm_seed[0]))

                if USE_ANALYTIC_DIPOLE:
                    # 1) Ideal dipole line in SM (meridional arc swept by fixed azimuth)
                    pos_sm = _dipole_line_points_sm(
                        L_seed,
                        n_lambda=DIPOLE_N_LAMBDA,
                        phi_rad=phi_seed,
                        lambda_max_deg=DIPOLE_LAMBDA_MAX_DEG,
                    )

                    # --- NEW: restrict to a thin equatorial band before any replication/jitter ---
                    rho_line = np.hypot(pos_sm[:, 0], pos_sm[:, 1])
                    lam_rad  = np.arctan2(pos_sm[:, 2], rho_line)
                    keep_eq  = np.abs(np.degrees(lam_rad)) <= float(EQ_HALFSPAN_DEG)
                    if not np.any(keep_eq):
                        continue  # nothing usable for this seed
                    pos_sm = pos_sm[keep_eq]

                    # Tangent along the (now clipped) arc (SM basis) for anisotropic jitter
                    if pos_sm.shape[0] >= 3:
                        d = np.gradient(pos_sm, axis=0)
                        t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
                    else:
                        t = np.tile(np.array([[0.0, 0.0, 1.0]]), (pos_sm.shape[0], 1))

                    # Two perpendicular directions n1, n2 in the local plane
                    zhat = np.array([0.0, 0.0, 1.0])
                    n1 = np.cross(t, zhat)
                    n1 /= (np.linalg.norm(n1, axis=1, keepdims=True) + 1e-12)
                    bad = (np.linalg.norm(n1, axis=1) < 1e-6)
                    if np.any(bad):
                        n1[bad] = np.array([1.0, 0.0, 0.0])
                    n2 = np.cross(t, n1)
                    n2 /= (np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12)

                    # 2) Flux per point along the line (GFZ-like rainbow):
                    #    dipole L-shell at each point: L = r^3 / rho^2
                    rep = int(DONUT_REP)
                    base = pos_sm.repeat(rep, axis=0)
                    t_rep  = t.repeat(rep, axis=0)
                    n1_rep = n1.repeat(rep, axis=0)
                    n2_rep = n2.repeat(rep, axis=0)

                    # Perpendicular (sheet) > parallel (strand) jitter; scale with flux at seed L
                    vmin, vmax = VERB_CLIM
                    Jval = float(_interp_flux_L(VERB_L_GRID, verb_log10J_L, L_seed))
                    a_base = np.clip((Jval - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
                    sigma_par  = 0.02 + 0.05 * a_base   # along the field line
                    sigma_perp = 0.10 + 0.25 * a_base   # in the meridional sheet

                    # Random Gaussian coefficients
                    r_par  = np.random.normal(0.0, sigma_par,  size=(base.shape[0], 1))
                    r_n1   = np.random.normal(0.0, sigma_perp, size=(base.shape[0], 1))
                    r_n2   = np.random.normal(0.0, sigma_perp, size=(base.shape[0], 1))
                    jitter = r_par * t_rep + r_n1 * n1_rep + r_n2 * n2_rep
                    P_sm   = base + jitter

                    # 4) Small azimuthal smear around the dipole axis to avoid ring banding
                    #    (rotate each point by a tiny random dphi about the SM Z axis)
                    phi0 = np.arctan2(P_sm[:,1], P_sm[:,0])
                    rxy  = np.hypot(P_sm[:,0], P_sm[:,1])
                    dphi = np.random.normal(0.0, 0.035, size=P_sm.shape[0])
                    c, s = np.cos(dphi), np.sin(dphi)
                    x_rot = c * P_sm[:,0] - s * P_sm[:,1]
                    y_rot = s * P_sm[:,0] + c * P_sm[:,1]
                    P_sm[:,0] = x_rot
                    P_sm[:,1] = y_rot

                    # 6) Optional radial swelling before computing local L/flux
                    if RADIAL_SWELL_ON and P_sm.size:
                        # Use the visibility/brightness proxy a_base (0..1) and Kp to set a gentle scale
                        swell = 1.0 + SWELL_BY_FLUX * (a_base ** SWELL_EXP) + SWELL_BY_KP * max(kp_now - 3.0, 0.0)
                        # Optionally restrict to nightside using GSM x after transform later; here apply globally
                        P_sm[:, 0] *= swell
                        P_sm[:, 1] *= swell

                    # 7) Per-point log10 flux after swelling using local dipole L (L = r^3 / rho^2)
                    rho = np.hypot(P_sm[:, 0], P_sm[:, 1])
                    r   = np.sqrt(rho**2 + P_sm[:, 2]**2)
                    L_local = r**3 / (rho**2 + 1e-9)
                    J_local = _interp_flux_L(VERB_L_GRID, verb_log10J_L, L_local)

                    # Latitude attenuation (applied in log10 domain)
                    if LAT_ATTEN_ON:
                        lam_rad = np.arctan2(P_sm[:, 2], rho)
                        lam_deg = np.degrees(np.abs(lam_rad))
                        w = max(float(LAT_EQ_WIDTH_DEG), 1e-6)
                        p = max(float(LAT_POW), 1e-6)
                        f = np.exp(- (lam_deg / w) ** p)
                        f = np.clip(f, LAT_FLOOR, 1.0)
                        J_local = J_local + np.log10(f)

                    # L-shell taper to avoid the outer cloud saturating red
                    if L_TAPER_ON:
                        taper = _l_shell_taper(L_local, L_peak,
                                                L_TAPER_IN_WIDTH, L_TAPER_OUT_WIDTH,
                                                L_TAPER_POWER, L_TAPER_FLOOR)
                        J_local = J_local + np.log10(taper)

                    # 7) Transform the jittered cloud from SM → output frame
                    times_irbem = [t_py] * P_sm.shape[0]
                    pos_plot = coord.transform(times_irbem, P_sm, "SM", output_system)

                    # 8) Append positions and their per-point log10 J
                    donut_points.append(pos_plot)
                    donut_colors.append(J_local.astype(float))
                else:
                    # IRBEM tracing path with equatorial-band scatter only (GFZ-like)
                    # 1) Transform GSM seed into the model's input system at this frame
                    seed_model = coord.transform([_to_utc_py(times[frame])],
                                                 np.array([gsm_seed]), "GSM", input_system)[0]
                    # 2) Trace the field line with IRBEM
                    out = trace_field_line_safe(model, t_py, seed_model, kp_now, R0=2.0)
                    if out is None:
                        continue

                    # Normalize outputs: POSIT (positions) and, if available, lm (L along line)
                    if isinstance(out, dict) and 'POSIT' in out:
                        pos_gx = np.asarray(out['POSIT'], dtype=float)
                    elif isinstance(out, list) and len(out) > 0 and isinstance(out[0], (np.ndarray, list, tuple)):
                        pos_gx = np.asarray(out[0], dtype=float)
                    elif isinstance(out, np.ndarray):
                        pos_gx = np.asarray(out, dtype=float)
                    else:
                        continue
                    if pos_gx.shape[0] < 10:
                        continue

                    # 3) Bring the traced line to the plotting frame and to SM for latitude tests
                    times_irbem = [t_py] * pos_gx.shape[0]
                    try:
                        pos_plot_line = coord.transform(times_irbem, pos_gx, "GEO", output_system)
                    except Exception:
                        pos_plot_line = coord.transform(times_irbem, pos_gx, "GSM", output_system)
                    # For equatorial selection, work in SM where Z is dipole axis
                    try:
                        pos_sm_line = coord.transform(times_irbem, pos_plot_line, output_system, "SM")
                    except Exception:
                        pos_sm_line = pos_plot_line  # fallback if transform fails

                    # 4) Keep only a thin band around the magnetic equator: |lambda| <= EQ_HALFSPAN_DEG
                    rho_line = np.hypot(pos_sm_line[:, 0], pos_sm_line[:, 1])
                    lam_rad  = np.arctan2(pos_sm_line[:, 2], rho_line)
                    keep_eq  = np.abs(np.degrees(lam_rad)) <= float(EQ_HALFSPAN_DEG)
                    if not np.any(keep_eq):
                        # As a fallback, keep the single most-equatorial point
                        i0 = int(np.nanargmin(np.abs(lam_rad)))
                        keep_idx = np.array([i0])
                    else:
                        keep_idx = np.where(keep_eq)[0]

                    base_sm = pos_sm_line[keep_idx]
                    if base_sm.shape[0] == 0:
                        continue

                    # 5) Build local tangent and two perpendicular directions for anisotropic jitter
                    if base_sm.shape[0] >= 3:
                        d = np.gradient(base_sm, axis=0)
                        t_vec = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
                    else:
                        t_vec = np.tile(np.array([[0.0, 0.0, 1.0]]), (base_sm.shape[0], 1))
                    zhat = np.array([0.0, 0.0, 1.0])
                    n1 = np.cross(t_vec, zhat)
                    n1 /= (np.linalg.norm(n1, axis=1, keepdims=True) + 1e-12)
                    bad = (np.linalg.norm(n1, axis=1) < 1e-6)
                    if np.any(bad):
                        n1[bad] = np.array([1.0, 0.0, 0.0])
                    n2 = np.cross(t_vec, n1)
                    n2 /= (np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12)

                    # 6) Replicate and jitter into a sheet (perpendicular > parallel)
                    rep = int(DONUT_REP)
                    base = base_sm.repeat(rep, axis=0)
                    t_rep  = t_vec.repeat(rep, axis=0)
                    n1_rep = n1.repeat(rep, axis=0)
                    n2_rep = n2.repeat(rep, axis=0)

                    # Flux at the seed L to scale jitter visually
                    L_seed = float(np.hypot(gsm_seed[0], gsm_seed[1]))
                    vmin, vmax = VERB_CLIM
                    Jval = float(_interp_flux_L(VERB_L_GRID, verb_log10J_L, L_seed))
                    a_base = np.clip((Jval - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
                    sigma_par  = 0.02 + 0.05 * a_base
                    sigma_perp = 0.10 + 0.25 * a_base

                    r_par  = np.random.normal(0.0, sigma_par,  size=(base.shape[0], 1))
                    r_n1   = np.random.normal(0.0, sigma_perp, size=(base.shape[0], 1))
                    r_n2   = np.random.normal(0.0, sigma_perp, size=(base.shape[0], 1))
                    P_sm   = base + r_par * t_rep + r_n1 * n1_rep + r_n2 * n2_rep

                    # Small azimuthal smear around SM Z
                    dphi = np.random.normal(0.0, 0.035, size=P_sm.shape[0])
                    c, s = np.cos(dphi), np.sin(dphi)
                    x_rot = c * P_sm[:, 0] - s * P_sm[:, 1]
                    y_rot = s * P_sm[:, 0] + c * P_sm[:, 1]
                    P_sm[:, 0] = x_rot
                    P_sm[:, 1] = y_rot

                    # 7) Optional radial swelling before computing local L/flux
                    if RADIAL_SWELL_ON and P_sm.size:
                        swell = 1.0 + SWELL_BY_FLUX * (a_base ** SWELL_EXP) + SWELL_BY_KP * max(kp_now - 3.0, 0.0)
                        P_sm[:, 0] *= swell
                        P_sm[:, 1] *= swell

                    # Per-point log10 J using local dipole L (after swelling)
                    rho = np.hypot(P_sm[:, 0], P_sm[:, 1])
                    r   = np.sqrt(rho**2 + P_sm[:, 2]**2)
                    L_local = r**3 / (rho**2 + 1e-9)
                    J_local = _interp_flux_L(VERB_L_GRID, verb_log10J_L, L_local)

                    if LAT_ATTEN_ON:
                        lam_rad_loc = np.arctan2(P_sm[:, 2], rho)
                        lam_deg_loc = np.degrees(np.abs(lam_rad_loc))
                        w = max(float(LAT_EQ_WIDTH_DEG), 1e-6)
                        p = max(float(LAT_POW), 1e-6)
                        f = np.exp(- (lam_deg_loc / w) ** p)
                        f = np.clip(f, LAT_FLOOR, 1.0)
                        J_local = J_local + np.log10(f)

                    if L_TAPER_ON:
                        taper = _l_shell_taper(L_local, L_peak,
                                                L_TAPER_IN_WIDTH, L_TAPER_OUT_WIDTH,
                                                L_TAPER_POWER, L_TAPER_FLOOR)
                        J_local = J_local + np.log10(taper)

                    # 8) Transform jittered cloud to plotting frame and append
                    pos_plot = coord.transform([t_py] * P_sm.shape[0], P_sm, "SM", output_system)
                    donut_points.append(pos_plot)
                    donut_colors.append(J_local.astype(float))
            except Exception as e:
                if VERBOSE:
                    print(f"Failed field line: {e}")
                continue

        # === Scatter donut once per frame (volumetric cloud) ===
        if donut_points:
            P = np.vstack(donut_points)
            Jc = np.concatenate(donut_colors)
            # --- NEW: keep a pre-replication, pre-mirroring flux copy for color limits ---
            Jc_raw = np.asarray(Jc, dtype=float).copy()

            # --- Flux-dependent replication (visual thickening during brightening) ---
            # Ensure flux array is finite before computing multiplicities
            Jc = np.asarray(Jc, dtype=float)
            Jc = np.where(np.isfinite(Jc), Jc, VERB_CLIM[0])

            vmin, vmax = VERB_CLIM
            rng = max(vmax - vmin, 1e-6)
            a_base = np.clip((Jc - vmin) / rng, 0.0, 1.0)  # 0..1

            # multiplicity per point: 1 .. 1+REPL_BOOST, avoid NaNs in cast
            m = (REPL_BASE + np.floor(a_base * REPL_BOOST)).astype(int)
            m[m < 1] = 1

            if m.size and np.any(m > 1):
                P  = np.repeat(P,  m, axis=0)
                Jc = np.repeat(Jc, m, axis=0)
                # recompute a_base to match repeated arrays
                a_base = np.clip((Jc - vmin) / rng, 0.0, 1.0)

            # Keep dim flux so inner gradients exist; drop only the very faintest
            if P.size:
                keep_flux = np.isfinite(Jc) & (Jc >= LOGJ_MIN_VISIBLE)
                if np.any(keep_flux):
                    P      = P[keep_flux]
                    Jc     = Jc[keep_flux]
                    a_base = a_base[keep_flux]
                else:
                    P  = P[:0]
                    Jc = Jc[:0]
                    a_base = a_base[:0]

            # Add isotropic jitter scaled by flux
            if P.size:
                # defensive alignment of shapes
                nP = P.shape[0]
                if a_base.shape[0] != nP:
                    # resize (repeat/truncate) a_base to match points; avoids broadcast errors
                    a_base = np.resize(a_base, nP)
                sigma = (0.02 + 0.18 * a_base).astype(float)
                sigma = sigma[:nP]
                noise = np.random.normal(0.0, 1.0, size=P.shape)
                noise *= sigma[:, None]
                P += noise

            # Mirror into octants to thicken the cloud
            if P.size:
                if MIRROR_OCTANTS >= 8:
                    mirrors = [(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1),(-1,1,1),(-1,1,-1),(-1,-1,1),(-1,-1,-1)]
                elif MIRROR_OCTANTS >= 4:
                    mirrors = [(1,1,1),(1,-1,1),(-1,1,1),(-1,-1,1)]
                else:
                    mirrors = [(1,1,1)]
                parts = [P * np.array([sx, sy, sz], dtype=float) for (sx, sy, sz) in mirrors]
                P = np.vstack(parts)
                Jc = np.tile(Jc, len(mirrors))

            # Radial cavity with smooth fade (protect Earth, avoid a hard rim)
            if P.size:
                rmag = np.linalg.norm(P, axis=1)
                r0   = float(DONUT_HOLLOW_RE)
                w    = 0.35  # tighter fade so Earth isn’t visually buried
                keep = rmag >= r0
                if np.any(keep):
                    P, Jc, rmag = P[keep], Jc[keep], rmag[keep]
                    t = np.clip((rmag - r0) / max(w, 1e-6), 0.0, 1.0)
                    cavity_scale = t * t * (3 - 2*t)  # smoothstep
                else:
                    P, Jc = P[:0], Jc[:0]
                    cavity_scale = np.array([])

            # Nightside masking (soft fade by default)
            night_scale = None
            if NIGHT_MASK and P.size:
                x_out = P[:, 0]  # dayside ~ +X in GSM/GSE
                if NIGHT_MASK_MODE.lower() == "hard":
                    keep = x_out <= 0.0
                    if np.any(keep):
                        P = P[keep]
                        Jc = Jc[keep]
                        # ensure cavity scale stays aligned when hard-masking
                        if 'cavity_scale' in locals() and isinstance(cavity_scale, np.ndarray) and cavity_scale.size:
                            cavity_scale = cavity_scale[keep]
                    else:
                        P = P[:0]
                        Jc = Jc[:0]
                        if 'cavity_scale' in locals() and isinstance(cavity_scale, np.ndarray) and cavity_scale.size:
                            cavity_scale = cavity_scale[:0]
                else:
                    # Make dayside fade sharper when Kp is high (accentuates compression/erosion)
                    w_kp = NIGHT_SOFT_WIDTH * max(0.35, 1.20 - 0.08 * float(kp_now))
                    w = float(max(w_kp, 1e-6))
                    scale = np.clip((-x_out) / w, 0.0, 1.0)
                    keep = scale > 0.02  # drop near-zero contributions
                    if np.any(keep):
                        P = P[keep]
                        Jc = Jc[keep]
                        night_scale = scale[keep]
                        if 'cavity_scale' in locals() and isinstance(cavity_scale, np.ndarray) and cavity_scale.size:
                            cavity_scale = cavity_scale[keep]
                    else:
                        P = P[:0]
                        Jc = Jc[:0]
                        night_scale = None
                        if 'cavity_scale' in locals() and isinstance(cavity_scale, np.ndarray) and cavity_scale.size:
                            cavity_scale = cavity_scale[:0]

            # --- Ghost faint points (stabilize lower tail so outer region can be blue/green) ---
            ghost_mask = None
            if P.size and GHOST_POINTS_ON and GHOST_N_BASE > 0:
                # sample on nightside hemisphere with radii in GHOST_R_RANGE
                n_ghost = int(GHOST_N_BASE)
                # random directions
                u = np.random.uniform(-1.0, 1.0, n_ghost)
                theta = np.arccos(u)
                phi_r = np.random.uniform(0.0, 2*np.pi, n_ghost)
                r = np.random.uniform(float(GHOST_R_RANGE[0]), float(GHOST_R_RANGE[1]), n_ghost)
                x = r * np.cos(phi_r) * np.sin(theta)
                y = r * np.sin(phi_r) * np.sin(theta)
                z = r * np.cos(theta)
                # keep nightside only (x <= 0)
                keep = x <= 0.0
                if np.any(keep):
                    Xg = np.column_stack((x[keep], y[keep], z[keep]))
                    prevN = P.shape[0]
                    P = np.vstack((P, Xg))
                    Jc = np.concatenate((Jc, np.full(Xg.shape[0], float(GHOST_LOGJ_VALUE), dtype=float)))
                    # build a mask so we can damp their alpha later
                    ghost_mask = np.zeros(P.shape[0], dtype=bool)
                    ghost_mask[prevN:] = True

            # Per-point alpha/size from flux + radial/nightside scaling
            if P.size:
                vmin, vmax = VERB_CLIM
                rng = max(vmax - vmin, 1e-6)
                a = np.clip((Jc - vmin) / rng, 0.0, 1.0)  # 0..1 color position

                # Keep faint blues visible: do not suppress alpha too much at low flux.
                # Use a baseline alpha that doesn't vanish, then modulate gently with flux
                # and a soft fade-in from the very faint end.
                fade = max(LOGJ_FADE, 1e-6)
                fade_in = np.clip((Jc - LOGJ_MIN_VISIBLE) / fade, 0.0, 1.0)
                # Make faint flux visibly present while still emphasizing bright core
                alpha = (0.22 + 0.58 * a) * (0.55 + 0.45 * fade_in)

                # Defensive alignment: ensure scaling arrays match point count
                nP = P.shape[0] if isinstance(P, np.ndarray) else len(P)
                if 'cavity_scale' in locals() and isinstance(cavity_scale, np.ndarray) and cavity_scale.size:
                    if cavity_scale.shape[0] != nP:
                        if cavity_scale.shape[0] > nP:
                            cavity_scale = cavity_scale[:nP]
                        else:
                            cavity_scale = np.pad(cavity_scale, (0, nP - cavity_scale.shape[0]), constant_values=1.0)
                    alpha *= cavity_scale

                if (night_scale is not None) and isinstance(night_scale, np.ndarray) and night_scale.size:
                    if night_scale.shape[0] != nP:
                        if night_scale.shape[0] > nP:
                            night_scale = night_scale[:nP]
                        else:
                            night_scale = np.pad(night_scale, (0, nP - night_scale.shape[0]), constant_values=1.0)
                    alpha *= night_scale

                # Particle sizes: tie to color position, not alpha, so faint blues still draw.
                sizes = 2.5 + 6.5 * a

                # GFZ-style combo: use per-frame percentile stretch for the SCATTER colors,
                # while keeping the COLORBAR fixed to the global physical limits VERB_CLIM.
                # Derive lo/hi percentiles from NON-ghost points only so blue/cyan ghosts
                # do not bias the limits.
                # Use PRE-REPLICATION flux values so replication/mirroring do not bias color limits
                vals_for_limits = Jc_raw[np.isfinite(Jc_raw)]
                if vals_for_limits.size == 0:
                    lo, hi = VERB_CLIM
                else:
                    lo = float(np.percentile(vals_for_limits, PCTL_LOW))
                    hi = float(np.percentile(vals_for_limits, PCTL_HIGH))
                    # enforce minimum span
                    if hi - lo < MIN_SPAN:
                        mid = 0.5 * (hi + lo)
                        lo = mid - 0.5 * MIN_SPAN
                        hi = mid + 0.5 * MIN_SPAN
                    if SMOOTH_STRETCH:
                        slo, shi = _smooth_lo_hi(lo, hi)
                        lo, hi = float(slo), float(shi)

                # Per-frame normalization for both colors *and* colorbar (GFZ-like)
                local_norm = colors.Normalize(vmin=lo, vmax=hi)
                c_rel = np.clip(local_norm(Jc), 0.0, 1.0)
                RGBA = VERB_CMAP(c_rel)

                # Clamp alpha and assign to RGBA
                alpha = np.clip(alpha, 0.18, 0.90)
                if 'ghost_mask' in locals() and isinstance(ghost_mask, np.ndarray) and ghost_mask.size == alpha.shape[0]:
                    alpha[ghost_mask] *= 0.15
                RGBA[:, 3] = alpha

                # Update colorbar to match this frame’s local normalization
                sm.set_norm(local_norm)
                cbar.update_normal(sm)
                try:
                    ticks = np.linspace(lo, hi, 6)
                    cbar.set_ticks(ticks)
                    cbar.set_ticklabels([f"{t:.1f}" for t in ticks])
                    cbar.ax.tick_params(colors='white')
                except Exception:
                    pass
                try:
                    ax_prof.set_title(f"Flux PDF (per frame)   P{PCTL_LOW:.0f}–P{PCTL_HIGH:.0f}: {lo:.1f}…{hi:.1f}",
                                      color='white', fontsize=7, pad=1)
                except Exception:
                    pass

                # Update HUD text about scaling
                global stretch_text_artist
                label_txt = f"per-frame P{PCTL_LOW:.0f}–P{PCTL_HIGH:.0f} → [{lo:.1f},{hi:.1f}]"
                try:
                    if stretch_text_artist is None:
                        stretch_text_artist = ax.text2D(
                            0.08, 0.23, f"Color scaling {label_txt}",
                            transform=ax.transAxes, fontsize=8, color='white',
                            bbox=dict(facecolor='black', alpha=0.35, boxstyle='round,pad=0.2'))
                    else:
                        stretch_text_artist.set_text(f"Color scaling {label_txt}")
                except Exception:
                    pass

                # --- L-profile panel (VERB log10J vs L) ---
                try:
                    # Clear previous artists (simple and robust)
                    ax_prof.cla()
                    ax_prof.set_facecolor('none')
                    for s in ax_prof.spines.values():
                        s.set_visible(False)
                    ax_prof.tick_params(colors='white', labelsize=8)
                    ax_prof.grid(True, axis='both', linestyle=':', linewidth=0.5, alpha=0.25, color='white')
                    ax_prof.set_xlabel('McIlwain L', color='white', fontsize=8)
                    ax_prof.set_ylabel('log$_{10}$ J', color='white', fontsize=8)
                    # Plot the current VERB L-profile
                    if VERB_L_GRID is not None and np.size(VERB_L_GRID) and np.size(verb_log10J_L):
                        # Shaded band for current per-frame color stretch (lo..hi)
                        ax_prof.axhspan(lo, hi, color='yellow', alpha=0.12, linewidth=0.0)
                        ax_prof.plot(VERB_L_GRID, verb_log10J_L, color='white', linewidth=1.8, alpha=0.95)
                        # Mark L_peak
                        ax_prof.axvline(L_peak, color='#66bbff', linestyle='--', linewidth=1.2, alpha=0.9)
                        ax_prof.text(L_peak, hi, f'L$_{{\\mathrm{{peak}}}}$={L_peak:.2f}', color='#66bbff', fontsize=7,
                                     ha='left', va='bottom')
                        # Set axes limits: L-range from data; Y from global clamp for context
                        try:
                            L_lo, L_hi = float(np.nanmin(VERB_L_GRID)), float(np.nanmax(VERB_L_GRID))
                        except Exception:
                            L_lo, L_hi = 2.0, 10.0
                        ax_prof.set_xlim(L_lo, L_hi)
                        # Show full physical context but keep a bit of headroom
                        ax_prof.set_ylim(VERB_CLIM[0], VERB_CLIM[1])
                        ax_prof.set_title(f'VERB profile (frame)  P{PCTL_LOW:.0f}–P{PCTL_HIGH:.0f}: {lo:.1f}…{hi:.1f}',
                                          color='white', fontsize=8, pad=2)
                    else:
                        ax_prof.set_xlim(2.0, 10.0)
                        ax_prof.set_ylim(VERB_CLIM)
                        ax_prof.set_title('VERB profile (no data)', color='white', fontsize=8, pad=2)
                except Exception as _e_prof:
                    try:
                        dbg(f"[profile] update failed: {{_e_prof}}")
                    except Exception:
                        pass

                ax.scatter(P[:,0], P[:,1], P[:,2],
                           s=sizes, c=RGBA, marker='o',
                           linewidths=0.0, edgecolors='none',
                           depthshade=False, zorder=10)

                # Draw Earth LAST and force its artists to the very top
                if SHOW_EARTH:
                    # simple rotation so the texture spins once every EARTH_ROT_FRAMES
                    try:
                        rot_deg = (frame % max(int(EARTH_ROT_FRAMES), 1)) * (360.0 / max(int(EARTH_ROT_FRAMES), 1))
                    except Exception:
                        rot_deg = 0.0
                    _draw_earth_textured(ax, rot_deg=rot_deg)
                    if EARTH_OUTLINE_ON:
                        _draw_earth_outline(ax)

# =============================================================================
# Animate & save
# =============================================================================
def _build_output_path():
    try:
        start_str = pd.Timestamp(kp_times[0]).strftime("%Y%m%d%H")
        end_str   = pd.Timestamp(kp_times[-1]).strftime("%Y%m%d%H")
    except Exception:
        start_str, end_str = "start", "end"
    fname = f"GFZdonut_{selected_model}_{input_system}2{output_system}_{start_str}-{end_str}.mp4"
    return os.path.join(os.path.dirname(__file__), fname)

if __name__ == "__main__":
    # Number of frames equals the number of Kp samples on the right panel
    n_frames = int(len(kp_times))
# repeat each logical frame multiple times to stretch total duration
    repeat_factor = 5   # show each Kp frame 5× longer
    anim = FuncAnimation(fig, update, frames=np.repeat(range(n_frames), repeat_factor), interval=120, repeat=False)
    # Choose a writer (prefer ffmpeg, fall back to Pillow GIF if unavailable)
    out_path = _build_output_path()
    print(f"\n💾 Saving animation to {out_path} ...")
    try:
        writer = FFMpegWriter(fps=10, metadata={'artist': 'IRBEM+VERB'}, bitrate=3000)
        anim.save(out_path, writer=writer, dpi=100)
    except Exception as _e_ffmpeg:
        try:
            from matplotlib.animation import PillowWriter
            out_path = out_path.replace('.mp4', '.gif')
            print(f"ffmpeg not available ({_e_ffmpeg}); falling back to GIF: {out_path}")
            writer = PillowWriter(fps=8)
            anim.save(out_path, writer=writer, dpi=90)
        except Exception as _e_gif:
            print(f"❌ Could not save animation: {_e_gif}")
            print("\n✅ Done.")