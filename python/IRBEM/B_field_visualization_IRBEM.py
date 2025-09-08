from datetime import datetime, timedelta, timezone
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.animation import FuncAnimation, FFMpegWriter
from IRBEM import MagFields, Coords
from matplotlib import colors
from matplotlib import cm
import matplotlib.image as mpimg
import os
import sys
from glob import glob
from pathlib import Path

import matplotlib.dates as mdates

# --- Optional: Skyfield for TLE propagation (may be absent) ---
try:
    from typing import TYPE_CHECKING
except Exception:
    TYPE_CHECKING = False  # fallback for very old Python
try:
    from skyfield.api import load as _sf_load, EarthSatellite as _sf_EarthSatellite, wgs84 as _sf_wgs84  # type: ignore
    HAS_SKYFIELD = True
except Exception:
    HAS_SKYFIELD = False
    # Provide dummies so type checkers don't complain when referenced under guards
    _sf_load = None
    _sf_EarthSatellite = None
    _sf_wgs84 = None


# --- Debug controls ---
# Turn these on/off to print or render extra diagnostics
# To enable: set env vars before running, e.g.:
#   export IRBEM_VERBOSE=1
#   export IRBEM_DEBUG_SEEDS=1
# (No code change required at runtime.)
VERBOSE = bool(int(os.environ.get("IRBEM_VERBOSE", "0")))
DEBUG_SEEDS = bool(int(os.environ.get("IRBEM_DEBUG_SEEDS", "0")))   # scatter seed points
DEBUG_ONCE = {"header": False, "frame0": False}  # guards so we don't spam

def dbg(msg: str):
    if VERBOSE:
        try:
            print(msg)
        except Exception:
            pass

# Frames per full Earth rotation (visual only). Increase to slow rotation, decrease to speed up.
EARTH_ROT_FRAMES = 24

# Toggle drawing/processing of ARASE orbit (temporary skip)
SHOW_ARASE = False

def progress_bar(i, n, prefix="Rendering"):
    pct = int((i * 100) / n)
    bar = f"\r{prefix}: {pct:3d}%"
    sys.stdout.write(bar)
    sys.stdout.flush()
    if i == n:
        sys.stdout.write("\n")

from data_management.io.kp.read_kp_from_multiple_models import read_kp_from_multiple_models

# ---- Portable data-root handling ----
# Prefer an explicit IRBEM_DATA_ROOT env var; else default to <repo>/data next to this script
# (Assumes the project structure is .../IRBEM/<repo subdirs> and this file lives under .../IRBEM/python/IRBEM)
try:
    _here = Path(__file__).resolve()
    _repo_root = _here.parents[2] if len(_here.parents) > 2 else _here.parent
except Exception:
    _repo_root = Path.cwd()
DATA_ROOT = Path(os.environ.get("IRBEM_DATA_ROOT", str(_repo_root / "data")))

# Set defaults only if not already provided by the environment
os.environ.setdefault("RT_KP_NIEMEGK_STREAM_DIR", str(DATA_ROOT / "niemegk_kp"))
os.environ.setdefault("OMNI_LOW_RES_STREAM_DIR",  str(DATA_ROOT / "omni_low_res"))
os.environ.setdefault("RT_KP_ENSEMBLE_STREAM_DIR", str(DATA_ROOT / "ensemble_kp"))
os.environ.setdefault("RT_KP_SWPC_STREAM_DIR",    str(DATA_ROOT / "swpc_kp"))
os.environ.setdefault("KP_ENSEMBLE_OUTPUT_DIR",   str(DATA_ROOT / "ensemble_kp"))

# Optional ARASE data sources (leave empty by default; auto-discovery below will try to find one)
os.environ.setdefault("ARASE_PICKLE", "")
# If an alternate variable is provided, mirror it to ARASE_PICKLE
if os.environ.get("ARASE_PKL"):
    os.environ["ARASE_PICKLE"] = os.environ["ARASE_PKL"]
# os.environ.setdefault("ARASE_ORBIT_CSV", str(DATA_ROOT / "arase" / "arase_orbit_geo.csv"))
# os.environ.setdefault("ARASE_TLE_PATH",   str(DATA_ROOT / "arase" / "arase.tle"))

# --- Helper to auto-discover ARASE pickle if the default path doesn't exist ---
def _discover_arase_pickle():
    """Try to find an ARASE xGEO pickle on disk and return the newest match."""
    try:
        search_dirs = [
            os.path.dirname(__file__),
            os.path.expanduser("~/IRBEM/python/IRBEM"),
            os.path.expanduser("~/IRBEM/python"),
            os.path.expanduser("~/IRBEM/data/arase"),
            os.path.dirname(os.environ.get("ARASE_PICKLE", "")),
            str(DATA_ROOT),
            str(DATA_ROOT / "arase"),
        ]
        candidates = []
        for d in search_dirs:
            if d and os.path.isdir(d):
                candidates += glob(os.path.join(d, "arase*.*pickle"))
                candidates += glob(os.path.join(d, "*arase*pickle"))
        # Prefer files that contain 'xGEO' in the name
        prefer = [p for p in candidates if "xGEO" in os.path.basename(p)]
        picks = prefer or candidates
        if picks:
            picks.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return picks[0]
    except Exception:
        pass
    return None
# If the configured pickle isn't present, try to auto-discover one and set the env var
_disc = os.environ.get("ARASE_PICKLE", "")
if (not _disc) or (not os.path.isfile(_disc)):
    _found = _discover_arase_pickle()
    if _found:
        os.environ["ARASE_PICKLE"] = _found
        if VERBOSE:
            print(f"🔎 Auto-selected ARASE_PICKLE: {_found}")
import pandas as pd
# Time range for Kp data
start = datetime(2025, 8, 14, tzinfo=timezone.utc)
end = datetime(2025, 8, 17, tzinfo=timezone.utc)


# Read Kp data from multiple models (interpolation handled below)
kp_df = read_kp_from_multiple_models(start_time=start, end_time=end, download=True)
if not kp_df.empty:
    kp_df = kp_df.infer_objects(copy=False).resample("1h").interpolate(method="linear")

# Placeholder for Kp source info (update if metadata becomes available)
kp_source_info = {'model': 'default'}

# Save Kp data to CSV
save_dir = Path(__file__).resolve().parent
outputs_dir = save_dir / "outputs"
outputs_dir.mkdir(exist_ok=True)
csv_path = outputs_dir / "kp_data_reference.csv"
kp_df.to_csv(csv_path)


print(f"💾 Saved Kp data to {csv_path}")

# --- Kp series (for histogram & timeline) ---
kp_series = kp_df["kp"].astype(float).copy()
kp_times = pd.to_datetime(kp_df.index).to_pydatetime()
# Fixed 2-day window sanity (in case user changes start/end above)
anim_start = kp_times[0]
anim_end = kp_times[-1]

# Histogram bins (0..9 in 0.5 steps looks good on this scale)
hist_bins = np.arange(0.0, 9.5, 0.5)


# --- Satellite trail memory ---
sat_path = []

# --- Coordinate system setup ---
input_system = "SM"  
output_system = "GSM"
valid_coords = ["GEO", "GSE", "GSM", "SM", "MAG", "GEI"]
vebrbose = True  # Set to False to disable verbose output

if input_system not in valid_coords or output_system not in valid_coords:
    raise ValueError(f"Invalid coordinate system: {input_system} or {output_system}")

# --- Magnetic field model selection ---
# You can change this to any model name from extModels
selected_model = "T89"  # e.g., "T96", "T01", "None", etc.


# --- IRBEM model and coordinate transform helper ---
# Explicit sysaxes mapping for IRBEM wrapper
sysaxes_dict = {
    "GEO": 1,
    "GSE": 2,
    "GSM": 3,
    "SM": 4,
    "MAG": 5,
    "GEI": 6
}

sysaxes_index = sysaxes_dict.get(input_system, 4)  # Default to SM if not found
model = MagFields(
    kext=selected_model,
    options=[1, 0, 0, 0, 0],
    sysaxes=sysaxes_index,
    verbose=False
)
print(f"Using model: {selected_model}")
print(model.sysaxes)


coord = Coords(verbose=True)

# --- Helper: robust trace wrapper ---
def trace_field_line_safe(model, t_py, gsm_seed, kp_now, R0=2.0):
    """Call IRBEM.trace_field_line with sanitized types and fallback signatures.
    Returns the raw IRBEM output on success; raises RuntimeError on failure.
    Notes
    -----
    Many IRBEM Python builds expect:
      1) dict signature: trace_field_line(X_dict, maginput_dict, R0)
         where X_dict = {dateTime, x1, x2, x3} and maginput_dict has keys like 'Kp'.
      2) list signature: trace_field_line(times_list, seeds_list, R0, maginput_list)
      3) list+sysaxes:  trace_field_line(times_list, seeds_list, 3, R0, maginput_list)
    This helper tries them in the order (1) → (2) → (3).
    """
    # Sanitize inputs
    t0 = t_py if not hasattr(t_py, "to_pydatetime") else t_py.to_pydatetime()
    times_list = [t0]
    seeds_list = [(float(gsm_seed[0]), float(gsm_seed[1]), float(gsm_seed[2]))]
    mag_list = [float(kp_now) * 10.0]  # tenths for list-based signatures

    # First: dict-style call (this avoids "list has no attribute 'keys'")
    try:
        X = {"dateTime": t0, "x1": seeds_list[0][0], "x2": seeds_list[0][1], "x3": seeds_list[0][2]}
        mag_dict = {"Kp": float(kp_now) * 10.0}
        out = model.trace_field_line(X, mag_dict, float(R0))
        if VERBOSE:
            print("[trace] Used signature: dict X, dict maginput, R0")
        return out
    except Exception as e1:
        # Second: (times, seeds, R0, mag_list)
        try:
            out = model.trace_field_line(times_list, seeds_list, float(R0), mag_list)
            if VERBOSE:
                print("[trace] Used signature: times, seeds, R0, mag_list")
            return out
        except Exception as e2:
            # Third: (times, seeds, sysaxes=3, R0, mag_list)
            try:
                out = model.trace_field_line(times_list, seeds_list, 3, float(R0), mag_list)
                if VERBOSE:
                    print("[trace] Used signature: times, seeds, sysaxes=3, R0, mag_list")
                return out
            except Exception as e3:
                raise RuntimeError(f"trace_field_line failed: {e1} | {e2} | {e3}")

# --- Unified Seed Points (magnetic equator rings) ---
# Create a dense, Sun-fixed seed set directly in GSM so field lines do not rotate with Earth.
# Multiple L-shells and full 0..360° longitudes like the GFZ visualization.
L_shells = np.array([3.0, 4.0, 5.0, 6.0, 7.0])            # Re radii for multiple shells
phis_deg = np.linspace(0.0, 360.0, 60, endpoint=False)    # many longitudes

# --- GFZ-style camera limits (match MATLAB figure layout) ---
PLOT_XLIM = (-15.0, 15.0)
PLOT_YLIM = (-15.0, 15.0)
PLOT_ZLIM = (-10.0, 10.0)

# --- Camera/view constants to mimic GFZ field-line panel ---
# Choose an azimuth that puts +X (Sun direction) from left-to-right in screen space
CAMERA_ELEV = 15.0    # slight look-down
CAMERA_AZIM = 30.0   # rotate so Sun vector (+X in GSE/GSM) comes from left
# Add a small in-plane tilt for the Earth–Sun line like GFZ (negative tilts the line a bit downward to the right)
SUNLINE_SCREEN_TILT_DEG = +4

# Camera zoom: GFZ wide framing (no additional zoom)

CAM_ZOOM = 2.0


# --- Sun-line behaviour ---
# "physical"  : Earth→Sun vector re-evaluated each frame in the chosen output frame
#               (moves in GEO/GEI/SM, stays fixed in GSE/GSM).
# "static_ref": Freeze the Sun-line to the reference time t0 (GFZ-style static line).
SUNLINE_MODE = "physical"   # or "static_ref"
SUNLINE_SPAN = 12.0          # +/- extent of the line in Re


# --- Equatorial (z=0) plane overlay ---
# Render a semi-transparent plane to aid orientation. By default it shows the SM magnetic equatorial plane.
SHOW_EQUATOR_PLANE: bool = True
PLANE_FRAME: str = "GSM"          # one of: "SM", "GSM", "GSE", "GEO", or "output" (meaning 'use output_system')
PLANE_MODE: str = "static_ref"     # "physical" (updates each frame) or "static_ref" (locked to t0)
PLANE_GRID_N: int = 40            # grid resolution (N x N)
PLANE_COLOR = (0.30, 0.80, 1.00, 0.12)  # RGBA for the plane surface (light cyan, transparent)
PLANE_EDGE_COLOR = (0.85, 0.95, 1.00, 0.28)  # RGBA for central cross lines

# Draw the plane as a circular disk (clearer than a square) with a faint cross at the origin
PLANE_DRAW_DISK: bool = True
PLANE_DISK_RADIUS_RE: float = 12.0
PLANE_DISK_SEGMENTS: int = 180
PLANE_CROSS_COLOR = (1.0, 1.0, 1.0, 0.28)  # faint white
PLANE_CROSS_WIDTH: float = 0.9

# --- Hemisphere filtering for field lines ---
# Draw only one hemisphere to aid orientation. "SM" is recommended because SM-Z ≡ dipole axis.
SHOW_HEMISPHERE_ONLY: bool = False
HEMISPHERE_FRAME: str = "SM"     # frame in which z-sign determines hemisphere (e.g., "SM")
HEMISPHERE: str = "north"        # "north" or "south"


# --- Orientation HUD (axes triad + legend) ---
SHOW_ORIENTATION_HUD: bool = False
# Figure-relative box for the 3D inset triad (x, y, w, h). Tuned for GridSpec layout.
ORIENT_INSET_BOX = (0.12, 0.73, 0.16, 0.22)
# Location for the legend text in the left 3D axes (axes fraction)
ORIENT_TEXT_POS = (0.03, 0.96)
# Internal handle for the inset axis
_ORIENT_AX = None

# --- Big cardinal labels in main plot (for instant orientation) ---
SHOW_CARDINAL_LABELS: bool = False
CARDINAL_DIST_RE: float = 12.0   # distance from origin in Re
CARDINAL_FS: int = 10            # font size

# --- Testing: optionally override Kp for stress tests ---
USE_FAKE_KP: bool = False           # flip to True to force a constant Kp
FAKE_KP_VALUE: float = 8.0          # try 7–9 to see strong compression/tail stretching
# Env override: export KP_OVERRIDE=8.0 to enable via environment
try:
    _kp_env = os.environ.get("KP_OVERRIDE", "").strip()
    if _kp_env:
        FAKE_KP_VALUE = float(_kp_env)
        USE_FAKE_KP = True
        if VERBOSE:
            print(f"⚠️ Using KP_OVERRIDE={FAKE_KP_VALUE}")
except Exception:
    pass

# --- Print config header (one-time only, after camera/Sun-line vars exist) ---
if not DEBUG_ONCE["header"]:
    dbg("=== IRBEM Visualization Config ===")
    dbg(f"Model: {selected_model} | sysaxes(input)={sysaxes_index} ({input_system}) → {output_system}")
    dbg(f"Camera elev={globals().get('CAMERA_ELEV','?')}°, "
        f"azim={globals().get('CAMERA_AZIM','?')}°, "
        f"zoom={globals().get('CAM_ZOOM','?')}")
    dbg(f"Sunline: mode={globals().get('SUNLINE_MODE','?')}, "
        f"span={globals().get('SUNLINE_SPAN','?')} Re, "
        f"tilt={globals().get('SUNLINE_SCREEN_TILT_DEG','?')}°")
    dbg(f"Kp override: USE_FAKE_KP={globals().get('USE_FAKE_KP','?')}, "
        f"FAKE_KP_VALUE={globals().get('FAKE_KP_VALUE','?')}")
    dbg(f"Seeds: L_shells={list(L_shells)}, longitudes={len(phis_deg)}")
    DEBUG_ONCE["header"] = True

def _zoom_limits(lims, zoom):
    """Return limits zoomed about the center by factor 'zoom'."""
    lo, hi = float(lims[0]), float(lims[1])
    c = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) / max(zoom, 1e-6)
    return (c - half, c + half)

# --- Per–L-shell colors (GFZ-style: one color per L value) ---
# Use a discrete colormap with as many levels as L-shells.
_n_L = len(L_shells)
_n_lon = len(phis_deg)
_cmap_L = mpl.colormaps.get_cmap('viridis')
COLOR_BFIELD = _cmap_L(np.linspace(0, 1, _n_L))[:, :3]  # RGB only

L_grid, PHI_grid = np.meshgrid(L_shells, phis_deg, indexing="ij")
phi = np.deg2rad(PHI_grid)

# Equatorial plane in GSM: z = 0, x = R*cos(phi), y = R*sin(phi)
X_gsm = L_grid * np.cos(phi)
Y_gsm = L_grid * np.sin(phi)
Z_gsm = np.zeros_like(X_gsm)

# Flatten to (N,3). These are Sun-fixed seeds; use them *as-is* for tracing each frame.
seeds_gsm_static = np.column_stack((X_gsm.ravel(), Y_gsm.ravel(), Z_gsm.ravel()))

# Keep a placeholder so downstream names still exist (not used for tracing)
seeds_array = seeds_gsm_static.copy()


# --- Time Base ---
times = list(pd.to_datetime(kp_df.index))

# Use a fixed reference time for display transforms so geometry isn't rotating
t0 = times[0]

def _to_py_utc(ts):
    """Return a timezone-naive Python datetime in UTC for Coords/IRBEM transforms."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    # Coords typically expects naive datetimes; strip tzinfo after converting to UTC
    return t.to_pydatetime().replace(tzinfo=None)

def transform_fixed(arr, sys_in, sys_out):
    """Transform using the fixed reference time t0 (non-rotating frame)."""
    import numpy as _np
    py = _to_py_utc(t0)
    tt = [py] * (arr.shape[0] if arr.ndim == 2 else 1)
    return coord.transform(tt, arr, sys_in, sys_out)

# Compute static GSM seeds once using the fixed transform
# seeds_gsm_static = transform_fixed(seeds_array, "GEO", "GSM")

# Insert SHOW_ARASE gating for ARASE orbit block
if SHOW_ARASE:
# --- Load ARASE orbit data (real orbit with multiple fallbacks) ---
# Priority:
#   1) Pickle with xGEO and MATLAB datenum (existing GFZ export)
#   2) CSV with columns: time (UTC ISO8601), x,y,z in GEO [Re]
#   3) TLE propagation via skyfield (requires ARASE_TLE_PATH), positions returned in TEME [km] → convert to GEI → GEO [Re]
#
# Configure with environment variables if paths differ:
#   ARASE_PICKLE   : path to a GFZ-style pickle with {'time', 'xGEO'} (xGEO in Re)
#   ARASE_ORBIT_CSV: path to CSV time,x,y,z (GEO, Re)
#   ARASE_TLE_PATH : path to a TLE file containing ERG/ARASE lines (NORAD 41895)
    import pickle

    def _load_arase_pickle(pth):
        with open(pth, "rb") as f:
            d = pickle.load(f)
        # Accept several possible key spellings from GFZ exports
        if "xGEO" in d:
            xyz_geo = np.array(d["xGEO"], dtype=float)
        elif "x_geo" in d:
            xyz_geo = np.array(d["x_geo"], dtype=float)
        elif "x" in d and isinstance(d["x"], (list, np.ndarray)):
            xyz_geo = np.column_stack([d["x"], d.get("y"), d.get("z")]).astype(float)
        else:
            raise ValueError("Unsupported ARASE pickle structure: no xGEO/x_geo/x,y,z keys")
        # Time can be MATLAB datenum or already datetime-like
        if "time" in d:
            t_raw = np.array(d["time"]).flatten()
            # MATLAB datenum → pandas Timestamp (days since 0000-01-00); shift by 719529 to UNIX epoch days
            if np.issubdtype(t_raw.dtype, np.number):
                t = pd.to_datetime(t_raw - 719529, unit="D", utc=True)
            else:
                t = pd.to_datetime(t_raw, utc=True)
        else:
            raise ValueError("ARASE pickle missing 'time'")
        df = pd.DataFrame(xyz_geo, index=t, columns=["x", "y", "z"])  # assume Re; we will unit-check below
        return df

    def _load_arase_csv(pth):
        df = pd.read_csv(pth)
        t = pd.to_datetime(df["time"], utc=True)
        return pd.DataFrame({
            "x": df["x"].astype(float),
            "y": df["y"].astype(float),
            "z": df["z"].astype(float),
        }, index=t)

    def _load_arase_from_tle(times_utc, tle_path):
        if not HAS_SKYFIELD:
            if VERBOSE:
                print("⚠️ skyfield not available for TLE propagation")
            return None
        with open(tle_path, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        sats = []
        i = 0
        while i + 2 < len(lines):
            name = lines[i]
            l1 = lines[i + 1]
            l2 = lines[i + 2]
            if l1.startswith("1 ") and l2.startswith("2 "):
                try:
                    sats.append(_sf_EarthSatellite(l1, l2, name))
                except Exception:
                    pass
                i += 3
            else:
                i += 1
        if not sats:
            if VERBOSE:
                print("⚠️ No valid TLEs parsed for ARASE.")
            return None
        sat = None
        for s in sats:
            if ("ERG" in s.name.upper()) or ("ARASE" in s.name.upper()) or ("41895" in str(s.model.satnum)):
                sat = s
                break
        if sat is None:
            sat = sats[0]
        ts = _sf_load.timescale()
        sf_times = ts.from_datetimes([t.to_pydatetime() for t in times_utc])
        geocentric = sat.at(sf_times)
        r_km = np.array(geocentric.position.km).T  # (N,3)
        Re_km = 6371.2
        r_re = r_km / Re_km
        return pd.DataFrame(r_re, index=times_utc, columns=["x", "y", "z"])

    ARASE_PICKLE = os.environ.get("ARASE_PICKLE", "")
    ARASE_CSV    = os.environ.get("ARASE_ORBIT_CSV", str(DATA_ROOT / "arase" / "arase_orbit_geo.csv"))
    ARASE_TLE    = os.environ.get("ARASE_TLE_PATH",   str(DATA_ROOT / "arase" / "arase.tle"))

    arase_df = None
    ARASE_PICKLE = os.environ.get("ARASE_PICKLE", ARASE_PICKLE)
    if ARASE_PICKLE and os.path.isfile(ARASE_PICKLE):
        try:
            arase_df = _load_arase_pickle(ARASE_PICKLE)
            print(f"🛰️ ARASE: loaded pickle → {ARASE_PICKLE}")
        except Exception as e:
            print("⚠️ Failed to read ARASE pickle:", e)
            arase_df = None
    if arase_df is None and ARASE_CSV and os.path.isfile(ARASE_CSV):
        try:
            arase_df = _load_arase_csv(ARASE_CSV)
            print(f"🛰️ ARASE: loaded CSV → {ARASE_CSV}")
        except Exception as e:
            print("⚠️ Failed to read ARASE CSV:", e)
            arase_df = None
    if arase_df is None and ARASE_TLE and os.path.isfile(ARASE_TLE):
        try:
            times_utc = pd.to_datetime(times).tz_convert("UTC")
            arase_df = _load_arase_from_tle(times_utc, ARASE_TLE)
            if arase_df is not None:
                print(f"🛰️ ARASE: propagated from TLE → {ARASE_TLE}")
        except Exception as e:
            print("⚠️ Failed to propagate ARASE from TLE:", e)
            arase_df = None

    if arase_df is None:
        print("⚠️ ARASE orbit not available. Set ARASE_PICKLE / ARASE_ORBIT_CSV / ARASE_TLE_PATH, or place a pickle in the script folder.")
        arase_data = None
    else:
        # Ensure timezone-aware UTC index
        arase_df = arase_df.infer_objects(copy=False)
        if arase_df.index.tz is None:
            arase_df.index = arase_df.index.tz_localize("UTC")
        # Heuristic unit check: if distances look like km (> 100 Re), convert to Re
        try:
            rmag = np.linalg.norm(arase_df[["x","y","z"]].values, axis=1)
            if np.nanmax(rmag) > 100.0:  # way too large for Re ⇒ likely km
                arase_df[["x","y","z"]] = arase_df[["x","y","z"]] / 6371.2
                if VERBOSE:
                    print("ℹ️ Converted ARASE orbit from km to Re")
        except Exception:
            pass
        # Interpolate smoothly to animation timeline (avoid clumps)
        forecast_times = pd.to_datetime(times).tz_convert("UTC")
        # Build a continuous time-indexed series, then reindex to the target times using time interpolation
        arase_df_sorted = arase_df.sort_index()
        arase_cont = arase_df_sorted.reindex(
            pd.date_range(arase_df_sorted.index.min(), arase_df_sorted.index.max(), freq="1min", tz="UTC")
        ).interpolate(method="time").ffill().bfill()
        # Reindex to animation timeline and fill gracefully (time-aware interpolation).
        arase_interp = arase_cont.reindex(forecast_times)
        # First try time interpolation on each column, then fallback to nearest within 30 min,
        # finally forward/back fill to avoid small gaps that cause long jumps.
        arase_interp = arase_interp.interpolate(method="time", limit=60)  # up to 60 min gaps
        # Any remaining holes: nearest within 30 minutes
        nearest = arase_cont.reindex(forecast_times, method="nearest", tolerance="30min")
        arase_interp = arase_interp.combine_first(nearest).ffill().bfill()
        arase_data = True

else:
    # Skip any ARASE I/O / transforms
    arase_df = None
    arase_data = None
    arase_orbit_transformed = None

# --- Helpers for ARASE rendering ---
def _smooth_rows(xyz: np.ndarray, k: int = 5) -> np.ndarray:
    """Simple moving-average smoothing along time axis for (N,3) arrays).

    Notes
    -----
    numpy.convolve(..., mode="same") returns a length equal to the *larger* of
    the two inputs. If the window (k) is longer than the valid data segment,
    assignment back into the masked array fails. We therefore cap the window
    to the number of valid samples in each column.
    """
    if (
        xyz is None
        or not isinstance(xyz, np.ndarray)
        or xyz.ndim != 2
        or xyz.shape[1] != 3
        or k <= 1
    ):
        return xyz
    out = xyz.copy()
    for j in range(3):
        col = out[:, j]
        ok = ~np.isnan(col)
        n_ok = int(ok.sum())
        if n_ok > 2:
            # Cap window to available valid samples to keep lengths consistent
            win = int(min(k, n_ok))
            ker = np.ones(win, dtype=float) / float(win)
            vals = col[ok].astype(float)
            sm = np.convolve(vals, ker, mode="same")  # length == n_ok since win <= n_ok
            col[ok] = sm
            out[:, j] = col
    return out

def _plot_tail_segments(ax, xyz: np.ndarray, **kw) -> None:
    """Plot a polyline that may contain NaNs by splitting into valid segments."""
    if xyz is None or not isinstance(xyz, np.ndarray) or xyz.size == 0:
        return
    valid = ~np.isnan(xyz).any(axis=1)
    if not valid.any():
        return
    start = None
    N = xyz.shape[0]
    for i in range(N + 1):
        end_seg = (i == N) or (not valid[i])
        if (i < N) and valid[i] and start is None:
            start = i
        if end_seg and start is not None:
            seg = xyz[start:i]
            if seg.shape[0] > 1:
                ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], **kw)
            start = None

# Cache for transformed ARASE orbit
arase_orbit_transformed = None

# --- Plot Setup (GFZ-style dashboard: left 3D, right Kp panel) ---
fig = plt.figure(figsize=(14, 7), constrained_layout=True)
fig.patch.set_facecolor('black')
# Give the right panel more reserved width and add a small inter-panel padding
gs = fig.add_gridspec(1, 2, width_ratios=[2.8, 1.2])
# Tighten paddings so panels never spill out of the canvas
try:
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.02, wspace=0.02, hspace=0.02)
except Exception:
    pass
ax = fig.add_subplot(gs[0, 0], projection='3d')
ax.set_facecolor('black')
ax_kp = fig.add_subplot(gs[0, 1])


# --- Inset axes: single Kp time series (with peak marker + moving cursor) ---
import matplotlib.dates as mdates

# ax_kp already created in the right column via GridSpec
ax_kp.set_facecolor('black')
for spine in ax_kp.spines.values():
    spine.set_color('white')
ax_kp.tick_params(colors='white', labelsize=8)

# Convert datetimes to numeric once
kp_numtimes = mdates.date2num(kp_times)

# --- Improved Kp panel: background bands + area + smoothed line + peak annotations ---
# Background bands for qualitative regimes
bands = [
    (0.0, 2.0, '#2e7d32', 'quiet'),
    (2.0, 4.0, '#558b2f', 'unsettled'),
    (4.0, 5.0, '#9e9d24', 'active'),
    (5.0, 7.0, '#f57f17', 'storm'),
    (7.0, 9.0, '#b71c1c', 'severe')
]
for (y0, y1, col, label) in bands:
    ax_kp.axhspan(y0, y1, color=col, alpha=0.08, linewidth=0)
    ax_kp.text(kp_numtimes[-1], 0.5*(y0+y1), label, color='white', fontsize=7,
               ha='right', va='center', alpha=0.8)

# Filled area for raw hourly Kp
ax_kp.fill_between(kp_numtimes, kp_series.values, 0.0, step='mid',
                   color='#00c000', alpha=0.35)

# Smoothed trend (centered rolling median)
kp_smooth = pd.Series(kp_series.values).rolling(window=3, center=True, min_periods=1).median().to_numpy()
ax_kp.plot(kp_numtimes, kp_smooth, color='#00ff66', linewidth=2.0, label='smoothed')

# Annotate up to 3 local peaks (simple neighborhood test)
vals = kp_series.values.astype(float)
if vals.size >= 3:
    locmax = np.r_[False, (vals[1:-1] > vals[:-2]) & (vals[1:-1] >= vals[2:]), False]
    peak_idx = np.where(locmax)[0]
    # Take top-3 by value
    if peak_idx.size:
        top_idx = peak_idx[np.argsort(vals[peak_idx])[-3:]]
        for pi in np.sort(top_idx):
            ax_kp.plot(kp_numtimes[pi], vals[pi], marker='o', markersize=4, color='red', zorder=6)
            ax_kp.text(kp_numtimes[pi], vals[pi] + 0.25, f"{vals[pi]:.1f}", color='red', fontsize=7,
                       ha='center', va='bottom')

# Moving vertical line (updated per frame in update())
vline_kp = ax_kp.axvline(kp_numtimes[0], color='yellow', linewidth=1.0, alpha=0.9)

# Add a dashed red divider at 'now' (approx boundary between nowcast and forecast)
try:
    utc_now_num = mdates.date2num(datetime.now(timezone.utc).replace(tzinfo=timezone.utc))
    if kp_numtimes[0] <= utc_now_num <= kp_numtimes[-1]:
        ax_kp.axvline(utc_now_num, color='red', linestyle='--', linewidth=1.0, alpha=0.9)
except Exception:
    pass

# Add GFZ-style labels
ax_kp.text(kp_numtimes[0], 8.6, 'GFZ nowcast', color='#00ff00', fontsize=7, ha='left', va='center')
ax_kp.text(kp_numtimes[-1], 8.6, 'Forecast', color='#00ff00', fontsize=7, ha='right', va='center')

# Axes formatting
ax_kp.set_xlim(kp_numtimes[0], kp_numtimes[-1])
ax_kp.set_ylim(0, 9)
ax_kp.set_ylabel('Kp index', color='white', fontsize=9)
ax_kp.xaxis.set_major_locator(mdates.HourLocator(interval=6))
ax_kp.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d\n%H:%M'))
ax_kp.set_title('Kp time series', color='white', fontsize=9)

# Improved y-axis grid and ticks for clarity
ax_kp.set_yticks(np.arange(0, 10, 1))
ax_kp.grid(True, axis='y', which='major', linewidth=0.5, alpha=0.25, color='white')
ax_kp.grid(False, axis='x')

def _plane_extent_re():
    """Choose a square half-extent (in Re) that comfortably covers plot limits.
    Oversize so the plane extends beyond the plotting box (avoids the cube-face look).
    """
    x_ext = max(abs(PLOT_XLIM[0]), abs(PLOT_XLIM[1]))
    y_ext = max(abs(PLOT_YLIM[0]), abs(PLOT_YLIM[1]))
    return float(max(x_ext, y_ext) * 1.15)  # modest oversize (~15%)

def _make_plane_grid(extent_re: float, n: int):
    xs = np.linspace(-extent_re, extent_re, n)
    ys = np.linspace(-extent_re, extent_re, n)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    return X, Y, Z

def draw_equatorial_plane(ax, frame: int) -> None:
    """Draw a translucent z=0 plane from a chosen source frame into the current output_system.

    The plane is defined as z=0 in PLANE_FRAME and then transformed to output_system.
    If PLANE_FRAME == "output", it is created directly in the output frame.
    """
    if not SHOW_EQUATOR_PLANE:
        return

    # Source frame for the plane geometry
    src_frame = PLANE_FRAME if PLANE_FRAME.lower() != "output" else output_system

    try:
        if PLANE_DRAW_DISK:
            R = float(PLANE_DISK_RADIUS_RE)
            th = np.linspace(0, 2*np.pi, max(12, int(PLANE_DISK_SEGMENTS)), endpoint=True)
            circle_src = np.column_stack([R*np.cos(th), R*np.sin(th), np.zeros_like(th)])
            # Close the loop
            if not np.allclose(circle_src[0], circle_src[-1]):
                circle_src = np.vstack([circle_src, circle_src[0]])
            # Transform to output frame
            if PLANE_MODE == "physical":
                t_list = [_to_py_utc(times[frame])] * circle_src.shape[0]
                circle_out = coord.transform(t_list, circle_src, src_frame, output_system)
            else:
                circle_out = transform_fixed(circle_src, src_frame, output_system)
            # Create a filled polygon from the circle (fan triangulation not needed: single ring as Poly3DCollection)
            verts = [list(map(tuple, circle_out))]
        else:
            # Fallback: square quad (oversized)
            extent = _plane_extent_re()
            corners_src = np.array([
                [-extent, -extent, 0.0],
                [ extent, -extent, 0.0],
                [ extent,  extent, 0.0],
                [-extent,  extent, 0.0],
            ], dtype=float)
            if PLANE_MODE == "physical":
                t_list = [_to_py_utc(times[frame])] * corners_src.shape[0]
                corners_out = coord.transform(t_list, corners_src, src_frame, output_system)
            else:
                corners_out = transform_fixed(corners_src, src_frame, output_system)
            verts = [list(map(tuple, corners_out))]

        # Add the translucent plane
        poly = Poly3DCollection(verts,
                                facecolors=[PLANE_COLOR[:3]],
                                edgecolors='none', linewidths=0)
        try:
            poly.set_alpha(float(PLANE_COLOR[3]))
        except Exception:
            pass
        try:
            poly.set_clip_on(False)  # avoid being cut by axes box
        except Exception:
            pass
        poly.set_zorder(1)
        ax.add_collection3d(poly)

        # Draw a faint cross through the origin on the plane (+X and +Y in the output frame)
        try:
            R = float(PLANE_DISK_RADIUS_RE if PLANE_DRAW_DISK else _plane_extent_re())
            cross_src = np.array([
                [-R, 0.0, 0.0], [R, 0.0, 0.0],  # X-axis segment in the plane
                [0.0, -R, 0.0], [0.0, R, 0.0],  # Y-axis segment in the plane
            ])
            if PLANE_MODE == "physical":
                t_list2 = [_to_py_utc(times[frame])] * cross_src.shape[0]
                cross_out = coord.transform(t_list2, cross_src, src_frame, output_system)
            else:
                cross_out = transform_fixed(cross_src, src_frame, output_system)
            # Plot the two segments
            ax.plot(cross_out[0:2,0], cross_out[0:2,1], cross_out[0:2,2],
                    color=PLANE_CROSS_COLOR, linewidth=PLANE_CROSS_WIDTH, solid_capstyle='round', zorder=2)
            ax.plot(cross_out[2:4,0], cross_out[2:4,1], cross_out[2:4,2],
                    color=PLANE_CROSS_COLOR, linewidth=PLANE_CROSS_WIDTH, solid_capstyle='round', zorder=2)
        except Exception:
            pass
    except Exception:
        return


# --- Box/axes styling ---
SHOW_3D_BOX: bool = False  # set True to restore the cubic grid/cage


def style_axes_box(ax):
    """Hide the 3D cage/grid so only the translucent plane remains visible."""
    if SHOW_3D_BOX:
        return
    # No background grid
    try:
        ax.grid(False)
    except Exception:
        pass
    # Hide panes entirely (faces and edges)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        try:
            pane.set_visible(False)
            pane.set_edgecolor('none')
            pane.set_facecolor((0, 0, 0, 0))
        except Exception:
            pass
    # Remove ticks and ticklabels
    try:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    except Exception:
        pass
    # Nuke axis lines, grid lines, and tick lines via private _axinfo (mplot3d)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis._axinfo['grid'].update(color=(0, 0, 0, 0), linewidth=0)
            axis._axinfo['axisline'].update(color=(0, 0, 0, 0), linewidth=0)
            axis._axinfo['tick'].update(color=(0, 0, 0, 0), linewidth=0)
            axis._axinfo['ticklabel'].update(color=(0, 0, 0, 0))
        except Exception:
            pass
    # Some Matplotlib versions respect this for frames
    try:
        ax.set_frame_on(False)
    except Exception:
        pass

# --- Big cardinal label helper ---
def draw_cardinal_labels(ax):
    """Place +X/−X, +Y/−Y, +Z/−Z labels in the output frame so the viewer instantly knows orientation."""
    if not SHOW_CARDINAL_LABELS:
        return
    try:
        d = float(CARDINAL_DIST_RE)
        fs = int(CARDINAL_FS)
        items = [
            (np.array([+1.0, 0.0, 0.0]), "+X  dayside",   "#ffd400"),  # yellow
            (np.array([-1.0, 0.0, 0.0]), "−X  nightside", "#ffd400"),
            (np.array([0.0, +1.0, 0.0]), "+Y  dusk",      "#66ff66"),  # green
            (np.array([0.0, -1.0, 0.0]), "−Y  dawn",      "#66ff66"),
            (np.array([0.0, 0.0, +1.0]), "+Z  north",     "#66aaff"),  # blue
            (np.array([0.0, 0.0, -1.0]), "−Z  south",     "#66aaff"),
        ]
        for v, txt, col in items:
            p = d * v
            ax.text(p[0], p[1], p[2], txt,
                    color=col, fontsize=fs, weight='bold',
                    ha='center', va='center',
                    bbox=dict(facecolor='black', alpha=0.35, boxstyle='round,pad=0.2'),
                    zorder=50)
    except Exception:
        pass

def _clip_fieldline_to_hemisphere(pos_plot: np.ndarray,
                                  pos_src: np.ndarray,
                                  times_list: list,
                                  src_frame: str,
                                  hemi_frame: str,
                                  hemi: str) -> tuple | None:
    """Return (x, y, z) arrays clipped to the requested hemisphere and truncated at z=0.

    Parameters
    ----------
    pos_plot : (N,3) ndarray
        Field line positions already transformed into the *plot/output* frame (what we will draw).
    pos_src : (N,3) ndarray
        The same field line positions in the IRBEM-return frame (GEO/GSM) used for testing hemisphere.
    times_list : list of datetime-like
        One timestamp per point for Coords.transform.
    src_frame : str
        Frame of pos_src ("GEO" or "GSM").
    hemi_frame : str
        Frame in which z-sign determines hemisphere (e.g., "SM").
    hemi : str
        "north" or "south".
    """
    if pos_plot is None or pos_src is None:
        return None
    if pos_plot.ndim != 2 or pos_plot.shape[1] != 3 or pos_plot.shape[0] == 0:
        return None
    try:
        hemi_sign = +1.0 if str(hemi).lower().startswith('n') else -1.0
        # Transform the *source* coordinates into the hemisphere-test frame
        pos_hemi = coord.transform(times_list, pos_src, src_frame, hemi_frame)
        z = pos_hemi[:, 2] * hemi_sign
        # Boolean mask where points are in the requested hemisphere
        m = z >= 0.0
        if not np.any(m):
            return None
        # Find contiguous True segments; keep the segment with the highest mean z (i.e., the polar branch)
        idx_true = np.flatnonzero(m)
        # Split into segments where consecutive indices are not adjacent
        splits = np.where(np.diff(idx_true) > 1)[0] + 1
        segments = np.split(idx_true, splits)
        if not segments:
            return None
        # Score segments by mean z (prefer the one deeper in this hemisphere)
        best_seg = max(segments, key=lambda seg: float(np.mean(z[seg])) if len(seg) else -1e9)
        if best_seg.size == 0:
            return None
        i0, i1 = int(best_seg[0]), int(best_seg[-1])
        # Now refine the ends to intersect exactly at z=0 if they abut a sign change
        def _intersect_zero(i_a, i_b):
            # linear interpolation between i_a (inside) and i_b (outside) in the *plot* frame
            za = z[i_a]
            zb = z[i_b]
            if (za >= 0 and zb < 0) or (za <= 0 and zb > 0):
                t = float(za) / float(za - zb + 1e-12)
                pa = pos_plot[i_a]
                pb = pos_plot[i_b]
                return (1.0 - t) * pa + t * pb
            return None
        # Left boundary
        if i0 > 0 and not m[i0 - 1]:
            p0 = _intersect_zero(i0, i0 - 1)
        else:
            p0 = pos_plot[i0]
        # Right boundary
        if i1 + 1 < m.size and not m[i1 + 1]:
            p1 = _intersect_zero(i1, i1 + 1)
        else:
            p1 = pos_plot[i1]
        # Assemble clipped polyline in the plot frame
        clipped = pos_plot[i0:i1 + 1].copy()
        # Replace endpoints with the intersection points when computed
        if p0 is not None:
            clipped[0] = p0
        if p1 is not None:
            clipped[-1] = p1
        if clipped.shape[0] < 2:
            return None
        return clipped[:, 0], clipped[:, 1], clipped[:, 2]
    except Exception:
        return None

def draw_static_elements(ax, frame, azim_angle):
    ax.clear()
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')

    ax.set_title(f"{input_system} → {output_system}", color='white', fontsize=8)

    # Slightly rotated more toward the camera
    ax.view_init(elev=CAMERA_ELEV, azim=CAMERA_AZIM)
    # Match GFZ aspect (a bit wider than tall)
    try:
        # Slightly tighter framing (GFZ-like): wider X, compressed Z
        ax.set_box_aspect((1.0, 0.85, 0.65))
    except Exception:
        pass
    # GFZ-style camera limits with a small protective margin (pre-zoom)
    _M = 1.0  # Re margin to prevent clipping
    ax.set_xlim(_zoom_limits((PLOT_XLIM[0]-_M, PLOT_XLIM[1]+_M), CAM_ZOOM))
    ax.set_ylim(_zoom_limits((PLOT_YLIM[0]-_M, PLOT_YLIM[1]+_M), CAM_ZOOM))
    ax.set_zlim(_zoom_limits((PLOT_ZLIM[0]-_M, PLOT_ZLIM[1]+_M), CAM_ZOOM))

    # --- Earth–Sun line (GSE +X expressed in output_system) ---
    try:
        n_sl = 200
        # Draw only the physically meaningful +X GSE half-line (Earth → Sun)
        x_sl = np.linspace(0.0, SUNLINE_SPAN, n_sl)
        sunline_gse = np.column_stack([x_sl, np.zeros(n_sl), np.zeros(n_sl)])

        if SUNLINE_MODE == "physical":
            # Re-evaluate Earth→Sun in the current frame's orientation.
            t_list = [_to_py_utc(times[frame])] * n_sl
            sunline_out = coord.transform(t_list, sunline_gse, "GSE", output_system)
        else:
            # Static reference: freeze at t0 for a GFZ-style composition.
            sunline_out = transform_fixed(sunline_gse, "GSE", output_system)

        # Apply a gentle in-plane tilt around Z to match GFZ's diagonal look
        if abs(SUNLINE_SCREEN_TILT_DEG) > 1e-6:
            th = np.radians(SUNLINE_SCREEN_TILT_DEG)
            Rz = np.array([[np.cos(th), -np.sin(th), 0.0],
                           [np.sin(th),  np.cos(th), 0.0],
                           [0.0,         0.0,        1.0]])
            sunline_out = (Rz @ sunline_out.T).T

        # Ensure the line runs from left→right in the current view
        if sunline_out[0, 0] > sunline_out[-1, 0]:
            sunline_plot = sunline_out[::-1]
        else:
            sunline_plot = sunline_out

        # --- Keep only the camera-facing half of the +X Sun line ---
        # Compute camera viewing direction in data coords (unit vector pointing from origin toward the camera)
        az = np.radians(CAMERA_AZIM)
        el = np.radians(CAMERA_ELEV)
        # Camera position on a unit sphere; viewing direction is from camera to origin = -pos
        cam_pos = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        view_dir = -cam_pos / (np.linalg.norm(cam_pos) + 1e-12)

        # Keep only points with positive dot(view_dir, point) → "in front" of the origin relative to camera
        dots = sunline_plot @ view_dir
        mask = dots > 0.0
        if mask.any():
            sunline_vis = sunline_plot[mask]
            # Tiny nudge toward camera to avoid z-fighting with Earth surface
            sunline_vis = sunline_vis + 0.01 * view_dir
        else:
            # Fallback: use original sunline if all points are behind (shouldn't happen for +X in GSM/GSE)
            sunline_vis = sunline_plot

        # --- Debug: print sunline diagnostics for frame 0 only ---
        if (frame == 0) and (not DEBUG_ONCE["frame0"]):
            dbg(f"[frame0] sunline_out[0]={sunline_out[0]}, sunline_out[-1]={sunline_out[-1]}")
            dbg(f"[frame0] view_dir={view_dir}")
            dbg(f"[frame0] kept {sunline_vis.shape[0]} pts on camera-facing side")

        ax.plot(sunline_vis[:, 0], sunline_vis[:, 1], sunline_vis[:, 2],
                linestyle=":", linewidth=1.5, color="yellow", alpha=0.9)

        # Label at ~30% along the visible segment
        ip = int(0.3 * (len(sunline_vis) - 1))
        ip = np.clip(ip, 0, len(sunline_vis) - 1)
        ax.text(sunline_vis[ip, 0], sunline_vis[ip, 1], sunline_vis[ip, 2],
                'Earth–Sun line', fontsize=8, color='yellow', ha='left', va='bottom')
    except Exception:
        pass
    
    style_axes_box(ax)

    if SHOW_ORIENTATION_HUD:
        # Orientation legend (top-left of 3D pane)
        try:
            legend_lines = [
                f"Plot frame: {output_system}",
                f"Plane: z=0 in {PLANE_FRAME} ({PLANE_MODE})" if SHOW_EQUATOR_PLANE else "Plane: off",
                f"Sun line: {SUNLINE_MODE}",
                (f"Field lines: hemisphere={HEMISPHERE} in {HEMISPHERE_FRAME}" if SHOW_HEMISPHERE_ONLY else "Field lines: full"),
            ]
            ax.text2D(ORIENT_TEXT_POS[0], ORIENT_TEXT_POS[1], "\n".join(legend_lines),
                      transform=ax.transAxes, fontsize=7, color='#b0e0ff',
                      bbox=dict(facecolor='black', alpha=0.45, boxstyle='round,pad=0.25'))
        except Exception:
            pass

    # Big cardinal labels for instant orientation
    draw_cardinal_labels(ax)

    # --- Compute Dipole Orientation ---
    sm_z = np.array([[0, 0, 0], [0, 0, 1]])  # SM Z-axis
    dipole_times = [_to_py_utc(times[frame])] * 2
    dipole_xyz = coord.transform(dipole_times, sm_z, "SM", output_system)
    dipole_dir = dipole_xyz[1] - dipole_xyz[0]
    dipole_dir /= np.linalg.norm(dipole_dir)

    # Earth texture
    texture_path = os.path.join(os.path.dirname(__file__), 'earth_texture.jpg')
    earth_texture = mpimg.imread(texture_path)
    if earth_texture.dtype == np.uint8:
        earth_texture = earth_texture.astype(np.float32) / 255.0

    # Create Earth sphere (crop poles a few degrees to avoid texture pinching caps)
    pole_crop_deg = 6.0
    vmin = np.radians(pole_crop_deg)
    vmax = np.pi - np.radians(pole_crop_deg)
    u, v = np.mgrid[0:2*np.pi:300j, vmin:vmax:150j]
    x0 = np.cos(u) * np.sin(v)
    y0 = np.sin(u) * np.sin(v)
    z0 = np.cos(v)

    # Earth's rotation angle: ALWAYS rotate, regardless of coordinate system
    # One full rotation takes EARTH_ROT_FRAMES frames (visual speed control)
    spin_angle = (360.0 / max(1, EARTH_ROT_FRAMES)) * frame  # degrees per frame
    theta_spin = np.radians(spin_angle)
    # Rotation matrix around Z axis (spin about Z)
    Rz = np.array([
        [np.cos(theta_spin), -np.sin(theta_spin), 0],
        [np.sin(theta_spin),  np.cos(theta_spin), 0],
        [0,                   0,                  1]
    ])
    # Apply Earth's spin to sphere coordinates
    x_spin = Rz[0, 0]*x0 + Rz[0, 1]*y0
    y_spin = Rz[1, 0]*x0 + Rz[1, 1]*y0
    z_spin = z0

    # Ensure the sphere is centered at the origin and has desired radius
    earth_radius = 1.0
    x_spin *= earth_radius
    y_spin *= earth_radius
    z_spin *= earth_radius

    # Rotation: align [0, 0, 1] with dipole_dir
    def rotation_matrix_from_vectors(vec1, vec2):
        a, b = vec1 / np.linalg.norm(vec1), vec2 / np.linalg.norm(vec2)
        v = np.cross(a, b)
        c = np.dot(a, b)
        s = np.linalg.norm(v)
        kmat = np.array([[0, -v[2], v[1]],
                         [v[2], 0, -v[0]],
                         [-v[1], v[0], 0]])
        return np.eye(3) + kmat + kmat @ kmat * ((1 - c) / (s ** 2 + 1e-10))

    R = rotation_matrix_from_vectors(np.array([0, 0, 1]), dipole_dir)
    x_rot = R[0, 0]*x_spin + R[0, 1]*y_spin + R[0, 2]*z_spin
    y_rot = R[1, 0]*x_spin + R[1, 1]*y_spin + R[1, 2]*z_spin
    z_rot = R[2, 0]*x_spin + R[2, 1]*y_spin + R[2, 2]*z_spin
    # Earth remains centered at the origin: no translation after rotation!

    img_x = (u / (2 * np.pi) * earth_texture.shape[1]).astype(int)
    img_y = (v / np.pi * earth_texture.shape[0]).astype(int)
    facecolors = earth_texture[img_y % earth_texture.shape[0], img_x % earth_texture.shape[1], :3]
    ax.plot_surface(x_rot, y_rot, z_rot, facecolors=facecolors,
                    rstride=1, cstride=1, antialiased=False, shade=False,
                    alpha=0.5, zorder=0)
    draw_equatorial_plane(ax, frame)
    # Optional: draw tiny circular caps to visually close the poles (match edge color to nearby texture)
    try:
        cap_radius = 0.995 * earth_radius * np.sin(vmin)  # small ring just below the crop
        # North cap center at (0,0,+cos(vmin)) and South at (0,0,-cos(vmin))
        theta = np.linspace(0, 2*np.pi, 120)
        xn = cap_radius * np.cos(theta)
        yn = cap_radius * np.sin(theta)
        zn = np.full_like(theta, earth_radius * np.cos(vmin))
        xs = cap_radius * np.cos(theta)
        ys = cap_radius * np.sin(theta)
        zs = np.full_like(theta, -earth_radius * np.cos(vmin))
        ax.plot(xn, yn, zn, color='black', linewidth=0.5, alpha=0.6)
        ax.plot(xs, ys, zs, color='black', linewidth=0.5, alpha=0.6)
    except Exception:
        pass
    # Suppress axis ticks and panes for a cleaner look
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.set_edgecolor('none')
    ax.yaxis.pane.set_edgecolor('none')
    ax.zaxis.pane.set_edgecolor('none')
    # Reduce gridlines
    ax.grid(False)


def update(frame):
    global arase_orbit_transformed, arase_interp
    # Get Kp for this frame and set maginput
    kp_now = float(kp_df.iloc[frame]['kp'])
    if USE_FAKE_KP:
        kp_now = float(FAKE_KP_VALUE)
    # Update timeline marker/line to current frame
    import matplotlib.dates as mdates
    curr_num = mdates.date2num(times[frame].to_pydatetime())
    vline_kp.set_xdata([curr_num, curr_num])
    progress_bar(frame + 1, len(kp_df), prefix="Rendering")

    # --- Debug: per-frame basics and sample seed transform (first frame only) ---
    t = times[frame]
    if frame == 0 and (not DEBUG_ONCE["frame0"]):
        dbg(f"[frame0] t={t} | Kp_used={kp_now:.2f} (override={USE_FAKE_KP})")
        try:
            sample_idx = 0
            gsm_seed_sample = seeds_gsm_static[sample_idx]
            pt_out = transform_fixed(np.array([gsm_seed_sample]), "GSM", output_system)[0]
            dbg(f"[frame0] sample seed GSM={gsm_seed_sample} → {output_system}={pt_out}")
        except Exception as e:
            dbg(f"[frame0] sample seed transform failed: {e}")
        DEBUG_ONCE["frame0"] = True
    # ax.text2D(0.05, 0.92, f"Kp Index: {kp_now:.2f}", transform=ax.transAxes, fontsize=10,
    #           color='yellow', bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.3'))
    maginput = {'Kp': kp_now * 10}  # IRBEM expects Kp × 10
    draw_static_elements(ax, frame, azim_angle=0)
    # Update the mini orientation triad inset
    draw_orientation_hud(fig, times[frame])
    # Per-frame conversion for tracing and markers
    t = times[frame]
    # Use static (Sun-fixed) GSM seeds for tracing and preview
    seeds_gsm = seeds_gsm_static

    # --- Plot ARASE Orbit ---
    if SHOW_ARASE and (arase_data is not None):
        if arase_orbit_transformed is None:
            try:
                # Source frame for ARASE: pickle/CSV are GEO; TLE branch above returns GEI-like but we standardize to GEO here
                sys_in_frame = "GEO"
                # Build per-frame times as timezone-aware python datetimes for Coords
                times_utc = pd.to_datetime(times).tz_convert('UTC')
                arase_times_list = [np.datetime64(ti, 's').astype('O') for ti in times_utc]
                arase_geo = arase_interp[["x","y","z"]].values.astype(float)
                # Transform once to output_system and cache
                arase_orbit_transformed = coord.transform(
                    arase_times_list,
                    arase_geo,
                    sys_in_frame,
                    output_system
                )
            except Exception as e:
                print("❌ Error during ARASE coordinate transform:", e)
                arase_orbit_transformed = np.full((len(times), 3), np.nan)
            if VERBOSE:
                print("✅ ARASE transformed (first 5):", arase_orbit_transformed[:5])

        # Draw a fading tail ending at the current frame (GFZ-like orbit feel)
        tail_len = 72  # last 72 frames (e.g., 72 hours if hourly)
        i0 = max(0, frame - tail_len)
        seg = arase_orbit_transformed[i0:frame+1]
        if seg.size:
            # Light smoothing and robust plotting that skips NaNs/gaps to avoid "jumping" segments
            seg = _smooth_rows(seg, k=5)
            _plot_tail_segments(ax, seg, color='white', linewidth=1.2, alpha=0.9, zorder=4)
        # Current position marker + label
        pos = arase_orbit_transformed[frame]
        if not np.isfinite(pos).all():
            # Skip drawing current point if transform failed for this frame
            return
        ax.scatter(pos[0], pos[1], pos[2], color='white', s=36, edgecolors='black', linewidths=0.5, zorder=6)
        ax.text(pos[0] + 0.22, pos[1] + 0.22, pos[2] + 0.22, 'ARASE', color='white', fontsize=7)
    
    # --- Show seed points transformed into output system ---
    # Use static (Sun-fixed) GSM seeds for coloring/preview, transformed at fixed time
    transformed_seeds = transform_fixed(seeds_gsm_static, "GSM", output_system)
    from matplotlib import cm

    # Optional: overlay debug seed markers
    if DEBUG_SEEDS:
        # Light overlay of seed points (colored by radius) to sanity-check geometry
        try:
            radii_dbg = np.linalg.norm(transformed_seeds, axis=1)
            norm_dbg = plt.Normalize(vmin=float(np.min(radii_dbg)), vmax=float(np.max(radii_dbg)))
            colors_dbg = cm.inferno(norm_dbg(radii_dbg))
            ax.scatter(transformed_seeds[:, 0], transformed_seeds[:, 1], transformed_seeds[:, 2],
                       color=colors_dbg, s=6, alpha=0.7, depthshade=False, zorder=5)
            dbg(f"[frame {frame}] plotted {transformed_seeds.shape[0]} seed markers (DEBUG_SEEDS)")
        except Exception as e:
            dbg(f"[seed debug] failed to scatter seeds: {e}")

    # Compute radial distance of each seed point from origin
    radii = np.linalg.norm(transformed_seeds, axis=1)
    norm = plt.Normalize(vmin=np.min(radii), vmax=np.max(radii))
    colors_map = cm.viridis(norm(radii))

    # ax.scatter(transformed_seeds[:, 0], transformed_seeds[:, 1], transformed_seeds[:, 2],
    #            color=colors_map, s=6, alpha=0.85)
    # Add labels to every 4th seed point to reduce clutter
    # for idx, (x, y, z) in enumerate(transformed_seeds):
    #     if idx % 4 == 0:
    #         ax.text(x + 0.1, y + 0.1, z + 0.1, f"S{idx}", fontsize=5, color='white')

    # (No longer highlight all traced seeds here; highlighting is done per traced seed below)
    t = times[frame]
    # Plot coordinate axes of the output coordinate system only
    def plot_single_system_axes():
        origin = np.zeros((1, 3))
        unit_vectors = np.eye(3) * 2.5  # Length of X, Y, Z arrows
        times_axes = [_to_py_utc(t)] * 3
        transformed = coord.transform(times_axes, unit_vectors, output_system, output_system)
        axis_colors = ['red', 'green', 'blue']
        axis_labels = ['X', 'Y', 'Z']
        for vec, color, label in zip(transformed, axis_colors, axis_labels):
            ax.quiver(0, 0, 0, vec[0], vec[1], vec[2], color=color, linewidth=1.5, arrow_length_ratio=0.1)
            ax.text(vec[0], vec[1], vec[2], f'{output_system}-{label}', color=color, fontsize=6)
    plot_single_system_axes()

    # Convert all seeds to GSM for tracing (already done at top-level)
    # Use more seeds for a richer GFZ-like bundle; thin lines keep it readable
    used_seed_indices = range(0, seeds_gsm.shape[0], 1)
    for idx in used_seed_indices:
        # Get the original GEO seed and GSM seed
        geo_seed = seeds_array[idx]
        gsm_seed = seeds_gsm[idx]
        trace_time = [_to_py_utc(t)]

        # For highlighting: transform the static GSM seed to output_system for plotting
        try:
            highlighted_point = transform_fixed(np.array([gsm_seed]), "GSM", output_system)[0]
            # ax.scatter(highlighted_point[0], highlighted_point[1], highlighted_point[2],
            #            color='deepskyblue', s=10, alpha=0.8, edgecolors='black',
            #            linewidths=0.6, marker='o', zorder=6)
        except Exception as e:
            if VERBOSE:
                print(f"⚠️ Failed to highlight seed point ({geo_seed[0]:.1f}, {geo_seed[1]:.1f}, {geo_seed[2]:.1f}): {e}")

        # Trace in GSM: use gsm_seed and sys_in="GSM" (pass pure numerics)
        if VERBOSE:
            print(f"TRACE seed GSM (plot frame): {gsm_seed}")
        try:
            t_py = pd.Timestamp(t).to_pydatetime()
            # Transform seed into the model's coordinate system expected by IRBEM
            seed_model = transform_fixed(np.array([gsm_seed]), "GSM", input_system)[0]
            if VERBOSE:
                print(f"      → seed in {input_system}: {seed_model}")
            out = trace_field_line_safe(model, t_py, seed_model, kp_now, R0=2.0)

            if out is None:
                raise RuntimeError("Empty field line returned (None)")
            # Normalize return to an (N,3) ndarray
            if isinstance(out, dict) and 'POSIT' in out:
                pos_gx = np.asarray(out['POSIT'], dtype=float)
            elif isinstance(out, list) and len(out) > 0 and isinstance(out[0], (np.ndarray, list, tuple)):
                pos_gx = np.asarray(out[0], dtype=float)
            elif isinstance(out, np.ndarray):
                pos_gx = np.asarray(out, dtype=float)
            else:
                raise RuntimeError(f"Unexpected trace return type: {type(out)}")

            if VERBOSE:
                print(f"FIELD LINE LENGTH: {pos_gx.shape[0]}")
            if pos_gx.shape[0] < 10:
                if VERBOSE:
                    print(f"⚠️ Skipped: too short from ({geo_seed[0]:.1f}, {geo_seed[1]:.1f}, {geo_seed[2]:.1f})")
                continue

            times_irbem = [t_py] * pos_gx.shape[0]

            # Many wrappers return GEO by default; try GEO→output first, then GSM→output
            try:
                pos_plot = coord.transform(times_irbem, pos_gx, "GEO", output_system)
            except Exception:
                pos_plot = coord.transform(times_irbem, pos_gx, "GSM", output_system)

            # Optional: keep only one hemisphere and truncate at z=0 in the chosen frame
            if SHOW_HEMISPHERE_ONLY:
                # Determine which source frame we just used for pos_plot (try GEO first, else GSM)
                src_used = "GEO"
                try:
                    _ = coord.transform(times_irbem, pos_gx[:1], "GEO", HEMISPHERE_FRAME)
                except Exception:
                    src_used = "GSM"
                clipped = _clip_fieldline_to_hemisphere(
                    pos_plot=pos_plot,
                    pos_src=pos_gx,
                    times_list=times_irbem,
                    src_frame=src_used,
                    hemi_frame=HEMISPHERE_FRAME,
                    hemi=HEMISPHERE,
                )
                if clipped is None:
                    continue
                x_, y_, z_ = clipped
            else:
                x_, y_, z_ = pos_plot[:, 0], pos_plot[:, 1], pos_plot[:, 2]

            # Color by L-shell (GFZ-style)
            L_idx = idx // _n_lon
            L_idx = int(np.clip(L_idx, 0, len(COLOR_BFIELD) - 1))
            # --- Debug: throttle trace prints ---
            if VERBOSE and idx % max(1, (_n_lon // 4)) == 0:
                dbg(f"trace OK: i={idx}, L={L_shells[idx // _n_lon]:.1f}, points={pos_plot.shape[0]}")
            ax.plot(x_, y_, z_, color=COLOR_BFIELD[L_idx], linewidth=0.6, alpha=0.35, zorder=6)
            # kp_now = kp_df.iloc[frame]['kp']  # Ensure kp_now is defined
            # ax.text(x_[len(x_)//2], y_[len(y_)//2], z_[len(z_)//2], f"Kp={kp_now:.1f}", fontsize=6, color='yellow', alpha=0.6)
        except Exception as e:
            if VERBOSE:
                print(f"Failed field line: {e}")
            continue

    # (Reference axes for rotational, dipole, and sunline have been removed as per instructions)

    # Overlay timestamp (UTC)
    ax.text2D(0.82, 0.92, t.strftime('%Y-%m-%d %H:%M UTC'),
              transform=ax.transAxes, fontsize=9, color='white',
              bbox=dict(facecolor='black', alpha=0.6, boxstyle='round,pad=0.3'))
    _kplabel = f"Kp Index: {kp_now:.2f}" + (" (override)" if USE_FAKE_KP else "")
    ax.text2D(0.82, 0.85, _kplabel,
              transform=ax.transAxes, fontsize=10,
              color='yellow', bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.3'))
    if frame == 0:
        ax.text2D(0.08, 0.28,
                  f"Window: {anim_start.strftime('%Y-%m-%d %H:%M')} → {anim_end.strftime('%Y-%m-%d %H:%M')} UTC",
                  transform=ax.transAxes, fontsize=8, color='white',
                  bbox=dict(facecolor='black', alpha=0.4, boxstyle='round,pad=0.2'))

    # --- Lightweight per-frame heartbeat (every 12 frames, if VERBOSE) ---
    if VERBOSE and (frame % 12 == 0):
        dbg(f"[frame {frame}] done. camera=({CAMERA_ELEV}°, {CAMERA_AZIM}°), zoom={CAM_ZOOM}")


def _get_orient_inset(fig):
    global _ORIENT_AX
    if _ORIENT_AX is not None and _ORIENT_AX.figure is fig:
        return _ORIENT_AX
    x, y, w, h = ORIENT_INSET_BOX
    _ORIENT_AX = fig.add_axes([x, y, w, h], projection='3d')
    _ORIENT_AX.set_facecolor('none')
    _ORIENT_AX.set_xticks([]); _ORIENT_AX.set_yticks([]); _ORIENT_AX.set_zticks([])
    try:
        for spine in _ORIENT_AX.spines.values():
            spine.set_visible(False)
    except Exception:
        pass
    _ORIENT_AX.patch.set_alpha(0.0)
    return _ORIENT_AX

def draw_orientation_hud(fig, frame_time):
    if not SHOW_ORIENTATION_HUD:
        return
    ax_inset = _get_orient_inset(fig)
    ax_inset.cla()
    ax_inset.set_facecolor('none')
    ax_inset.set_xlim([-1.0, 1.0]); ax_inset.set_ylim([-1.0, 1.0]); ax_inset.set_zlim([-1.0, 1.0])
    ax_inset.axis('off')

    # Match the main view so screen directions correspond (avoid X/Y looking swapped)
    try:
        ax_inset.view_init(elev=CAMERA_ELEV, azim=CAMERA_AZIM)
        ax_inset.set_box_aspect((1.0, 0.85, 0.65))  # same as main axes
    except Exception:
        pass

    colors = ['red', 'green', 'blue']
    labels = [f'{output_system}-X', f'{output_system}-Y', f'{output_system}-Z']
    vecs = np.eye(3)
    times_list = [_to_py_utc(frame_time)] * 3
    try:
        transformed = coord.transform(times_list, vecs, output_system, output_system)
    except Exception:
        transformed = vecs
    for i in range(3):
        v = transformed[i]
        n = np.linalg.norm(v)
        if n > 0:
            v = v / n
        ax_inset.quiver(0, 0, 0, v[0], v[1], v[2],
                        color=colors[i], linewidth=2.0, arrow_length_ratio=0.2)
        ax_inset.text(v[0]*1.1, v[1]*1.1, v[2]*1.1,
                      labels[i], color=colors[i], fontsize=7)

# --- Animate ---
anim = FuncAnimation(fig, update, frames=len(kp_df), interval=240)
suffix = "KPOVR" if USE_FAKE_KP else kp_source_info['model']
output_filename = f"{input_system}---{output_system}_{selected_model}_{suffix}.mp4"
video_path = outputs_dir / output_filename
print(f"💾 Saving animation to {video_path} ...")
anim.save(str(video_path), writer=FFMpegWriter(fps=3, bitrate=1800), dpi=100)
print(f"✅ Animation saved: {video_path}")
plt.show()