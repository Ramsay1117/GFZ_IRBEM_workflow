from IRBEM import MagFields
from datetime import datetime, timezone
import numpy as np

# ------------------------------------------------------------
# --- Simple IRBEM field-line cloud helper (standalone version) ---
# ------------------------------------------------------------
def build_fieldline_cloud_irbem(L_shells, flux_values, date=None):
    """
    Trace magnetic field lines using IRBEM for given L-shells and flux values.
    Returns X, Y, Z, and flux arrays in GSE coordinates.
    """
    if date is None:
        date = datetime(2025, 7, 12, 12, 0, tzinfo=timezone.utc)

    mf = MagFields(extMag="T89", kp=2.0)

    coords = []
    flux_out = []

    for L, flux in zip(L_shells, flux_values):
        seeding = {
            "x1": L,
            "x2": 0.0,
            "x3": 0.0,
            "dateTime": date,
            "coord_system": "GEO"
        }
        try:
            result = mf.trace_field_line(seeding)
            if result and "POSIT" in result:
                pos = np.array(result["POSIT"])
                coords.append(pos)
                flux_out.append(np.full(len(pos), flux))
        except Exception as e:
            print(f"[IRBEM trace fail @ L={L:.2f}]: {e}")

    coords = np.concatenate(coords, axis=0)
    flux_out = np.concatenate(flux_out, axis=0)
    return coords[:, 0], coords[:, 1], coords[:, 2], flux_out
# ------------------------------------------------------------
# --- Build fieldline cloud (mock donut, dipole, GFZ-style) ---
# ------------------------------------------------------------
import numpy as np
from scipy.interpolate import griddata

def build_fieldline_cloud_dipole(L_vals, flux_vals, grid_shape=(31,31,31)):
    """
    Generate a mock 3D flux cloud from L-shell values using a dipole approximation.
    This version mirrors into quadrants 5–8 to simulate the GFZ-style donut.

    Parameters:
        L_vals: np.array of L-shell values, shape=(N,)
        flux_vals: np.array of flux values, shape=(N,)
        grid_shape: Tuple of shape for 3D grid (nx, ny, nz)

    Returns:
        Xc, Yc, Zc: meshgrid of coordinates
        Fc: interpolated flux values on the grid
    """
    # Step 1: Create dummy seed points in 3D from L values (mock magnetic equator)
    N = len(L_vals)
    theta = np.linspace(0, 2*np.pi, N)
    x = L_vals * np.cos(theta)
    y = L_vals * np.sin(theta)
    z = L_vals * (np.sin(theta) ** 2)  # Add dipole curvature

    # Step 2: Mirror into quadrants 5–8 (negative x)
    all_x, all_y, all_z = [], [], []
    for sign_x in [-1]:
        for sign_y in [1, -1]:
            for sign_z in [1, -1]:
                all_x.append(sign_x * x)
                all_y.append(sign_y * y)
                all_z.append(sign_z * z)

    x_all = np.concatenate(all_x)
    y_all = np.concatenate(all_y)
    z_all = np.concatenate(all_z)
    f_all = np.tile(flux_vals, 4)

    # Step 3: Create target grid
    gx = np.linspace(-8, 0, grid_shape[0])
    gy = np.linspace(-8, 8, grid_shape[1])
    gz = np.linspace(-6, 6, grid_shape[2])
    Xc, Yc, Zc = np.meshgrid(gx, gy, gz, indexing='ij')

    # Step 4: Interpolate onto grid
    points = np.column_stack((x_all, y_all, z_all))
    Fc = griddata(points, f_all, (Xc, Yc, Zc), method='linear', fill_value=np.nan)

    return Xc, Yc, Zc, Fc
# Add pathlib import at top before any use of Path
from pathlib import Path
#
# ---- Visualization/Debug toggles ----
SUN_TOWARD_VIEWER = True        # Sun (+X) points toward the viewer
MASK_FACE = 'night'           # 'night' or 'day'
MASK_MODE = 'front_from_camera' # keep the hemisphere that faces the camera
NO_MIRROR = True              # True: do not mirror octants for IRBEM/dipole clouds (already a ring)
COLOR_MODE = 'flux'           # 'flux' (LogNorm on raw flux) or 'xdebug' (color by -X to visualize mask)
CMAP_NAME = 'turbo'             # MATLAB-like colormap


PERCENTILE_CMAP = (5.0, 99.9)  # tighter low-end cut, broader high end for visible gradients

# --- Output controls (headless save) ---
SAVE_ONLY = True                 # True => do not show; save PNG instead
OUTPUT_IMAGE = str(Path(__file__).parent / "radiation_belt.png")
OUTPUT_DPI = 300

# --- Plot progress & performance controls ---
PLOT_PROGRESS = True          # show incremental progress while plotting
MAX_POINTS_TO_PLOT = 2_000_000  # max points to plot; higher => more points, slower
PROGRESS_CHUNKS = 100            # smoother progress updates
PAUSE_SECONDS = 0.0005         # UI refresh pause per chunk

# --- Field-line rendering (GFZ-like) ---
FIELDLINE_RENDER = True       # True => build cloud by tracing dipole field lines (follows GFZ look)
LAMBDA_MAX_DEG   = 78         # latitude extent along field line (0=equator) — higher opens the torus
N_LAMBDA         = 121         # samples along each field line (radial streaks)
PHI_SPAN_DEG     = 180       # half-span set to 180 => full 360° sweep (no seam gap)
N_PHI            = 181        # azimuthal samples for a smooth ring
TILT_ELEV_DEG    = 12          # small downward tilt of camera like
# NEW hard caps (to avoid OOM)
MAX_FIELDLINE_POINTS = 8_000_000   # absolute upper bound for generated points
MAX_FIELDLINES       = 400         # maximum L “lines” we’ll render per frame

import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless rendering for server / batch use
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from IRBEM import MagFields, Coords
from scipy.interpolate import griddata
from datetime import datetime
from matplotlib import cm as mcm    
from matplotlib.colors import LogNorm

# --- Camera/Sun helpers (GFZ-style) ---
import math as _math

def _deg2rad(d):
    return d * _math.pi / 180.0

def view_direction_from_angles(elev_deg, azim_deg):
    """Approximate camera look vector (from camera toward origin) for mpl 3D."""
    el = _deg2rad(elev_deg)
    az = _deg2rad(azim_deg)
    cx, sx = _math.cos(el), _math.sin(el)
    ca, sa = _math.cos(az), _math.sin(az)
    # vector from camera to origin in axes coordinates
    vx = -cx * ca
    vy = -cx * sa
    vz = -sx
    n = (vx*vx + vy*vy + vz*vz) ** 0.5 or 1.0
    return (vx/n, vy/n, vz/n)

# Default GFZ-like camera and placeholder Sun vector

CAM_ELEV = 18
CAM_AZIM = 35
SUN_VEC = None

# --- Helper: initialize SUN_VEC from camera angles if not set ---
def _init_sun_vec_from_defaults():
    """Initialize SUN_VEC from the current CAM_ELEV/CAM_AZIM if it is None."""
    global SUN_VEC
    if SUN_VEC is None:
        vx, vy, vz = view_direction_from_angles(CAM_ELEV, CAM_AZIM)
        sv = np.array([vx, vy, vz], float)
        n = np.linalg.norm(sv) or 1.0
        sv /= n
        if not SUN_TOWARD_VIEWER:
            sv *= -1.0
        SUN_VEC = sv

# Initialize SUN_VEC once at import so early code (before set_view) has a valid vector
_init_sun_vec_from_defaults()

# --- Simple camera preset + hemisphere mask that stay in sync ---
VIEWS = {
    "gfz":  (22, 235),   # oblique like the reference GFZ image
    "front": (10, 180),  # looking from +X toward origin
    "side":  (10, 270),
    "top":   (80, 230),
    "gfz_poster": (25, 305),  # oblique, Sun line leftward (matches reference poster)
    "gfz_side": (25, -90),   # GFZ-style side-on night-side view (Sun at left)
    "gfz_front_oblique": (20, 185),   # NEW: +X toward cam, small oblique
}

# How to gate points: 'night_from_sun' (physical night) or 'front_from_camera' (what you see)

def set_view(ax, name="gfz", *, sun_toward=True, elev=None, azim=None):
    """Set camera and update SUN_VEC so arrow + hemisphere masks stay correct."""
    global SUN_VEC
    if elev is None or azim is None:
        elev, azim = VIEWS.get(name, VIEWS["gfz"])
    ax.view_init(elev=elev, azim=azim)
    vx, vy, vz = view_direction_from_angles(elev, azim)
    # If sun_toward=True, Sun points toward the viewer (along the look vector).
    SUN_VEC = np.array([vx, vy, vz], float)
    SUN_VEC /= (np.linalg.norm(SUN_VEC) or 1.0)
    if not sun_toward:
        SUN_VEC *= -1.0
    return elev, azim

def hemisphere_keep_mask(X, Y, Z):
    """Boolean mask for the chosen hemisphere policy. Robust if SUN_VEC is None."""
    sv = globals().get("SUN_VEC", None)
    if sv is None:
        # Derive from default camera if not yet set
        vx, vy, vz = view_direction_from_angles(CAM_ELEV, CAM_AZIM)
        sv = np.array([vx, vy, vz], float)
        n = np.linalg.norm(sv) or 1.0
        sv /= n
        if not SUN_TOWARD_VIEWER:
            sv *= -1.0
        # Store back so later calls reuse it
        globals()["SUN_VEC"] = sv
    else:
        sv = np.asarray(sv, dtype=float)
        n = np.linalg.norm(sv) or 1.0
        sv = sv / n
    dot = X*sv[0] + Y*sv[1] + Z*sv[2]
    if MASK_MODE == "night_from_sun":
        return dot < 0.0     # opposite the Sun => night side
    elif MASK_MODE == "front_from_camera":
        return dot > 0.0     # facing the camera
    else:
        return np.ones_like(X, dtype=bool)

# ------------------------------------------------------------
# --- Helper: save figure to PNG with a terminal progress bar ---
# ------------------------------------------------------------
def savefig_with_progress(fig, filename, dpi=150):
    """
    Save a PNG with progress message.
    Uses fig.savefig() (supported) instead of fig.canvas.print_png(...),
    which does not accept a dpi kwarg.
    """
    print(f"[save] Writing PNG to {filename} ...", end="", flush=True)
    try:
        fig.savefig(filename, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        print(" done.")
    except Exception as e:
        print(f"\n[save] Failed: {e}")
        raise

# ------------------------------------------------------------
# --- Earth sphere helper (build Xe, Ye, Ze, and facecolors C)
# ------------------------------------------------------------
def make_earth_sphere_rgba(sun_toward_viewer=True, texture_path="earth_texture.jpg",
                            radius=1.0, n_u=120, n_v=60):
    """
    Returns Xe, Ye, Ze, C suitable for plot_surface(..., facecolors=C).
    - sun_toward_viewer: if True, light comes from +X (toward viewer).
    - texture_path: optional jpg next to script; falls back to gray if missing.
    """
    import numpy as _np
    import os as _os
    from matplotlib import cm as _cm
    from matplotlib import colors as _mcolors
    try:
        from PIL import Image as _Image
    except Exception:
        _Image = None

    # Sphere
    u = _np.linspace(0, 2*_np.pi, n_u)
    v = _np.linspace(0, _np.pi, n_v)
    uu, vv = _np.meshgrid(u, v, indexing='xy')
    Xe = radius * _np.cos(uu) * _np.sin(vv)
    Ye = radius * _np.sin(uu) * _np.sin(vv)
    Ze = radius * _np.cos(vv)

    # Simple Lambertian shading relative to sun direction
    # Sun along +X (toward viewer) or -X (away)
    sun = _np.array([1.0 if sun_toward_viewer else -1.0, 0.0, 0.0])
    nrm = _np.stack([Xe, Ye, Ze], axis=-1)
    nrm_mag = _np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
    ndot = (nrm / nrm_mag) @ sun
    shade = _np.clip(0.25 + 0.75*ndot, 0.0, 1.0)

    # Try to load texture; otherwise a neutral bluish tone
    C = _np.zeros((*Xe.shape, 4), dtype=float)
    if _Image is not None and _os.path.exists(texture_path):
        try:
            img = _Image.open(texture_path).convert("RGB")
            tex = _np.asarray(img).astype(float) / 255.0  # (H,W,3)
            # UV mapping: u in [0,2pi) -> x across W, v in [0,pi] -> y across H
            H, W, _ = tex.shape
            x_idx = (uu / (2*_np.pi) * (W-1)).astype(int)
            y_idx = (vv / _np.pi      * (H-1)).astype(int)
            base_rgb = tex[y_idx, x_idx, :]  # (n_v, n_u, 3)
            base_rgb = _np.clip(base_rgb * shade[..., None], 0.0, 1.0)
            C[..., :3] = base_rgb
            C[..., 3]  = 1.0
        except Exception:
            base_rgb = _np.clip(_np.dstack([0.3*shade, 0.5*shade, 0.8*shade]), 0.0, 1.0)
            C[..., :3] = base_rgb
            C[..., 3]  = 1.0
    else:
        base_rgb = _np.clip(_np.dstack([0.3*shade, 0.5*shade, 0.8*shade]), 0.0, 1.0)
        C[..., :3] = base_rgb
        C[..., 3]  = 1.0

    # Hard clip to [0,1] to avoid RGBA errors
    C = _np.clip(C, 0.0, 1.0)
    return Xe, Ye, Ze, C

# ------------------------------------------------------------
# --- File paths (adjust if needed) ---
# ------------------------------------------------------------
base_path = Path("/Users/ramsay/IRBEM/python")
arase_path = base_path / "IRBEM"

# Model (MAGED) July 2025
model_alpha_energy_file = base_path / "primary_MAGED_20250701to20250731_alpha_and_energy_n4_4_T89_ver4.pickle"
model_flux_file         = base_path / "primary_MAGED_20250701to20250731_flux_ver4.pickle"
model_lstar_file        = base_path / "primary_MAGED_20250701to20250731_lstar_n4_4_T89_ver4.pickle"
model_psd_file          = base_path / "primary_MAGED_20250701to20250731_psd_ver4.pickle"

# Satellite (ARASE) July 2025
sat_alpha_energy_file   = arase_path / "arase_XEP_20250701to20250731_alpha_and_energy_n4_4_T89_ver4.pickle"
sat_flux_file           = arase_path / "arase_XEP_20250701to20250731_flux_ver4.pickle"
sat_psd_file            = arase_path / "arase_XEP_20250701to20250731_psd_ver4.pickle"
sat_lstar_file          = arase_path / "arase_XEP_20250701to20250731_lstar_n4_4_T89_ver4.pickle"

# ------------------------------------------------------------
# --- Helpers ---
# ------------------------------------------------------------
def load_pickle(file_path):
    with open(file_path, "rb") as f:
        return pickle.load(f)

# ------------------------------------------------------------
# --- Load Model Data ---
# ------------------------------------------------------------
model_alpha_energy = load_pickle(model_alpha_energy_file)   # contains 'energy', 'alpha'
model_flux         = load_pickle(model_flux_file)           # flux values
model_lstar        = load_pickle(model_lstar_file)          # L* values
model_psd          = load_pickle(model_psd_file)            # PSD values
model_flux_arr_cache = None  # will hold ndarray of Flux later

# ------------------------------------------------------------
# --- Load Satellite Data ---
# ------------------------------------------------------------
sat_alpha_energy   = load_pickle(sat_alpha_energy_file)
sat_flux           = load_pickle(sat_flux_file)
sat_psd            = load_pickle(sat_psd_file)
sat_lstar          = load_pickle(sat_lstar_file)

# ------------------------------------------------------------
# --- Build forecast_data like MATLAB's struct ---
# ------------------------------------------------------------
forecast_data = {
    "simulation": {
        "time": model_flux['time'],    # or model_psd['time']
        "PSD": model_psd['PSD']        # or use 'flux'
    },
    "model": {
        "lstar": model_lstar['Lstar'],
        "energy": model_alpha_energy['energy_channels'],     # energy grid
        "alpha": model_alpha_energy['alpha_eq_model'],       # or 'alpha_local' depending on need
    },
    "maginput": model_flux.get('maginput', None),  # from model pickle, may be missing
    "metadata": {
        "psd": model_psd.get('metadata', None),
        "flux": model_flux.get('metadata', None),
    }
}

# ------------------------------------------------------------
# --- Python port of get_model_flux_for_satellite ---
# ------------------------------------------------------------
def get_model_flux_for_satellite(sat, forecast_data, target_energy, target_pa, kext, num_cpu):
    """
    Simplified Python version of GFZ get_model_flux_for_satellite.
    Interpolates model PSD to satellite's L* at given energy and pitch.
    """
    model_times   = np.array(forecast_data["simulation"]["time"])
    model_psd     = np.array(forecast_data["simulation"]["PSD"])
    model_lstar   = np.array(forecast_data["model"]["lstar"])
    model_energy  = np.array(forecast_data["model"]["energy"])
    # Handle alpha shape to always get 1D array of pitch angles
    raw_alpha = np.array(forecast_data["model"]["alpha"])
    # If alpha is time x pa, take the first time step
    if raw_alpha.ndim > 1:
        model_alpha = raw_alpha[0, :]
    else:
        model_alpha = raw_alpha
    model_maginput = forecast_data["maginput"]

    # Align grids to PSD dimensions
    n_t, n_pa_psd, n_e_psd = model_psd.shape

    # Pull metadata (if available) to get canonical grids
    psd_meta = (forecast_data.get("metadata", {}) or {}).get("psd") or {}

    # ---- Build a 1D energy grid aligned to PSD's energy axis ----
    cand_energy = []
    if isinstance(psd_meta, dict):
        for key in ("energy_channels", "energy", "energies"):
            v = psd_meta.get(key, None)
            if v is not None:
                cand_energy.append(np.array(v))
    cand_energy.append(np.array(model_energy))  # fallback to model struct

    model_energy_1d = None
    for v in cand_energy:
        if v is None:
            continue
        arr = np.array(v)
        if arr.ndim == 1 and arr.size >= n_e_psd:
            model_energy_1d = arr[:n_e_psd]
            break
        if arr.ndim == 2 and arr.shape[1] >= n_e_psd:
            model_energy_1d = arr[0, :n_e_psd]
            break
    if model_energy_1d is None:
        model_energy_1d = np.linspace(0.1, 3.0, n_e_psd)  # last-resort placeholder

    # ---- Build a 1D alpha (pitch-angle) grid aligned to PSD's PA axis ----
    cand_alpha = []
    if isinstance(psd_meta, dict):
        for key in ("alpha_eq_model", "alpha_local", "pitch_angles", "pa"):
            v = psd_meta.get(key, None)
            if v is not None:
                cand_alpha.append(np.array(v))
    cand_alpha.append(raw_alpha)  # fallback to model struct

    model_alpha_1d = None
    for v in cand_alpha:
        if v is None:
            continue
        arr = np.array(v)
        if arr.ndim == 1 and arr.size >= n_pa_psd:
            model_alpha_1d = arr[:n_pa_psd]
            break
        if arr.ndim == 2 and arr.shape[1] >= n_pa_psd:
            model_alpha_1d = arr[0, :n_pa_psd]
            break
    if model_alpha_1d is None:
        model_alpha_1d = np.linspace(5.0, 85.0, n_pa_psd)  # last-resort placeholder

    # --- Normalize units for PA (degrees) and Energy (keV) before bin selection ---
    # Convert pitch angles from radians to degrees if needed
    if np.max(model_alpha_1d) <= (np.pi + 1e-6):
        model_alpha_1d = model_alpha_1d * 180.0 / np.pi

    # Convert energies to keV if grid looks like MeV (<50)
    E_grid_keV = np.array(model_energy_1d, dtype=float)
    if np.nanmax(E_grid_keV) < 50.0:  # likely MeV
        E_grid_keV = E_grid_keV * 1000.0

    # Ensure target energy is in keV
    target_energy_keV = float(target_energy)

    # Debug prints after alignment and normalization
    print("PSD shape (time, nPA, nE):", model_psd.shape)
    print("Aligned energy grid (keV, nE):", E_grid_keV.shape, E_grid_keV[:min(5, E_grid_keV.size)])
    print("Aligned alpha grid (deg, nPA):", model_alpha_1d.shape, model_alpha_1d[:min(5, model_alpha_1d.size)])

    # --- Find closest energy and PA indices on aligned grids (normalized units) ---
    pa_idx = int(np.argmin(np.abs(model_alpha_1d - float(target_pa))))
    e_idx  = int(np.argmin(np.abs(E_grid_keV - target_energy_keV)))
    e_idx = int(np.clip(e_idx, 0, n_e_psd - 1))
    pa_idx = int(np.clip(pa_idx, 0, n_pa_psd - 1))

    # Extract PSD time series at that energy & PA
    sat_value = model_psd[:, pa_idx, e_idx]
    sat_Lstar = model_lstar  # already time-indexed

    # For demo, fake Lm and position (IRBEM orbit code would be used here)
    sat_Lm = sat_Lstar
    sat_position = np.zeros((len(model_times), 3))

    return model_times, sat_Lm, sat_Lstar, sat_value, model_maginput, sat_position

# ------------------------------------------------------------
# --- Python port of interpolate_1dflux_to_3dflux ---
# ------------------------------------------------------------
def interpolate_1dflux_to_3dflux(L, flux, range_flux=(-0.5, 3.5),
                                 xyz_res=(1,1,1), xyz_range=((-15,15),(-15,15),(-15,15)),
                                 sph_res=(0.5,5,5), log_scale=True):
    """
    Interpolates 1D L and flux into 3D Cartesian grid (Python version of GFZ MATLAB).
    """
    # --- Coerce L and flux to 1D arrays with matching length ---
    L = np.asarray(L).squeeze()
    flux = np.asarray(flux).squeeze()
    if L.ndim != 1:
        L = L.reshape(-1)
    if flux.ndim != 1:
        flux = flux.reshape(-1)
    if L.size != flux.size:
        n = min(L.size, flux.size)
        if L.size != flux.size:
            print(f"[warn] L and flux lengths differ (L={L.size}, flux={flux.size}). Truncating both to {n}.")
        L = L[:n]
        flux = flux[:n]

    xvect = np.arange(xyz_range[0][0], xyz_range[0][1]+xyz_res[0], xyz_res[0])
    yvect = np.arange(xyz_range[1][0], xyz_range[1][1]+xyz_res[1], xyz_res[1])
    zvect = np.arange(xyz_range[2][0], xyz_range[2][1]+xyz_res[2], xyz_res[2])

    lambda_vals = np.radians(np.arange(0,91))

    flux = np.array(flux, dtype=float)
    flux[flux <= 0] = np.nan

    # Optionally transform to log10 like the MATLAB path; otherwise keep raw for LogNorm
    if log_scale:
        flux_plot = np.log10(flux)
        # Clip only if we're using log scale here
        flux_plot = np.clip(flux_plot, range_flux[0], range_flux[1])
    else:
        flux_plot = flux  # raw flux for LogNorm downstream

    L2d, lam2d = np.meshgrid(L, lambda_vals)
    R = L2d * np.cos(lam2d)**2
    xc = R * np.cos(lam2d)
    yc = R * np.sin(lam2d)

    flux2d = np.tile(flux_plot, (len(lambda_vals), 1))

    Rnew = np.arange(0, max(xyz_range[0][1], xyz_range[1][1], xyz_range[2][1])+sph_res[0], sph_res[0])
    theta = np.radians(np.arange(0,91,sph_res[1]))
    phi   = np.radians(np.arange(0,91,sph_res[2]))

    lR, ltheta, lphi = len(Rnew), len(theta), len(phi)
    r3d = np.zeros((lR,ltheta,lphi))
    theta3d = np.zeros_like(r3d)
    phi3d = np.zeros_like(r3d)

    for iphi in range(lphi):
        phi3d[:,:,iphi] = phi[iphi]
    for itheta in range(ltheta):
        theta3d[:,itheta,:] = theta[itheta]
    for ir in range(lR):
        r3d[ir,:,:] = Rnew[ir]

    # Create meshgrid first to avoid broadcasting issues
    R_grid, theta_grid = np.meshgrid(Rnew, theta, indexing='ij')
    nX = R_grid * np.cos(theta_grid)
    nZ = R_grid * np.sin(theta_grid)

    # Remove NaN/Inf from points and values before griddata (required by cKDTree)
    x_flat = xc.ravel()
    y_flat = yc.ravel()
    v_flat = flux2d.ravel()
    mask2d = np.isfinite(x_flat) & np.isfinite(y_flat) & np.isfinite(v_flat)
    if not np.any(mask2d):
        raise ValueError("No finite samples available for 2D interpolation (xc,yc,flux2d)")

    newflux2d = griddata(
        (x_flat[mask2d], y_flat[mask2d]),
        v_flat[mask2d],
        (nX.flatten(), nZ.flatten()),
        method='nearest'
    )
    newflux2d = newflux2d.reshape(lR, ltheta)

    # Build full 3D spherical grids and convert to Cartesian for interpolation
    # Shapes: (lR, ltheta, lphi)
    # r3d, theta3d, phi3d already defined above
    x3 = r3d * np.cos(theta3d) * np.cos(phi3d)
    y3 = r3d * np.cos(theta3d) * np.sin(phi3d)
    z3 = r3d * np.sin(theta3d)

    # Repeat newflux2d along phi to get 3D values matching (lR, ltheta, lphi)
    newflux3d = np.repeat(newflux2d[:, :, np.newaxis], lphi, axis=2)

    # Target Cartesian grid
    gridx, gridy, gridz = np.meshgrid(xvect, yvect, zvect, indexing='ij')

    # Remove NaN/Inf before 3D interpolation as well
    x3f = x3.ravel(); y3f = y3.ravel(); z3f = z3.ravel(); v3f = newflux3d.ravel()
    mask3d = np.isfinite(x3f) & np.isfinite(y3f) & np.isfinite(z3f) & np.isfinite(v3f)
    if not np.any(mask3d):
        raise ValueError("No finite samples available for 3D interpolation (x3,y3,z3,newflux3d)")

    fluxmesh3d = griddata(
        (x3f[mask3d], y3f[mask3d], z3f[mask3d]),
        v3f[mask3d],
        (gridx, gridy, gridz),
        method='nearest'
    )

    return fluxmesh3d, gridx, gridy, gridz, xvect, yvect, zvect

# ------------------------------------------------------------
# --- Run Example ---
# ------------------------------------------------------------
target_energy = 1000  # keV
target_pa     = 90    # degrees
kext          = 'T89'
num_cpu       = 4

sat_t, sat_Lm, sat_Lstar, sat_value, sat_maginput, sat_position = get_model_flux_for_satellite(
    sat="ARASE",
    forecast_data=forecast_data,
    target_energy=target_energy,
    target_pa=target_pa,
    kext=kext,
    num_cpu=num_cpu
)

# --- Build consistent L(t,pa,e) and PSD(t,pa,e) slices like GFZ ---
# Recreate aligned 1D grids (same logic as inside get_model_flux_for_satellite)
psd_meta = (forecast_data.get("metadata", {}) or {}).get("psd") or {}
model_psd_arr = np.array(forecast_data['simulation']['PSD'])
nt, npa_psd, ne_psd = model_psd_arr.shape

# Load the model Flux array (time, nPA, nE) for donut visualization (GFZ uses Flux, not PSD)
try:
    model_flux_arr = np.array(model_flux['Flux'])
except Exception:
    # Fallback if model_flux is not directly accessible here
    model_flux_arr = None

# Energy 1D aligned to PSD axis
cand_E = []
if isinstance(psd_meta, dict):
    for key in ("energy_channels", "energy", "energies"):
        v = psd_meta.get(key, None)
        if v is not None:
            cand_E.append(np.array(v))
cand_E.append(np.array(forecast_data['model']['energy']))
E1d = None
for v in cand_E:
    if v is None: continue
    a = np.array(v)
    if a.ndim == 1 and a.size >= ne_psd:
        E1d = a[:ne_psd]; break
    if a.ndim == 2 and a.shape[1] >= ne_psd:
        E1d = a[0,:ne_psd]; break
if E1d is None:
    E1d = np.linspace(0.1, 3.0, ne_psd)

raw_alpha = np.array(forecast_data['model']['alpha'])
cand_A = []
if isinstance(psd_meta, dict):
    for key in ("alpha_eq_model", "alpha_local", "pitch_angles", "pa"):
        v = psd_meta.get(key, None)
        if v is not None:
            cand_A.append(np.array(v))
cand_A.append(raw_alpha)
A1d = None
for v in cand_A:
    if v is None: continue
    a = np.array(v)
    if a.ndim == 1 and a.size >= npa_psd:
        A1d = a[:npa_psd]; break
    if a.ndim == 2 and a.shape[1] >= npa_psd:
        A1d = a[0,:npa_psd]; break
if A1d is None:
    A1d = np.linspace(5.0, 85.0, npa_psd)

# Insert detection and conversion of radians to degrees if max <= pi
if np.max(A1d) <= np.pi:
    A1d = A1d * 180.0 / np.pi

# --- PA interpolation to synthesize 90° if needed ---
alpha_grid = A1d
PSD = model_psd_arr
if np.nanmax(alpha_grid) < 89:
    # Interpolate to synthesize 90° pitch angle
    from scipy.interpolate import interp1d
    target_pa = 90.0
    f_interp = interp1d(alpha_grid, PSD, axis=1, bounds_error=False, fill_value="extrapolate")
    PSD_90 = f_interp(target_pa)
    # Optionally append to PSD and alpha_grid
    alpha_grid = np.append(alpha_grid, target_pa)
    PSD = np.concatenate((PSD, PSD_90[:, np.newaxis, :]), axis=1)
    print(f"[interp] Added synthetic 90° PA; new alpha grid: {alpha_grid}")
    # Update variables for downstream selection
    A1d = alpha_grid
    model_psd_arr = PSD
    npa_psd = A1d.size

# Normalize energies to keV for selection
E1d_keV = np.array(E1d, dtype=float)
if np.nanmax(E1d_keV) < 50.0:  # likely MeV
    E1d_keV = E1d_keV * 1000.0

#
# ------------------ PA/E bin selection with PA interpolation ------------------
# Energy index on normalized keV grid (nearest-bin)
e_idx  = int(np.clip(np.argmin(np.abs(E1d_keV - float(target_energy))), 0, ne_psd-1))

# Pitch-angle interpolation setup on A1d (degrees)
pa_target = float(target_pa)
A = np.asarray(A1d).astype(float)
# Ensure A is strictly increasing for search (assumed by GFZ products)
sort_idx = np.argsort(A)
A_sorted = A[sort_idx]

# Find bracketing indices for pa_target
if pa_target <= A_sorted[0]:
    i0 = i1 = 0
    w = 0.0
elif pa_target >= A_sorted[-1]:
    i0 = i1 = len(A_sorted) - 1
    w = 0.0
else:
    # i1 is first index where A_sorted[i1] >= pa_target
    i1 = int(np.searchsorted(A_sorted, pa_target))
    i0 = i1 - 1
    a0 = A_sorted[i0]; a1 = A_sorted[i1]
    # linear weight toward upper bin
    w = (pa_target - a0) / max(a1 - a0, 1e-9)

# Map back to original PA order
i0 = int(sort_idx[i0])
i1 = int(sort_idx[i1])

# Pretty print chosen energy and PA bracket
E_sel_keV = float(E1d_keV[e_idx])
E_sel_MeV = E_sel_keV / 1000.0
print(f"Energy bin -> index {e_idx} (~{E_sel_keV:.1f} keV / {E_sel_MeV:.3f} MeV)")
if i0 == i1:
    print(f"PA uses edge bin index {i0} (~{A1d[i0]:.2f} deg); target {pa_target:.2f} deg outside/at grid edge.")
else:
    print(f"PA interpolating between indices {i0} (~{A1d[i0]:.2f} deg) and {i1} (~{A1d[i1]:.2f} deg) with weight w={w:.3f} toward upper bin.")

# ------------------ Build time-series slices with PA interpolation ------------------
L_grid = np.array(forecast_data['model']['lstar'])  # expected (nt, nPA, nE) or compatible

# Helper to interpolate along PA dimension for an array shaped like PSD
def interp_pa_for_array(arr, i0, i1, w, e_idx, expect_layout):
    """
    Linearly interpolate along PA dimension for a given array aligned with PSD dims.
    expect_layout: one of 't,p,e', 't,e,p', 't,p', 't,e', 't'
    Returns a 1D array over time (length nt).
    """
    arr = np.asarray(arr)
    if expect_layout == 't,p,e' and arr.ndim == 3 and arr.shape[:3] == (nt, npa_psd, ne_psd):
        if i0 == i1:
            return arr[:, i0, e_idx]
        return (1.0 - w) * arr[:, i0, e_idx] + w * arr[:, i1, e_idx]
    if expect_layout == 't,e,p' and arr.ndim == 3 and arr.shape[:3] == (nt, ne_psd, npa_psd):
        if i0 == i1:
            return arr[:, e_idx, i0]
        return (1.0 - w) * arr[:, e_idx, i0] + w * arr[:, e_idx, i1]
    if expect_layout == 't,p' and arr.ndim == 2 and arr.shape == (nt, npa_psd):
        if i0 == i1:
            return arr[:, i0]
        return (1.0 - w) * arr[:, i0] + w * arr[:, i1]
    if expect_layout == 't,e' and arr.ndim == 2 and arr.shape == (nt, ne_psd):
        # No PA dimension present; fall back to nearest energy slice
        return arr[:, e_idx]
    if expect_layout == 't' and arr.ndim == 1 and arr.size == nt:
        return arr
    # Fallback: flatten and truncate to nt
    print("[warn] Unexpected array shape for PA interpolation; falling back to flatten/truncate.")
    return arr.reshape(-1)[:nt]

# Interpolate PSD along PA at chosen energy bin
PSD_slice = interp_pa_for_array(model_psd_arr, i0, i1, w, e_idx, 't,p,e')

import numpy as np
# Interpolate Flux along PA at chosen energy bin (preferred for donut)
if model_flux_arr is not None:
    FLUX_slice = interp_pa_for_array(model_flux_arr, i0, i1, w, e_idx, 't,p,e')
else:
    FLUX_slice = PSD_slice  # last resort: use PSD if Flux missing

# ------------------ Mask NaN/inf flux before plotting (GFZ-style) ------------------
# Masking is applied before any mirroring, interpolation, or plotting
flux = np.asarray(FLUX_slice)
nan_mask = ~np.isfinite(flux)
if np.any(nan_mask):
    print(f"[mask] Masking {np.sum(nan_mask)} NaN/inf flux points (out of {flux.size})")
flux = np.where(np.isfinite(flux), flux, np.nan)  # keep NaNs for masking

# Optional fill mode (set to True if you want smooth gradients)
FILL_MISSING = False
if FILL_MISSING:
    min_val = np.nanmin(flux)
    fill_val = min_val * 1e-6 if min_val > 0 else 1e-12
    flux = np.where(np.isnan(flux), fill_val, flux)

# If plotting uses a masked array, wrap:
flux = np.ma.masked_invalid(flux)
FLUX_slice = flux

# Interpolate L* similarly when possible; otherwise use nearest-available layout
if L_grid.ndim == 3:
    if L_grid.shape == (nt, npa_psd, ne_psd):
        L_slice = interp_pa_for_array(L_grid, i0, i1, w, e_idx, 't,p,e')
    elif L_grid.shape == (nt, ne_psd, npa_psd):
        L_slice = interp_pa_for_array(L_grid, i0, i1, w, e_idx, 't,e,p')
    else:
        print("[warn] Unexpected 3D L* shape; falling back to nearest energy, PA interpolation may be unavailable.")
        L_slice = L_grid.reshape(nt, -1)[:,0]
elif L_grid.ndim == 2:
    if L_grid.shape == (nt, npa_psd):
        L_slice = interp_pa_for_array(L_grid, i0, i1, w, e_idx, 't,p')
    elif L_grid.shape == (nt, ne_psd):
        L_slice = interp_pa_for_array(L_grid, i0, i1, w, e_idx, 't,e')
    else:
        print("[warn] Unexpected 2D L* shape; falling back to flatten/truncate.")
        L_slice = L_grid.reshape(-1)[:nt]
elif L_grid.ndim == 1 and L_grid.size == nt:
    L_slice = L_grid
else:
    print("[warn] Unexpected L* shape; falling back to first nt values after flatten.")
    L_slice = L_grid.reshape(-1)[:nt]
# -------------------------------------------------------------------------------

import numbers
try:
    times = np.array(forecast_data['simulation']['time'])

    # --- Use a time WINDOW around the target moment instead of a single sample ---
    target_dt = datetime(2025, 7, 15, 12, 0, 0)
    WINDOW_HOURS = 6  # keep ±6 h around target (GFZ-like richness)

    if times.size > 0 and isinstance(times.flat[0], datetime):
        # Boolean mask for window
        dt_diffs = np.abs(times - target_dt)
        window_mask = dt_diffs <= np.timedelta64(WINDOW_HOURS, 'h')

        # If window is empty (rare), fall back to nearest N samples
        if not np.any(window_mask):
            idx0 = int(np.argmin(dt_diffs))
            N = 256  # take a small band for structure
            lo = max(0, idx0 - N//2)
            hi = min(times.size, lo + N)
            window_mask = np.zeros_like(times, dtype=bool)
            window_mask[lo:hi] = True

        # Select windowed data and squeeze to 1D
        L_win    = np.atleast_1d(np.squeeze(np.asarray(L_slice)[window_mask]))
        FLUX_win = np.atleast_1d(np.squeeze(np.asarray(FLUX_slice)[window_mask]))

        # Guard: if still too few points, fall back to full series
        if L_win.size < 8 or FLUX_win.size < 8:
            print("[warn] Too few samples in window; using full series for 3D donut.")
            L_use, FLUX_use = np.asarray(L_slice), np.asarray(FLUX_slice)
        else:
            print(f"Using {L_win.size} samples within ±{WINDOW_HOURS} h around {target_dt} for 3D interpolation.")
            L_use, FLUX_use = L_win, FLUX_win

        flux_3d, gx, gy, gz, xv, yv, zv = interpolate_1dflux_to_3dflux(
            L=L_use,
            flux=FLUX_use,
            log_scale=False
        )
    else:
        # Times are not datetime; use full series
        flux_3d, gx, gy, gz, xv, yv, zv = interpolate_1dflux_to_3dflux(
            L=L_slice,
            flux=FLUX_slice,
            log_scale=False
        )
except Exception as e:
    print(f"[warn] Exception during time windowing: {e}")
    flux_3d, gx, gy, gz, xv, yv, zv = interpolate_1dflux_to_3dflux(
        L=L_slice,
        flux=FLUX_slice,
        log_scale=False
    )

print("✅ Model vs satellite comparison ready, 3D flux grid built.")
print(f"Satellite time samples: {len(sat_t)}, 3D grid shape: {flux_3d.shape}")

# --- Ensure L_use / FLUX_use exist for field-line rendering ---
# If the time-window branch above didn't define them, fall back to the full slices.
if 'L_use' not in locals() or 'FLUX_use' not in locals():
    L_use = np.asarray(L_slice).reshape(-1)
    FLUX_use = np.asarray(FLUX_slice).reshape(-1)

# Trim to common length and mask invalid/zero flux
n_common = min(L_use.size, FLUX_use.size)
L_use = np.asarray(L_use[:n_common], float)
FLUX_use = np.asarray(FLUX_use[:n_common], float)
valid = np.isfinite(L_use) & np.isfinite(FLUX_use) & (FLUX_use > 0)
L_use = L_use[valid]
FLUX_use = FLUX_use[valid]

# Decide whether to use field-line rendering (only if we have samples)
USE_FIELDLINE_RENDER = bool(FIELDLINE_RENDER and (L_use.size > 0))
if not USE_FIELDLINE_RENDER:
    print("[info] Falling back to gridded scatter (no valid L/flux samples for field-line cloud).")

################################################################
# === PyVista 3D visualization: GFZ-style donut (field-line rendering, flux cloud, Earth, Sun line) ===
################################################################

# --- PyVista imports and setup ---
import pyvista as pv
from scipy.ndimage import gaussian_filter

# --- Build cloud points for PyVista ---
if USE_FIELDLINE_RENDER:
    # Use field-line streaks (GFZ-like)
    L_arr = np.asarray(L_use).reshape(-1)
    F_arr = np.asarray(FLUX_use).reshape(-1)
    ok = np.isfinite(L_arr) & np.isfinite(F_arr) & (F_arr > 0)
    L_arr = L_arr[ok]
    F_arr = F_arr[ok]
    total_lines = len(L_arr)
    step_size = max(1, total_lines // 20)
    n_lam = int(max(11, N_LAMBDA))
    n_phi = int(max(31, N_PHI))
    xall = []; yall = []; zall = []; fall = []
    for i in range(0, total_lines, step_size):
        end_i = min(total_lines, i + step_size)
        L_chunk = L_arr[i:end_i]
        F_chunk = F_arr[i:end_i]
        try:
            Xc, Yc, Zc, Fc = build_fieldline_cloud_irbem(L_chunk, F_chunk)
            if Xc is None or Yc is None or Zc is None or Fc is None:
                Xc, Yc, Zc, Fc = np.array([]), np.array([]), np.array([]), np.array([])
        except Exception:
            # Fallback: use mock 3D flux cloud with mirroring into quadrants 5–8
            Xc, Yc, Zc, Fc = build_fieldline_cloud_dipole(L_chunk, F_chunk)
            if Xc is None or Yc is None or Zc is None or Fc is None:
                Xc, Yc, Zc, Fc = np.array([]), np.array([]), np.array([]), np.array([])
        # Only plot parts 5–8 (octants with x<0)
        # Mask: only keep points with x < 0
        keep_5_8 = (Xc < 0)
        Xc = Xc[keep_5_8]; Yc = Yc[keep_5_8]; Zc = Zc[keep_5_8]; Fc = Fc[keep_5_8]
        xall.append(Xc); yall.append(Yc); zall.append(Zc); fall.append(Fc)
    xplot = np.concatenate(xall) if xall else np.array([])
    yplot = np.concatenate(yall) if yall else np.array([])
    zplot = np.concatenate(zall) if zall else np.array([])
    fplot = np.concatenate(fall) if fall else np.array([])
else:
    # Fallback: scatter from 3D grid interpolation (previous path)
    gx_flat = gx.flatten(); gy_flat = gy.flatten(); gz_flat = gz.flatten()
    flux_flat = flux_3d.flatten()
    finite = np.isfinite(flux_flat)
    r_flat = np.sqrt(gx_flat**2 + gy_flat**2 + gz_flat**2)
    R_MIN, R_MAX = 2.0, 10.0
    keep = finite & (r_flat >= R_MIN) & (r_flat <= R_MAX)
    xplot, yplot, zplot, fplot = gx_flat[keep], gy_flat[keep], gz_flat[keep], flux_flat[keep]
    # Only plot parts 5–8 (x < 0)
    keep_5_8 = (xplot < 0)
    xplot = xplot[keep_5_8]; yplot = yplot[keep_5_8]; zplot = zplot[keep_5_8]; fplot = fplot[keep_5_8]

# Defensive: ensure arrays
xplot = np.asarray(xplot)
yplot = np.asarray(yplot)
zplot = np.asarray(zplot)
fplot = np.asarray(fplot)

# --- Apply Gaussian filter to smooth out color gradients ---
flux = fplot
flux_log = np.log10(flux + 1e-5)
flux_log = gaussian_filter(flux_log, sigma=1)

# --- Build points array for PyVista ---
cloud_points_part = np.column_stack([xplot, yplot, zplot])

# --- PyVista plotter setup ---
plotter = pv.Plotter(window_size=(1024, 768), off_screen=SAVE_ONLY)
plotter.set_background("black")

# --- Add Earth sphere with texture ---
earth_texture = None  # Texture temporarily disabled
sphere = pv.Sphere(radius=1)
sphere.texture_map_to_sphere(inplace=True)
plotter.add_mesh(sphere, color="w")

# --- Plot flux points (smoothed) ---
plotter.add_points(cloud_points_part, scalars=flux_log, opacity=0.05,
                   render_points_as_spheres=True, point_size=25,
                   cmap="jet", clim=[1, 1e5])

# --- Add Earth–Sun line and label ---
plotter.add_lines(np.array([[0,0,0],[20,0,0]]), color="yellow", width=2)
plotter.add_point_labels([[10,0,1]], ["Earth–Sun line"], text_color="yellow")

# --- Hide axes and grid ---
plotter.hide_axes()
plotter.remove_bounding_box()

# --- Set camera angle and zoom to match GFZ view ---
plotter.camera.azimuth = 142
plotter.camera.elevation = 20
plotter.camera.zoom(1.5)

# --- Render or save ---
if SAVE_ONLY:
    plotter.screenshot(OUTPUT_IMAGE, window_size=(1024, 768), return_img=False)
else:
    plotter.show()

# Helper for mirroring (kept from previous code)
def mirror_octants(x, y, z, f):
    signs = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    xs, ys, zs, fs = [], [], [], []
    for sx, sy, sz in signs:
        xs.append(sx * x)
        ys.append(sy * y)
        zs.append(sz * z)
        fs.append(f)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(fs)

# ------------------------------------------------------------
# --- Field-line cloud helper (dipole fallback) ---
# ------------------------------------------------------------
import math

def build_fieldline_cloud_dipole(L_series, F_series,
                          lam_max_deg=LAMBDA_MAX_DEG,
                          n_lam=N_LAMBDA,
                          phi_span_deg=PHI_SPAN_DEG,
                          n_phi=N_PHI,
                          night_only=True):
    """Return scattered points by tracing *dipole* field-line shells for each (L, flux).
    This is the previous implementation, kept as a fallback when IRBEM tracing
    is unavailable or fails.
    """
    L_series = np.asarray(L_series).reshape(-1)
    F_series = np.asarray(F_series).reshape(-1)
    ok = np.isfinite(L_series) & np.isfinite(F_series) & (F_series > 0)
    L_series = L_series[ok]
    F_series = F_series[ok]
    if L_series.size == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    lam = np.radians(np.linspace(0.0, lam_max_deg, int(n_lam)))
    phi = np.radians(np.linspace(-phi_span_deg, +phi_span_deg, int(n_phi), endpoint=False))  # avoid duplicated seam

    xs, ys, zs, fs = [], [], [], []
    for L, f in zip(L_series, F_series):
        r = L * (np.cos(lam)**2)
        x0 = -r * np.cos(lam)  # night side (x<0)
        y0 =  np.zeros_like(x0)
        z0 =  r * np.sin(lam)
        for ph in phi:
            cp, sp = np.cos(ph), np.sin(ph)
            x = x0
            y =  y0 * cp - z0 * sp
            z =  y0 * sp + z0 * cp
            xs.append(x); ys.append(y); zs.append(z)
            fs.append(np.full_like(x, f, dtype=float))

    X = np.concatenate(xs); Y = np.concatenate(ys); Z = np.concatenate(zs); F = np.concatenate(fs)
    if night_only:
        keep = hemisphere_keep_mask(X, Y, Z)
        X, Y, Z, F = X[keep], Y[keep], Z[keep], F[keep]
    # Ensure we always return arrays (never None)
    if X.size == 0 or Y.size == 0 or Z.size == 0 or F.size == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    return X, Y, Z, F

# ------------------------------------------------------------
# --- IRBEM-traced field-line cloud (preferred) ---
# ------------------------------------------------------------

def _nearest_time_index(times, target_dt):
    times = np.asarray(times)
    # times may be datenum or datetime; handle both
    if times.size == 0:
        return 0
    t0 = times.flat[0]
    try:
        # datetime path
        diffs = np.abs(times - target_dt)
        return int(np.argmin(diffs))
    except Exception:
        # datenum-like numeric path; approximate conversion using numpy
        diffs = np.abs(np.asarray(times, dtype=float) - float(times.mean()))
        return int(np.argmin(diffs))


def build_fieldline_cloud_irbem(L_series, F_series, *,
                                times,            # array-like model times
                                kext='T89',       # IRBEM ext. field key
                                lam_max_deg=LAMBDA_MAX_DEG,
                                n_lam=N_LAMBDA,
                                phi_span_deg=PHI_SPAN_DEG,
                                n_phi=N_PHI,
                                night_only=True,
                                mlt_center=0.0):  # midnight meridian (MLT=0)
    """
    Trace field lines with IRBEM and scatter flux samples along them.
    If IRBEM tracing fails or is unavailable, falls back to dipole rendering.
    Assumptions:
      - Seed points are chosen at the magnetic equator for each L (SM/GEO approx).
      - Azimuthal sweep is performed by rotating around the Sun–Earth line; we then
        keep the night-side portion if requested.
    """
    L_series = np.asarray(L_series).reshape(-1)
    F_series = np.asarray(F_series).reshape(-1)
    ok = np.isfinite(L_series) & np.isfinite(F_series) & (F_series > 0)
    L_series = L_series[ok]
    F_series = F_series[ok]
    if L_series.size == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    # Try to initialize IRBEM
    try:
        mf = MagFields(kext=kext)
        have_irbem = True
    except Exception:
        have_irbem = False

    if not have_irbem:
        # fallback to dipole immediately
        return build_fieldline_cloud_dipole(L_series, F_series,
                                            lam_max_deg=lam_max_deg,
                                            n_lam=n_lam,
                                            phi_span_deg=phi_span_deg,
                                            n_phi=n_phi,
                                            night_only=night_only)

    # Choose a representative time (nearest to a fixed target within the month)
    # Here we reuse the July-15 noon sample if available; otherwise nearest index
    try:
        target_dt = datetime(2025, 7, 15, 12, 0, 0)
        it = _nearest_time_index(times, target_dt)
        # Extract a python datetime if array elements are numpy datetime64
        t_use = times[it]
        if not isinstance(t_use, datetime):
            # attempt converting MATLAB datenum-like: days since 0000? We won't convert; IRBEM may not need exact
            t_use = datetime(2025, 7, 15, 12, 0, 0)
    except Exception:
        t_use = datetime(2025, 7, 15, 12, 0, 0)

    # Build latitude and azimuth arrays
    lam = np.radians(np.linspace(0.0, lam_max_deg, int(n_lam)))
    phi = np.radians(np.linspace(-phi_span_deg, +phi_span_deg, int(n_phi), endpoint=False))  # avoid duplicated seam

    xs, ys, zs, fs = [], [], [], []

    for L, f in zip(L_series, F_series):
        # Seed at magnetic equator on midnight meridian (x<0 in GSE)
        # Start in GEO with x = -L Re, y=0, z=0 as an approximation; IRBEM will trace the line.
        seed_geo = np.array([-float(L), 0.0, 0.0])

        # Safety: If IRBEM trace fails, fall back per-L to dipole curve
        try:
            # IRBEM coordinate container
            start = Coords('GEO', seed_geo[0], seed_geo[1], seed_geo[2])
            # Trace both directions from equator; step/length defaults inside IRBEM
            trj = mf.trace_field_line(start, t_use, kext=kext)
            # Expect trj to have arrays in GEO; if not, try to transform
            # Try attributes commonly available: trj.x, trj.y, trj.z or trj.PosGEO
            if hasattr(trj, 'x') and hasattr(trj, 'y') and hasattr(trj, 'z'):
                xline = np.asarray(trj.x); yline = np.asarray(trj.y); zline = np.asarray(trj.z)
            elif hasattr(trj, 'PosGEO'):
                pos = np.asarray(trj.PosGEO)  # shape (N,3)
                xline, yline, zline = pos[:,0], pos[:,1], pos[:,2]
            else:
                raise RuntimeError('Unknown IRBEM trace structure')

            # Subsample along latitude extent
            # Convert XYZ to spherical to estimate magnetic latitude proxy
            r = np.sqrt(xline**2 + yline**2 + zline**2)
            # latitude proxy from z/r
            lam_line = np.degrees(np.arcsin(np.clip(zline / np.maximum(r, 1e-6), -1, 1)))
            keep = (lam_line >= 0.0) & (lam_line <= lam_max_deg + 0.1)
            xeq, yeq, zeq = xline[keep], yline[keep], zline[keep]
            if xeq.size == 0:
                raise RuntimeError('IRBEM trace returned empty after gating')

            # Now sweep around x-axis to create a ribbon (like MATLAB azimuthal sweep)
            for ph in phi:
                cp, sp = np.cos(ph), np.sin(ph)
                x = xeq
                y =  yeq * cp - zeq * sp
                z =  yeq * sp + zeq * cp
                xs.append(x)
                ys.append(y)
                zs.append(z)
                fs.append(np.full_like(x, f, dtype=float))

        except Exception:
            # Per-L fallback: local dipole curve
            r = L * (np.cos(lam)**2)
            x0 = -r * np.cos(lam)
            y0 =  np.zeros_like(x0)
            z0 =  r * np.sin(lam)
            for ph in phi:
                cp, sp = np.cos(ph), np.sin(ph)
                x = x0
                y =  y0 * cp - z0 * sp
                z =  y0 * sp + z0 * cp
                xs.append(x); ys.append(y); zs.append(z)
                fs.append(np.full_like(x, f, dtype=float))

    X = np.concatenate(xs) if xs else np.array([])
    Y = np.concatenate(ys) if ys else np.array([])
    Z = np.concatenate(zs) if zs else np.array([])
    F = np.concatenate(fs) if fs else np.array([])

    if night_only:
        keep = hemisphere_keep_mask(X, Y, Z)
        X, Y, Z, F = X[keep], Y[keep], Z[keep], F[keep]
    # Safety: never return None
    if X is None or Y is None or Z is None or F is None:
        return np.array([]), np.array([]), np.array([]), np.array([])
    return X, Y, Z, F

import sys
################################################################
# === Initialize figure and camera BEFORE building clouds so SUN_VEC is correct ===
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

# +X (Sun) faces the camera at a slight oblique
CAM_ELEV, CAM_AZIM = set_view(ax, name=None, sun_toward=True, elev=20, azim=200)  # lock to oblique front-facing +X

# DO NOT override SUN_VEC here – set_view() already synced it to the camera
# (delete/comment-out any line like: SUN_VEC = np.array([1.0, 0.0, 0.0]))

print(f"[camera] elev={CAM_ELEV} azim={CAM_AZIM} SUN_VEC={SUN_VEC}")
ax.set_box_aspect([1, 1, 1])

# Black background and clean axes
ax.set_facecolor('black')
for a in (ax.xaxis, ax.yaxis, ax.zaxis):
    a.pane.set_facecolor((0, 0, 0, 1))
    a.pane.set_edgecolor((0, 0, 0, 0))
ax.grid(False)
ax.xaxis.line.set_color((0, 0, 0, 0))
ax.yaxis.line.set_color((0, 0, 0, 0))
ax.zaxis.line.set_color((0, 0, 0, 0))

# Reference axes (subtle)
ax.plot([-15, 15], [0, 0], [0, 0], color='0.6', linewidth=0.6, alpha=0.35, zorder=0.05)
ax.plot([0, 0], [-15, 15], [0, 0], color='0.6', linewidth=0.6, alpha=0.35, zorder=0.05)
ax.plot([0, 0], [0, 0], [-15, 15], color='0.6', linewidth=0.6, alpha=0.35, zorder=0.05)

# Build Earth sphere ONCE (Xe,Ye,Ze,C) so later code can just plot it
Xe, Ye, Ze, C = make_earth_sphere_rgba(
    sun_toward_viewer=True,
    texture_path=str((Path(__file__).parent / "earth_texture.jpg"))
)

# ------------------------------------------------------------
# --- Plotting: field-line cloud (preferred) or fallback grid ---
# ------------------------------------------------------------

#
# Build plotting arrays
if USE_FIELDLINE_RENDER:
    # Use field-line streaks (GFZ-like)
    # Show rendering progress for field line tracing
    L_arr = np.asarray(L_use).reshape(-1)
    F_arr = np.asarray(FLUX_use).reshape(-1)
    ok = np.isfinite(L_arr) & np.isfinite(F_arr) & (F_arr > 0)
    L_arr = L_arr[ok]
    F_arr = F_arr[ok]
    total_lines = len(L_arr)
    step_size = max(1, total_lines // 20)
    # Local angular sampling for this rendering block (ensure defined)
    n_lam = int(max(11, N_LAMBDA))
    n_phi = int(max(31, N_PHI))
    xall = []; yall = []; zall = []; fall = []
    print("[progress] Building field-line cloud:")
    for i in range(0, total_lines, step_size):
        end_i = min(total_lines, i + step_size)
        L_chunk = L_arr[i:end_i]
        F_chunk = F_arr[i:end_i]
        try:
            Xc, Yc, Zc, Fc = build_fieldline_cloud_irbem(
                L_chunk, F_chunk,
                times=times,
                kext=kext,
                lam_max_deg=LAMBDA_MAX_DEG,
                n_lam=n_lam,
                phi_span_deg=PHI_SPAN_DEG,
                n_phi=n_phi,
                night_only=(MASK_FACE.lower() == 'night')
            )
            # NEW: guard against None
            if Xc is None or Yc is None or Zc is None or Fc is None:
                Xc, Yc, Zc, Fc = np.array([]), np.array([]), np.array([]), np.array([])
        except Exception:
            Xc, Yc, Zc, Fc = build_fieldline_cloud_dipole(
                L_chunk, F_chunk,
                lam_max_deg=LAMBDA_MAX_DEG,
                n_lam=n_lam,
                phi_span_deg=PHI_SPAN_DEG,
                n_phi=n_phi,
                night_only=(MASK_FACE.lower() == 'night')
            )
            # NEW: guard against None
            if Xc is None or Yc is None or Zc is None or Fc is None:
                Xc, Yc, Zc, Fc = np.array([]), np.array([]), np.array([]), np.array([])
        if not NO_MIRROR:
            Xc, Yc, Zc, Fc = mirror_octants(Xc, Yc, Zc, Fc)
        xall.append(Xc); yall.append(Yc); zall.append(Zc); fall.append(Fc)
        pct = (end_i / total_lines) * 100
        print(f"\rRendering field lines: {pct:.0f}%", end='', flush=True)
    print("\nRendering complete.")
    xplot = np.concatenate(xall) if xall else np.array([])
    yplot = np.concatenate(yall) if yall else np.array([])
    zplot = np.concatenate(zall) if zall else np.array([])
    fplot = np.concatenate(fall) if fall else np.array([])
else:
    # Note: NO_MIRROR is True because the field-line sweep already builds a continuous torus.
    # Fallback: scatter from 3D grid interpolation (your previous path)
    gx_flat = gx.flatten(); gy_flat = gy.flatten(); gz_flat = gz.flatten()
    flux_flat = flux_3d.flatten()
    finite = np.isfinite(flux_flat)
    r_flat = np.sqrt(gx_flat**2 + gy_flat**2 + gz_flat**2)
    R_MIN, R_MAX = 2.0, 10.0
    keep = finite & (r_flat >= R_MIN) & (r_flat <= R_MAX)
    xplot, yplot, zplot, fplot = gx_flat[keep], gy_flat[keep], gz_flat[keep], flux_flat[keep]
    if not NO_MIRROR:
        xplot, yplot, zplot, fplot = mirror_octants(xplot, yplot, zplot, fplot)

# ---- Diagnostics + safety fallback if no points survived ----
print(f"[debug] initial point counts -> x:{getattr(xplot, 'size', 0)}")
if xplot is None or np.size(xplot) == 0:
    # Try rebuilding from gridded interpolation as a fallback
    print("[debug] Field-line cloud empty; attempting grid fallback...")
    try:
        gx_flat = gx.flatten(); gy_flat = gy.flatten(); gz_flat = gz.flatten()
        flux_flat = flux_3d.flatten()
        finite = np.isfinite(flux_flat)
        r_flat = np.sqrt(gx_flat**2 + gy_flat**2 + gz_flat**2)
        R_MIN, R_MAX = 2.0, 10.0
        keep = finite & (r_flat >= R_MIN) & (r_flat <= R_MAX)
        xplot, yplot, zplot, fplot = gx_flat[keep], gy_flat[keep], gz_flat[keep], flux_flat[keep]
        if not NO_MIRROR:
            xplot, yplot, zplot, fplot = mirror_octants(xplot, yplot, zplot, fplot)
        print(f"[debug] grid fallback points -> {xplot.size}")
    except Exception as _e:
        print(f"[debug] grid fallback failed: {_e}")
        xplot, yplot, zplot, fplot = np.array([]), np.array([]), np.array([]), np.array([])

# If *still* empty, relax the night mask once to avoid a blank frame
if np.size(xplot) == 0 and USE_FIELDLINE_RENDER:
    print("[debug] No points after fallback; rebuilding field-line cloud without night mask (debug opt)")
    xall = []; yall = []; zall = []; fall = []
    L_arr = np.asarray(L_use).reshape(-1)
    F_arr = np.asarray(FLUX_use).reshape(-1)
    ok = np.isfinite(L_arr) & np.isfinite(F_arr) & (F_arr > 0)
    L_arr = L_arr[ok]
    F_arr = F_arr[ok]
    # --- SAFE field-line rendering with auto-caps ---
L_arr = np.asarray(L_use).reshape(-1)
F_arr = np.asarray(FLUX_use).reshape(-1)
ok = np.isfinite(L_arr) & np.isfinite(F_arr) & (F_arr > 0)
L_arr = L_arr[ok]
F_arr = F_arr[ok]
total_lines = int(L_arr.size)

if total_lines == 0:
    xplot = yplot = zplot = fplot = np.array([])
else:
    # 1) Subsample number of L-lines to a hard cap
    if total_lines > MAX_FIELDLINES:
        idx = np.linspace(0, total_lines - 1, MAX_FIELDLINES).astype(int)
        L_arr = L_arr[idx]
        F_arr = F_arr[idx]
        total_lines = int(L_arr.size)
        print(f"[cap] Subsampled field lines: {total_lines} (MAX_FIELDLINES={MAX_FIELDLINES})")

    # 2) Estimate points and reduce angular resolution if needed
    #    est ≈ lines * N_LAMBDA * N_PHI * (night-only keeps ~50%, mirroring OFF)
    n_lam = int(max(11, N_LAMBDA))
    n_phi = int(max(31, N_PHI))
    est_points = total_lines * n_lam * n_phi
    if MASK_FACE.lower() == 'night':
        est_points = int(est_points * 0.5)
    if not NO_MIRROR:
        est_points *= 8

    if est_points > MAX_FIELDLINE_POINTS:
        scale = (MAX_FIELDLINE_POINTS / max(est_points, 1)) ** 0.5
        new_lam = max(11, int(n_lam * scale))
        new_phi = max(31, int(n_phi * scale))
        print(f"[cap] Reducing angular samples: N_LAMBDA {n_lam}->{new_lam}, N_PHI {n_phi}->{new_phi} "
              f"(est {est_points:,} > cap {MAX_FIELDLINE_POINTS:,})")
        n_lam, n_phi = new_lam, new_phi

    # 3) Render in chunks (progress) with final n_lam/n_phi
    xall = []; yall = []; zall = []; fall = []
    print("[progress] Building field-line cloud:")
    # ~20 progress steps
    step_size = max(1, total_lines // 20)
    for i in range(0, total_lines, step_size):
        end_i = min(total_lines, i + step_size)
        L_chunk = L_arr[i:end_i]
        F_chunk = F_arr[i:end_i]
        try:
            Xc, Yc, Zc, Fc = build_fieldline_cloud_irbem(
                L_chunk, F_chunk,
                times=times,
                kext=kext,
                lam_max_deg=LAMBDA_MAX_DEG,
                n_lam=n_lam,
                phi_span_deg=PHI_SPAN_DEG,
                n_phi=n_phi,
                night_only=False
            )
            # NEW: guard against None
            if Xc is None or Yc is None or Zc is None or Fc is None:
                Xc, Yc, Zc, Fc = np.array([]), np.array([]), np.array([]), np.array([])
        except Exception:
            # Fallback: use mock 3D flux cloud with mirroring into quadrants 5–8
            Xc, Yc, Zc, Fc = build_fieldline_cloud_dipole(L_chunk, F_chunk)
            if Xc is None or Yc is None or Zc is None or Fc is None:
                Xc, Yc, Zc, Fc = np.array([]), np.array([]), np.array([]), np.array([])
        # IMPORTANT: mirroring stays OFF for field-line cloud
        if not NO_MIRROR:
            Xc, Yc, Zc, Fc = mirror_octants(Xc, Yc, Zc, Fc)
        xall.append(Xc); yall.append(Yc); zall.append(Zc); fall.append(Fc)
        pct = (end_i / total_lines) * 100.0
        print(f"\rRendering field lines: {pct:.0f}%", end='', flush=True)
    print("\nRendering complete.")

    xplot = np.concatenate(xall) if xall else np.array([])
    yplot = np.concatenate(yall) if yall else np.array([])
    zplot = np.concatenate(zall) if zall else np.array([])
    fplot = np.concatenate(fall) if fall else np.array([])

print(f"[debug] initial point counts -> x:{getattr(xplot, 'size', 0)}")
# Jitter for a softer cloud
if xplot.size:
    dx = 0.06
    rng = np.random.default_rng(42)
    xplot = xplot + rng.uniform(-dx, dx, size=xplot.shape)
    yplot = yplot + rng.uniform(-dx, dx, size=yplot.shape)
    zplot = zplot + rng.uniform(-dx, dx, size=zplot.shape)

# Figure/axes/camera already initialized above.

ax.plot_surface(Xe, Ye, Ze, facecolors=C, rcount=120, ccount=60,
                linewidth=0, antialiased=True, shade=False)
ax.plot_wireframe(Xe, Ye, Ze, rcount=12, ccount=10, color='white', alpha=0.12, linewidth=0.35)

# Sun–Earth line aligned with current camera (toward viewer) — draw before cloud so cloud can occlude it
L = 7.0
sv = np.array(SUN_VEC if SUN_VEC is not None else [1.0, 0.0, 0.0], dtype=float)
sv /= (np.linalg.norm(sv) or 1.0)
ax.quiver(0, 0, 0, L*sv[0], L*sv[1], L*sv[2],
          color='yellow', arrow_length_ratio=0.12, linewidth=1.5, zorder=0.2)
ax.text(1.1*L*sv[0], 1.1*L*sv[1], 1.1*L*sv[2],
        'Earth–Sun line', color='yellow', fontsize=9, ha='left', va='center', zorder=0.2)


from matplotlib.colors import LogNorm
cmap = plt.get_cmap(CMAP_NAME)
vals = np.asarray(fplot, float)

# Defensive color handling so the scatter never ends up invisible
if vals.ndim == 0:
    vals = np.array([vals], dtype=float)
# Replace non-positive / non-finite with a small positive sentinel for LogNorm
bad = ~np.isfinite(vals) | (vals <= 0)
if bad.all():
    print("[debug] All colors non-finite or <=0; using a small positive fill for this frame")
    vals = np.full_like(vals, 1e-3, dtype=float)
else:
    vals = np.where(bad, np.nan, vals)
if np.all(~np.isfinite(vals)):
    vals = np.full_like(vals, 1e-3, dtype=float)

vmin = np.nanpercentile(vals, PERCENTILE_CMAP[0])
vmax = np.nanpercentile(vals, PERCENTILE_CMAP[1])
# Floor low-end so the belt isn’t teal/washed out; GFZ emphasizes mid/high flux
vmin = max(vmin, 1.0)
vmax = max(vmax, vmin * 40.0)
norm = LogNorm(vmin=vmin, vmax=vmax)

# --- GFZ-style torus gating & alpha weighting ---
# Cylindrical radius about the x-axis (donut tube)
rho = np.sqrt(yplot**2 + zplot**2)
r   = np.sqrt(xplot**2 + yplot**2 + zplot**2)

# Keep a torus band only (tightens the “solid ball” into a belt)
RHO_MIN, RHO_MAX = 3.2, 8.8   # wider tube radius like GFZ
R_MIN,  R_MAX    = 2.0, 12.0  # slightly larger outer extent
keep_torus = (rho >= RHO_MIN) & (rho <= RHO_MAX) & (r >= R_MIN) & (r <= R_MAX)
if np.any(keep_torus):
    xplot = xplot[keep_torus]; yplot = yplot[keep_torus]; zplot = zplot[keep_torus]
    vals  = vals[keep_torus]
    rho   = rho[keep_torus]
    r     = r[keep_torus]

# Per‑point alpha to hollow out the torus and emphasize nightside
night_fade = np.clip((-xplot) / 10.0, 0.0, 1.0)**0.9     # fade toward nightside (x<0)
rho_mid = 0.5 * (RHO_MIN + RHO_MAX)
hollow  = 1.0 - np.exp(-((rho - rho_mid)**2) / (0.35*(RHO_MAX - RHO_MIN))**2)
z_fade  = np.exp(- (np.abs(zplot)/8.0)**2)
alpha_base = 0.55
alpha_arr  = np.clip(alpha_base * night_fade * hollow * z_fade, 0.03, 0.6)

# Safer colormap fallback if 'turbo' not present
if CMAP_NAME in plt.colormaps():
    cmap = plt.get_cmap(CMAP_NAME)
else:
    cmap = plt.get_cmap('jet')

# Optional downsampling for interactive responsiveness (now keeps alpha_arr in sync)
rng_plot = np.random.default_rng(123)
N = xplot.size
if N > MAX_POINTS_TO_PLOT:
    print(f"[plot] Downsampling points for plotting: {N} -> {MAX_POINTS_TO_PLOT}")
    idx = rng_plot.choice(N, size=MAX_POINTS_TO_PLOT, replace=False)
    xplot = xplot[idx]; yplot = yplot[idx]; zplot = zplot[idx]
    vals  = vals[idx];  alpha_arr = alpha_arr[idx]
    N = xplot.size

# Precompute RGBA (with per‑point alpha) so scatter is faster
rgba = cmap(norm(vals))
if rgba.ndim == 1:
    rgba = rgba.reshape(1, -1)
rgba[:, 3] = alpha_arr

# Determine chunk size from desired number of progress steps
n_chunks = max(1, min(PROGRESS_CHUNKS, N))
chunk_size = max(1, N // n_chunks)

print("[progress] Rendering flux cloud points:")
sc = None
progress_text = None
if PLOT_PROGRESS:
    progress_text = ax.text2D(0.02, 0.90, "Rendering: 0%", transform=ax.transAxes,
                              color='w', fontsize=9, ha='left', va='center')

for start in range(0, N, chunk_size):
    end = min(N, start + chunk_size)
    ax.set_zorder(0)
    sc = ax.scatter(xplot[start:end], yplot[start:end], zplot[start:end],
                    c=rgba[start:end], s=1.0, linewidths=0)
    sc.set_zorder(2)
    pct = (end / N) * 100
    if PLOT_PROGRESS:
        progress_text.set_text(f"Rendering: {pct:.0f}%")
        # Force an interactive refresh so you see progress while it renders
        fig.canvas.draw_idle()
        try:
            plt.pause(PAUSE_SECONDS)
        except Exception:
            pass
    print(f"\rRendering: {pct:.0f}%", end='', flush=True)

print("\nRendering complete.")
print(f"[debug] plotting {xplot.size} pts; finite colors: {np.isfinite(vals).sum()}; vmin={norm.vmin:.3g}, vmax={norm.vmax:.3g}")

ax.set_xlim([-8, 8]); ax.set_ylim([-8, 8]); ax.set_zlim([-5, 5])
ax.set_xlabel('GSE-X (Re)'); ax.set_ylabel('GSE-Y (Re)'); ax.set_zlabel('GSE-Z (Re)')
def set_axes_equal(ax):
    x_limits = ax.get_xlim3d(); y_limits = ax.get_ylim3d(); z_limits = ax.get_zlim3d()
    ranges = [abs(x_limits[1]-x_limits[0]), abs(y_limits[1]-y_limits[0]), abs(z_limits[1]-z_limits[0])]
    centers = [np.mean(x_limits), np.mean(y_limits), np.mean(z_limits)]
    r = 0.5*max(ranges)
    ax.set_xlim3d([centers[0]-r, centers[0]+r])
    ax.set_ylim3d([centers[1]-r, centers[1]+r])
    ax.set_zlim3d([centers[2]-r, centers[2]+r])
set_axes_equal(ax)


from matplotlib.ticker import LogFormatter
mappable = mcm.ScalarMappable(norm=norm, cmap=cmap)
mappable.set_array(vals)
cb = plt.colorbar(mappable, ax=ax, shrink=0.8, pad=0.05)
cb.set_label('Flux (#/cm^2·s·sr·keV), log color scale')
cb.ax.yaxis.set_major_formatter(LogFormatter(10))

plt.title('GFZ-style Donut Plot of Flux (night side, dynamic log scale)')

if SAVE_ONLY:
    # Optionally annotate timestamp in the saved image title area
    try:
        ax.text2D(0.02, 0.96, 'Saved image mode (no GUI)', transform=ax.transAxes,
                  color='w', fontsize=8, ha='left', va='center')
    except Exception:
        pass
    savefig_with_progress(fig, OUTPUT_IMAGE, dpi=OUTPUT_DPI)
