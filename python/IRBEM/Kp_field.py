# viz_donut_clean.py
# Minimal, correct GSE visualization: Earth + Sunline + ARASE (GEO→GSE) + fake flux torus
# No GFZ legacy, no field-line tracing. One frame only to validate the view.

from datetime import datetime, timezone
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401; needed for 3d
import matplotlib.image as mpimg

# ---- IRBEM wrapper (coords only) ----
from IRBEM import Coords

# ---------- CONFIG ----------
# 1) Time for this frame (UTC)
FRAME_TIME = datetime(2025, 7, 16, 0, 0, 0, tzinfo=timezone.utc)

# 2) ARASE GEO orbit pickle (same as you used)
ARASE_PKL = "/Users/ramsay/IRBEM/python/arase_XEP_20250701to20250731_xGEO_ver4.pickle"

# 3) Optional Earth texture (fallback to plain sphere if missing)
EARTH_TEX = os.path.join(os.path.dirname(__file__), "earth_texture.jpg")

# Camera (GFZ-like)
VIEW_AZIMUTH = 140  # GFZ-like look direction (sunward to the right)
VIEW_ELEV    = 18   # slight tilt down
CAM_ZOOM     = 2.1  # tighter framing

XLIM = (-8.5, 8.5)
YLIM = (-6.5, 6.5)
ZLIM = (-5.0, 5.0)

# Which side should the crescent appear on? 'day' ( +X ) or 'night' ( -X )
CRESCENT_SIDE = "night"

# Donut params (fake flux)
L_INNER = 2.2
L_PEAK  = 4.5
L_OUTER = 7.5
INNER_CUTOFF_RE = 1.30
ALPHA = 0.18
POINT_SIZE = 2.0
XYZ_RANGE = np.array([[0, 8], [0, 8], [0, 6]])   # base octant, Re
XYZ_RES   = np.array([0.15, 0.15, 0.15])           # grid step, Re
FLUX_RANGE = (-0.5, 3.0)                        # log10 J display range

# ---------- Helpers ----------
def _naive_utc_list(times):
    """Return list of naive-UTC datetimes."""
    out = []
    for t in times:
        if isinstance(t, pd.Timestamp):
            t = t.to_pydatetime()
        if getattr(t, "tzinfo", None) is not None:
            t = t.astimezone(timezone.utc).replace(tzinfo=None)
        out.append(t)
    return out

def _L_from_xyz(points):
    """Compute L ≈ r / cos^2(lambda) for Nx3 array in Re."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = np.sqrt(x*x + y*y + z*z) + 1e-12
    lam = np.arcsin(np.clip(z / r, -1.0, 1.0))
    return r / (np.cos(lam)**2 + 1e-12), r

def _earth_mesh(earth_tex_path=None):
    u, v = np.mgrid[0:2*np.pi:300j, 0:np.pi:150j]
    R = 1.0
    x = R * np.cos(u) * np.sin(v)
    y = R * np.sin(u) * np.sin(v)
    z = R * np.cos(v)
    facecolors = None
    if earth_tex_path and os.path.exists(earth_tex_path):
        tex = mpimg.imread(earth_tex_path)
        if tex.dtype == np.uint8:
            tex = tex.astype(np.float32) / 255.0
        img_x = (u / (2*np.pi) * tex.shape[1]).astype(int) % tex.shape[1]
        img_y = (v / np.pi      * tex.shape[0]).astype(int) % tex.shape[0]
        facecolors = tex[img_y, img_x, :3]
    return x, y, z, facecolors

# ---------- Load & prep ARASE orbit (GEO) ----------
with open(ARASE_PKL, "rb") as f:
    data = pickle.load(f)

# MATLAB datenum → pandas UTC index
arase_times = pd.to_datetime(data['time'].flatten() - 719529, unit='D', utc=True)
arase_geo   = np.array(data['xGEO'])  # (N, 3) in Re or km? (Your pickle is Re already.)

arase_df = pd.DataFrame(arase_geo, index=arase_times, columns=["x", "y", "z"]).sort_index()

# Build last 12h window at 5‑min cadence ending at FRAME_TIME
end_t   = pd.Timestamp(FRAME_TIME).tz_convert("UTC")
start_t = end_t - pd.Timedelta(hours=12)
traj_times = pd.date_range(start=start_t, end=end_t, freq="5min", tz="UTC")

# Time interpolation in GEO, then transform GEO→GSE once
arase_geo_interp = arase_df.reindex(arase_df.index.union(traj_times)) \
                           .interpolate(method="time") \
                           .reindex(traj_times) \
                           .to_numpy()

coord = Coords(verbose=False)
arase_gse = coord.transform(
    _naive_utc_list(traj_times.to_pydatetime()),
    arase_geo_interp,
    "GEO", "GSE"
)

# ---------- Build donut (fake flux) in SM over a FULL torus and transform to GSE at FRAME_TIME ----------
# Build a spherical grid (r, latitude θ, longitude φ) in SM so the belt is centered on the magnetic axis.
# Then rotate to GSE once at the frame time. This produces a GFZ‑like broad crescent with a clean cavity.

# Grid (Re, degrees) — narrower latitudes, denser grid, jitter to remove lattice look
r_min, r_max, dr = 1.30, L_OUTER, 0.15
theta_min, theta_max, dtheta = -38.0, 38.0, 2.0       # magnetic latitude
phi_min, phi_max, dphi = -180.0, 180.0, 2.0           # full MLT first

r_vals     = np.arange(r_min,  r_max + 1e-9, dr)
theta_vals = np.arange(theta_min, theta_max + 1e-9, dtheta)
phi_vals   = np.arange(phi_min,   phi_max + 1e-9, dphi)

rr, tt, pp = np.meshgrid(r_vals, np.radians(theta_vals), np.radians(phi_vals), indexing="ij")

# Convert to SM Cartesian
x_sm = rr * np.cos(tt) * np.cos(pp)
y_sm = rr * np.cos(tt) * np.sin(pp)
z_sm = rr * np.sin(tt)

# Small random jitter to break the visible "voxel spokes"
rng = np.random.default_rng(12345)
x_sm = x_sm + rng.normal(0, dr*0.10, size=x_sm.shape)
y_sm = y_sm + rng.normal(0, dr*0.10, size=y_sm.shape)
z_sm = z_sm + rng.normal(0, dr*0.10, size=z_sm.shape)

P_sm_all = np.column_stack((x_sm.ravel(), y_sm.ravel(), z_sm.ravel()))

# L-shell proxy and masks
# λ (lambda) is magnetic latitude = θ
lam = tt.ravel()  # radians
Lq_all = rr.ravel() / (np.cos(lam)**2 + 1e-12)

# Keep within desired L range and finite values
valid = (Lq_all > L_INNER) & (Lq_all < L_OUTER) & np.isfinite(Lq_all)
P_sm_all = P_sm_all[valid]
lam = lam[valid]
rr_valid = rr.ravel()[valid]
phi = pp.ravel()[valid]   # radians, 0 ≈ sunward, + toward dusk
Lq = Lq_all[valid]

# --- GFZ-like shaping weights ---
# 1) Radial (L) profile: narrow core + wider skirt
sigma_L_core = 0.60
sigma_L_wide = 1.40
w_L = np.exp(-0.5 * ((Lq - L_PEAK) / sigma_L_core)**2) + 0.55 * np.exp(-0.5 * ((Lq - L_PEAK) / sigma_L_wide)**2)

# 2) Latitude confinement
lam0_deg = 13.0
w_lat = np.exp(-0.5 * (np.degrees(lam) / lam0_deg)**2)

# 3) MLT asymmetry: dayside enhancement + nightside presence
w_dayside = 0.35 + 0.65 * np.clip(np.cos(phi), 0.0, 1.0)  # peak at φ=0 (sunward)
w_night   = 0.25 + 0.75 * np.exp(-0.5 * ((np.mod(phi + np.pi, 2*np.pi) - np.pi) / 1.3)**2)
# Emphasize the chosen side
if CRESCENT_SIDE.lower() == "night":
    w_mlt = 0.35 * w_dayside + 0.65 * w_night
else:
    w_mlt = 0.60 * w_dayside + 0.40 * w_night

weights = w_L * w_lat * w_mlt

# Map to log10 flux; scale to an illustrative range
J0 = 2e3
logF = np.log10(1e-3 + J0 * weights)

# Transform all points SM -> GSE at the frame time (single rotation)
_time_list = _naive_utc_list([FRAME_TIME])
P_gse_all = Coords(verbose=False).transform(_time_list * len(P_sm_all), P_sm_all, "SM", "GSE")

# GFZ-like palette (blue->red)
cmap = cm.get_cmap("jet")
norm = colors.Normalize(vmin=FLUX_RANGE[0], vmax=FLUX_RANGE[1])
cols = cmap(norm(logF))

# --- Crescent mask defined in SM (MLT-based), then transform to GSE ---
# Compute masks in SM so the day/night lobe follows the dipole tilt correctly.
xsm, ysm, zsm = P_sm_all[:, 0], P_sm_all[:, 1], P_sm_all[:, 2]
r_sm = np.sqrt(xsm**2 + ysm**2 + zsm**2)

# Magnetic local time angle in SM (−180..180): 0° = sunward, ±180° = antisunward
mlt_sm = np.degrees(np.arctan2(ysm, xsm))

# Base shell + cavity
base_mask_sm = (np.abs(zsm) <= 3.2) & (r_sm >= INNER_CUTOFF_RE) & np.isfinite(r_sm)

# Keep the chosen side in SM
if CRESCENT_SIDE.lower() == "night":
    side_mask_sm = (np.abs(mlt_sm) >= 90.0)   # nightside lobe (around -X)
else:
    side_mask_sm = (np.abs(mlt_sm) <  90.0)   # dayside lobe (+X)

# Soft oblique edge in SM (tilt around +X). This avoids the flat "guillotine" plane in GSE.
gamma = np.radians(25.0)  # edge tilt angle
edge_val = ysm * np.cos(gamma) + zsm * np.sin(gamma)
edge0 = 0.0
if CRESCENT_SIDE.lower() == "night":
    # keep points with positive edge on nightside (flip for night)
    edge_mask_sm = edge_val > edge0
else:
    # keep negative edge on dayside
    edge_mask_sm = edge_val < edge0

mask_geom_sm = base_mask_sm & side_mask_sm & edge_mask_sm

# Apply mask in SM, then transform the survivors once to GSE
P_sm = P_sm_all[mask_geom_sm]
logF = logF[mask_geom_sm]
cols = cols[mask_geom_sm]

_time_list = _naive_utc_list([FRAME_TIME])
P_all = Coords(verbose=False).transform(_time_list * len(P_sm), P_sm, "SM", "GSE")

# Alpha shaping after transform (for front hemisphere emphasis)
xg, yg, zg = P_all[:, 0], P_all[:, 1], P_all[:, 2]
r_gse = np.sqrt(xg**2 + yg**2 + zg**2)

a = np.clip((logF - FLUX_RANGE[0]) / (FLUX_RANGE[1] - FLUX_RANGE[0] + 1e-12), 0, 1)
if CRESCENT_SIDE.lower() == "night":
    # emphasize -X (nightside) nearer points
    w_side = 0.35 + 0.65 * (0.5 * (1 + np.tanh(-xg / 2.3)))
else:
    # emphasize +X (dayside)
    w_side = 0.35 + 0.65 * (0.5 * (1 + np.tanh( xg / 2.3)))
cols[:, 3] = 0.05 + ALPHA * (a * w_side)

# ---------- Plot ----------
fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111, projection="3d")
fig.patch.set_facecolor("black")
ax.set_facecolor("black")
ax.set_proj_type("ortho")

# Camera and limits (with zoom)
ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIMUTH)
_zoom = CAM_ZOOM * 0.8  # slightly tighter framing
ax.set_xlim(np.array(XLIM) / _zoom)
ax.set_ylim(np.array(YLIM) / _zoom)
ax.set_zlim(np.array(ZLIM) / _zoom)
try:
    ax.set_box_aspect((1, 1, 1))
except Exception:
    pass
ax.grid(False)
for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
    pane.pane.set_visible(False)

# 1) Donut first (so Earth never gets buried)
ax.scatter(P_all[:,0], P_all[:,1], P_all[:,2],
           c=cols, s=POINT_SIZE, edgecolors='none', depthshade=False, zorder=0)

# 2) ARASE orbit (GSE)
ax.plot(arase_gse[:,0], arase_gse[:,1], arase_gse[:,2],
        color='white', linewidth=2.2, zorder=8)
ax.scatter(arase_gse[-1,0], arase_gse[-1,1], arase_gse[-1,2],
           color='white', s=28, zorder=9)
ax.text(arase_gse[-1,0], arase_gse[-1,1], arase_gse[-1,2]+0.3, "ARASE",
        color='white', fontsize=8)

# 3) Earth–Sun line (+X in GSE)
sun_tip = np.array([7.0, 0.0, 0.0], dtype=float)
ax.plot([1.0, sun_tip[0]], [0.0, sun_tip[1]], [0.0, sun_tip[2]],
        color='orange', linewidth=1.6, zorder=4)
ax.scatter(*sun_tip, color='orange', s=36, zorder=4)
ax.text(3.4, 0.2, 0.2, "Earth–Sun line", color='orange', fontsize=9)

# 4) Earth last (textured if available)
ex, ey, ez, eface = _earth_mesh(EARTH_TEX if os.path.exists(EARTH_TEX) else None)
if eface is None:
    ax.plot_surface(ex, ey, ez, color=(0.15, 0.35, 0.9), rstride=1, cstride=1,
                    antialiased=False, shade=True, zorder=20)
else:
    ax.plot_surface(ex, ey, ez, facecolors=eface, rstride=1, cstride=1,
                    antialiased=False, shade=False, zorder=20)

# Timestamp
ts = pd.Timestamp(FRAME_TIME).tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC")
ax.text2D(0.82, 0.92, ts, transform=ax.transAxes, fontsize=10, color='white',
          bbox=dict(facecolor='black', alpha=0.6, boxstyle='round,pad=0.3'))

plt.savefig("frame_clean.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
plt.close(fig)
print("✅ Wrote frame_clean.png")