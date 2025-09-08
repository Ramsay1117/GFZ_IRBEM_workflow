# irbem_fieldlines_dayside_anim.py
# Render day-side (GSM +X) magnetic field lines with real Kp over one day.
# Visual style: Earth (flat texture) + dotted Earth–Sun line along –X (GFZ look).
# Output: MP4 using FFMpegWriter.

from __future__ import annotations
import os, sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # headless-safe; change to "Qt5Agg" for interactive
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib import cm

# --- IRBEM ---
from IRBEM import MagFields, Coords

# --- Your KP reader (env paths must exist on your machine) ---
from data_management.io.kp.read_kp_from_multiple_models import read_kp_from_multiple_models

# -------------------------- CONFIG --------------------------
# Time window (UTC)
START = datetime(2025, 7, 14, tzinfo=timezone.utc)
END   = datetime(2025, 7, 15, tzinfo=timezone.utc)   # inclusive end for 24h

# Magnetic field model
KEXT = "T89"                     # e.g. "T96", "T01", etc.

# Seeds (magnetic equator rings in GSM; Sun-fixed)
L_SHELLS = np.array([3.0, 4.0, 5.0, 6.0])   # Re
N_LONG   = 36                               # longitudes around the ring (kept small for speed)

# Plot style / camera
FIGSIZE = (9, 9)
CAM_ELEV = 20
CAM_AZIM = 200
XLIM, YLIM, ZLIM = (-12, 12), (-12, 12), (-8, 8)

# Earth appearance
EARTH_TEXTURE = "earth_texture.jpg"         # put a Blue Marble-ish jpg next to this file
EARTH_ALPHA   = 1.0                         # 1.0 = fully opaque

# Output
FPS = 6                                     # frames per second
OUT = "fieldlines_day_side.mp4"

# ------------------------------------------------------------

# ---- Env dirs for KP (you already have these) ----
os.environ.setdefault("RT_KP_NIEMEGK_STREAM_DIR", "/Users/ramsay/IRBEM/data/niemegk_kp")
os.environ.setdefault("OMNI_LOW_RES_STREAM_DIR",   "/Users/ramsay/IRBEM/data/omni_low_res")
os.environ.setdefault("RT_KP_ENSEMBLE_STREAM_DIR", "/Users/ramsay/IRBEM/data/ensemble_kp")
os.environ.setdefault("RT_KP_SWPC_STREAM_DIR",     "/Users/ramsay/IRBEM/data/swpc_kp")
os.environ.setdefault("KP_ENSEMBLE_OUTPUT_DIR",    "/Users/ramsay/IRBEM/data/ensemble_kp")

# ------------------- Helpers (fast + robust) -------------------

def load_kp_series(start: datetime, end: datetime) -> pd.Series:
    df = read_kp_from_multiple_models(start_time=start, end_time=end, download=True)
    if df is None or df.empty:
        raise RuntimeError("No Kp data returned.")
    # hourly resample/interp (IRBEM likes hourly Kp)
    df = df.resample("1H").interpolate("linear")
    s = df["kp"].astype(float).copy()
    # Ensure exactly one value per hour across [start, end]
    idx = pd.date_range(start, end, freq="1H", inclusive="left", tz="UTC")
    s = s.reindex(idx).interpolate("time").ffill().bfill()
    return s

def make_earth_mesh(n_u=180, n_v=90, radius=1.0):
    u = np.linspace(0, 2*np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    X = radius * np.cos(uu) * np.sin(vv)
    Y = radius * np.sin(uu) * np.sin(vv)
    Z = radius * np.cos(vv)
    return X, Y, Z, uu, vv

def load_texture_as_array(path):
    try:
        from PIL import Image
    except Exception:
        return None
    p = Path(path)
    if not p.exists():
        p = Path(__file__).parent / path
        if not p.exists():
            return None
    try:
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=float) / 255.0
        return arr
    except Exception:
        return None

def colors_from_texture(tex, uu, vv):
    if tex is None:
        base = np.dstack([0.25*np.ones_like(uu),
                          0.45*np.ones_like(uu),
                          0.85*np.ones_like(uu)])
        C = np.zeros((*uu.shape, 4), float)
        C[..., :3] = base
        C[..., 3] = EARTH_ALPHA
        return C
    H, W, _ = tex.shape
    x_idx = (uu / (2*np.pi) * (W-1)).astype(int)
    y_idx = (vv / np.pi      * (H-1)).astype(int)
    rgb = tex[y_idx, x_idx, :]
    C = np.zeros((*uu.shape, 4), float)
    C[..., :3] = np.clip(rgb, 0, 1)
    C[..., 3]  = EARTH_ALPHA
    return C

def draw_sun_earth_line_minusX(ax, L=10.0, color="yellow", lw=1.6,
                               label="Earth–Sun line (–X, GSE)", pos_text=None):
    x = np.array([-L, L], float)
    y = np.array([0.0, 0.0], float)
    z = np.array([0.0, 0.0], float)
    ax.plot(x, y, z, ":", color=color, linewidth=lw, alpha=0.9, zorder=2)
    if pos_text is None:
        pos_text = (-0.8*L, 0.2*L, 0.0)
    ax.text(pos_text[0], pos_text[1], pos_text[2], label,
            color=color, fontsize=10, ha="left", va="center", zorder=3)

def make_seeds_gsm() -> np.ndarray:
    phis = np.linspace(0.0, 360.0, N_LONG, endpoint=False)
    L_grid, PHI_grid = np.meshgrid(L_SHELLS, phis, indexing="ij")
    phi = np.deg2rad(PHI_grid)
    x = L_grid * np.cos(phi)
    y = L_grid * np.sin(phi)
    z = np.zeros_like(x)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))

def trace_field_line_safe(model, t_py, seed_gsm, kp_now, R0=2.0):
    """Try multiple IRBEM signatures; return Nx3 ndarray or None."""
    # Prefer dict signature
    try:
        X = {"dateTime": t_py, "x1": float(seed_gsm[0]), "x2": float(seed_gsm[1]), "x3": float(seed_gsm[2])}
        mag = {"Kp": float(kp_now) * 10.0}
        out = model.trace_field_line(X, mag, float(R0))
        if isinstance(out, dict) and "POSIT" in out:
            return np.asarray(out["POSIT"], float)
        if isinstance(out, np.ndarray):
            return out.astype(float)
    except Exception:
        pass
    # Fallback list signatures
    try:
        out = model.trace_field_line([t_py], [tuple(map(float, seed_gsm))], float(R0), [float(kp_now)*10.0])
        return np.asarray(out[0], float)
    except Exception:
        try:
            out = model.trace_field_line([t_py], [tuple(map(float, seed_gsm))], 3, float(R0), [float(kp_now)*10.0])
            return np.asarray(out[0], float)
        except Exception:
            return None

# ---------------------- Prep data & objects ----------------------

print("Reading Kp ...")
kp_series = load_kp_series(START, END)              # hourly
times = list(kp_series.index.to_pydatetime())       # python datetimes (tz-aware UTC)

print("Init IRBEM ...")
coord = Coords(verbose=False)
model = MagFields(kext=KEXT, options=[1,0,0,0,0], sysaxes=3, verbose=False)  # sysaxes=3 == GSM inside many builds

# Static Sun-fixed GSM seeds
SEEDS_GSM = make_seeds_gsm()
N_SEEDS = SEEDS_GSM.shape[0]
print(f"Seeds: {N_SEEDS} points across L={list(L_SHELLS)}")

# Pre-build Earth mesh & texture
Xe, Ye, Ze, uu, vv = make_earth_mesh(n_u=120, n_v=60, radius=1.0)  # modest resolution for speed
tex = load_texture_as_array(EARTH_TEXTURE)
earth_facecolors = colors_from_texture(tex, uu, vv)

# Pre-assign a distinct color per L-shell for the field lines (GFZ-style)
cmap_L = cm.get_cmap('viridis', len(L_SHELLS))
L_colors = cmap_L(np.linspace(0, 1, len(L_SHELLS)))[:, :3]

# --------------------------- Figure ---------------------------
fig = plt.figure(figsize=FIGSIZE)
ax = fig.add_subplot(111, projection="3d")
fig.patch.set_facecolor("black")
ax.set_facecolor("black")

def draw_static(ax):
    ax.clear()
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")
    ax.view_init(elev=CAM_ELEV, azim=CAM_AZIM)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_zlim(*ZLIM)
    try:
        ax.set_box_aspect((1,1,0.7))
    except Exception:
        pass

    # Earth
    ax.plot_surface(Xe, Ye, Ze, facecolors=earth_facecolors, linewidth=0,
                    antialiased=True, shade=False, zorder=1, alpha=EARTH_ALPHA)
    ax.plot_wireframe(Xe, Ye, Ze, rcount=10, ccount=8, color='white', alpha=0.12, linewidth=0.35, zorder=1.01)

    # Fixed dotted Earth–Sun line along –X (visual convention)
    draw_sun_earth_line_minusX(ax, L=max(XLIM[1], YLIM[1]) * 0.9)

    # Axes cosmetics
    ax.grid(False)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_edgecolor('none')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

def update(frame_idx: int):
    t = times[frame_idx]
    kp = float(kp_series.iloc[frame_idx])

    draw_static(ax)

    # Label
    ax.text2D(0.72, 0.93, t.strftime('%Y-%m-%d %H:%M UTC'),
              transform=ax.transAxes, fontsize=10, color='white',
              bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.25'))
    ax.text2D(0.72, 0.86, f"Kp = {kp:.1f}", transform=ax.transAxes,
              fontsize=10, color='yellow', bbox=dict(facecolor='black', alpha=0.45, boxstyle='round,pad=0.25'))

    # Trace each seed at this time with current Kp, keep day-side only (GSM +X)
    # NOTE: We classify day/night in GSM (physical +X = sunward), regardless of the –X visual line.
    # For speed: iterate in L-shell blocks so we can set colors once.
    for iL, Lval in enumerate(L_SHELLS):
        idx_lo = iL * N_LONG
        idx_hi = idx_lo + N_LONG
        seeds = SEEDS_GSM[idx_lo:idx_hi]          # (N_LONG,3)
        col = L_colors[iL]

        for s in seeds:
            pts_gsm = trace_field_line_safe(model, t, s, kp, R0=2.0)
            if pts_gsm is None or np.size(pts_gsm) == 0:
                continue

            # Ensure Nx3
            pts = np.asarray(pts_gsm, float)
            if pts.ndim != 2 or pts.shape[1] != 3:
                continue

            # --- Day-side filter in GSM: keep x > 0 (sunward) ---
            keep = pts[:, 0] > 0.0
            if not np.any(keep):
                continue
            pts = pts[keep]

            # Transform to GSM for plotting? Many wrappers output GEO by default.
            times_list = [t] * pts.shape[0]
            try:
                plot_pts = coord.transform(times_list, pts, "GEO", "GSM")
            except Exception:
                plot_pts = coord.transform(times_list, pts, "GSM", "GSM")

            ax.plot(plot_pts[:,0], plot_pts[:,1], plot_pts[:,2],
                    color=col, linewidth=0.6, alpha=0.9)

    # optional: faint reference axes lines in gray
    ax.plot([XLIM[0], XLIM[1]], [0,0], [0,0], color='0.4', alpha=0.2, linewidth=0.6)
    ax.plot([0,0], [YLIM[0], YLIM[1]], [0,0], color='0.4', alpha=0.2, linewidth=0.6)
    ax.plot([0,0], [0,0], [ZLIM[0], ZLIM[1]], color='0.4', alpha=0.2, linewidth=0.6)

    return ax,

# -------------------------- Animate --------------------------
print(f"Saving MP4 → {OUT}")
anim = FuncAnimation(fig, update, frames=len(times), interval=1000//FPS, blit=False)
anim.save(OUT, writer=FFMpegWriter(fps=FPS, bitrate=2000), dpi=140)
print("✅ Done.")