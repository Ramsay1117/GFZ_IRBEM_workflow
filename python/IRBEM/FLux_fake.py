# FLux_fake.py
# 3D Mirrored Flux Cloud Visualization from Real Data
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LogNorm
from datetime import datetime, timezone, timedelta
from IRBEM import MagFields, Coords

# --- CONFIGURATION ---
L_shells = np.linspace(2.0, 7.5, 40)
n_longitudes = 8
n_lat = 80
pitch_angle_index = 9  # 0-based, pick one
print(f"[INFO] Using pitch angle index {pitch_angle_index} — check log above for validity.")
flux_scatter_vmin = 1e0
flux_scatter_vmax = 1e4
alpha = 0.25
point_size = 14
marker = 'o'
earth_texture = "/Users/ramsay/Desktop/2k_earth_daymap.jpg"
draw_earth = True
mirror_octants = True
trace_system = "SM"
plot_system = "GSE"
field_model = "T89"

# --- HARD-CODED TIME ---
t0 = datetime(2025, 7, 16, 12, 0, 0, tzinfo=timezone.utc)

# --- LOAD REAL FLUX DATA ---
arase_pickle = "/Users/ramsay/IRBEM/python/arase_XEP_20250701to20250731_flux_ver4.pickle"
with open(arase_pickle, "rb") as f:
    arase_data = pickle.load(f)
arase_times = [datetime.fromordinal(int(t)) + timedelta(days=t%1) for t in arase_data["time"].flatten()]
arase_flux = arase_data["Flux"]  # (time, L, PA)
arase_flux = np.where(arase_flux > 0, arase_flux, 1e-5)

# Scan pitch angle indices for validity
print("[INFO] Scanning pitch angle indices for usable flux values:")
for pa_idx in range(arase_flux.shape[2]):
    minval = np.nanmin(arase_flux[:, :, pa_idx])
    maxval = np.nanmax(arase_flux[:, :, pa_idx])
    if maxval > 0:
        print(f"  ✅ Index {pa_idx:2d}: min={minval:.2e}, max={maxval:.2e}")
    else:
        print(f"  ❌ Index {pa_idx:2d}: all values zero or invalid.")

arase_L = np.linspace(2.0, 7.5, arase_flux.shape[1])

def get_log10_flux_Lshell(time, pitch_angle_index=9):
    # Find closest time index
    idx = np.argmin([abs((t.replace(tzinfo=timezone.utc) - time).total_seconds()) for t in arase_times])
    raw_flux = arase_flux[idx, :, pitch_angle_index]
    print(f"[DEBUG] Raw flux @ index {pitch_angle_index}: min={np.nanmin(raw_flux):.2e}, max={np.nanmax(raw_flux):.2e}")
    flux = raw_flux
    from scipy.interpolate import interp1d
    interp = interp1d(arase_L, flux, kind='linear', fill_value="extrapolate")
    flux_Lshell = interp(L_shells)
    return np.log10(flux_Lshell)

# --- DEFINE SEED POINTS ON MAGNETIC EQUATOR (SM) ---
longitudes = np.linspace(0, 2 * np.pi, n_longitudes, endpoint=False)
lambda_eq = 0.0  # radians
x_seeds, y_seeds, z_seeds = [], [], []
for L in L_shells:
    r_eq = L * np.cos(lambda_eq)**2
    for phi in longitudes:
        x_seeds.append(r_eq * np.cos(phi))
        y_seeds.append(r_eq * np.sin(phi))
        z_seeds.append(L * np.sin(lambda_eq))
x_seeds = np.array(x_seeds)
y_seeds = np.array(y_seeds)
z_seeds = np.array(z_seeds)

# --- TRACE FIELD LINES & SAMPLE ALONG EACH ---
sysaxes_dict = {"GEO": 1, "GSE": 2, "GSM": 3, "SM": 4, "MAG": 5, "GEI": 6}
mag = MagFields(
    kext=field_model,
    options=[1, 0, 0, 0, 0],
    sysaxes=sysaxes_dict[trace_system],
    verbose=False
)
coord = Coords(verbose=False)

positions = []
flux_vals = []
log10_flux_L = get_log10_flux_Lshell(t0, pitch_angle_index=pitch_angle_index)
# repeat for each longitude
log10_flux_all = np.repeat(log10_flux_L, n_longitudes)

for i, (x, y, z) in enumerate(zip(x_seeds, y_seeds, z_seeds)):
    try:
        trace_result = mag.trace_field_line(
            {"dateTime": t0, "x1": x, "x2": y, "x3": z},
            {"Kp": 3.0}
        )
        trace = np.array(trace_result["POSIT"])
        # Transform to GSE for plotting
        trace_gse = coord.transform(
            time=[t0]*len(trace),
            pos=trace,
            sysaxesIn=trace_system,
            sysaxesOut=plot_system
        )
        idxs = np.linspace(0, len(trace_gse)-1, n_lat, dtype=int)
        for idx in idxs:
            positions.append(trace_gse[idx])
            flux_vals.append(log10_flux_all[i])
    except Exception as e:
        print(f"Trace failed for seed {i}: {e}")
        continue

positions = np.array(positions)
flux_vals = np.array(flux_vals)

# --- MIRROR FLUX POINTS INTO ALL 8 OCTANTS ---
if mirror_octants:
    mirrored_pos = []
    mirrored_flux = []
    for sx in [1, -1]:
        for sy in [1, -1]:
            for sz in [1, -1]:
                for p, f in zip(positions, flux_vals):
                    mp = np.array([sx, sy, sz]) * p
                    mirrored_pos.append(mp)
                    mirrored_flux.append(f)
    positions = np.array(mirrored_pos)
    flux_vals = np.array(mirrored_flux)

# --- MASK POINTS TOO CLOSE TO EARTH OR ON DAYSIDE ---
# Remove points with |r| < 2.0, and dayside (GSE x > 0)
mask = (np.linalg.norm(positions, axis=1) >= 2.0) & (positions[:,0] <= 0)
positions = positions[mask]
flux_vals = flux_vals[mask]

# --- PLOT 3D SCATTER CLOUD IN GSE ---
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(
    positions[:,0], positions[:,1], positions[:,2],
    c=10**flux_vals,
    cmap='jet',
    norm=LogNorm(vmin=flux_scatter_vmin, vmax=flux_scatter_vmax),
    alpha=alpha,
    s=point_size,
    marker=marker,
    edgecolors='none'
)

# --- EARTH TEXTURE ---
def plot_earth_with_texture(ax, image_path, radius=1.5):
    from PIL import Image
    img = Image.open(image_path)
    img = img.resize((1024, 512))
    img = np.array(img)/255.0
    if img.shape[2] == 4:
        img = img[:,:,:3]
    u, v = np.linspace(0, 2*np.pi, img.shape[1]), np.linspace(0, np.pi, img.shape[0])
    u, v = np.meshgrid(u, v)
    x = radius * np.cos(u) * np.sin(v)
    y = radius * np.sin(u) * np.sin(v)
    z = radius * np.cos(v)
    ax.plot_surface(x, y, z, facecolors=img, rstride=1, cstride=1, antialiased=False, shade=False, zorder=10)

if draw_earth:
    plot_earth_with_texture(ax, earth_texture, radius=1.5)

# --- EARTH–SUN LINE ---
ax.plot([0, 20], [0,0], [0,0], 'y--', linewidth=2)
ax.text(9, 0, 1, 'Earth–Sun line', color='yellow')

# --- AXIS, VIEW, COLORBAR ---
ax.set_box_aspect([1,1,1])
ax.set_xlim([-15,5])
ax.set_ylim([-10,10])
ax.set_zlim([-10,10])
ax.set_axis_off()
ax.set_facecolor('black')
fig.patch.set_facecolor('black')
ax.view_init(elev=0, azim=180)  # Lock view: Sunward
cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', pad=0.1, fraction=0.05)
cbar.set_label("Flux [#/cm²/s/sr/keV] (log color scale)")

plt.title("Mirrored 3D Flux Cloud (GSE, T89, ARASE, 2025-07-16 12:00 UTC)", color='w')

# --- INTERACTIVE DEBUGGING SUPPORT ---
plt.show()