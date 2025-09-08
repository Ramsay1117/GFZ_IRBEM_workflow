import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from datetime import datetime, timezone
from IRBEM import MagFields, Coords # Import necessary modules
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import Normalize
import matplotlib.image as mpimg
import os
from matplotlib.animation import FuncAnimation, FFMpegWriter
import pickle
from matplotlib import cm

# Minimal setup
model = MagFields(kext="T89", options=[1, 0, 0, 0, 0], sysaxes=4)  # SM

# Generate seed points in L–MLT
L_vals = np.linspace(3, 6.5, 10)
MLT_vals = np.linspace(0, 24, 10)
phi_vals = MLT_vals / 24.0 * 2 * np.pi
seeds = []

for L in L_vals:
    for phi in phi_vals:
        x = L * np.cos(phi)
        y = L * np.sin(phi)
        z = 0.0
        seeds.append([x, y, z])
seeds = np.array(seeds)

fig_seed = plt.figure()
ax_seed = fig_seed.add_subplot(111, projection='3d')
ax_seed.scatter(seeds[:,0], seeds[:,1], seeds[:,2], c='cyan')
ax_seed.set_title("Initial Seed Points (Pre-tracing)")
plt.show()

flux_values = None
flux_path = os.path.join(os.path.dirname(__file__), "arase_XEP_20250701to20250731_flux_ver4.pickle")
try:
    with open(flux_path, "rb") as f:
        flux_data = pickle.load(f)
    print("✅ Flux data loaded successfully. Keys:", flux_data.keys())
except FileNotFoundError:
    print(f"⚠️ Flux data file not found at {flux_path}. Using dummy values.")
    flux_data = {"Flux": np.ones((25, len(seeds)))}

flux_values = flux_data["Flux"][0]
if flux_values.ndim > 1:
    flux_values = flux_values[0]  # Ensure 1D shape
if flux_values.shape[0] < seeds.shape[0]:
    print(f"⚠️ Flux count {flux_values.shape[0]} doesn't match seed count {seeds.shape[0]}. Tiling.")
    flux_values = np.tile(flux_values, int(np.ceil(seeds.shape[0] / flux_values.shape[0])))[:seeds.shape[0]]
elif flux_values.shape[0] > seeds.shape[0]:
    print(f"⚠️ Flux count {flux_values.shape[0]} exceeds seed count {seeds.shape[0]}. Truncating.")
    flux_values = flux_values[:seeds.shape[0]]

# Load MLT data
mlt_path = os.path.join(os.path.dirname(__file__), "arase_XEP_20250701to20250731_mlt_n4_4_T89_ver4.pickle")
try:
    with open(mlt_path, "rb") as f:
        mlt_data = pickle.load(f)
    print("✅ MLT data loaded successfully. Keys:", mlt_data.keys())
except FileNotFoundError:
    print(f"⚠️ MLT data file not found at {mlt_path}. No MLT modulation will be applied.")
    mlt_data = None

# Normalize flux for first frame
flux = np.log10(flux_values + 1e-6)
norm = Normalize(vmin=np.min(flux), vmax=np.max(flux))
alphas = norm(flux)

# Plot
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection="3d")
ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.set_zlim(-6, 6)

 # Earth texture
texture_path = os.path.join(os.path.dirname(__file__), 'earth_texture.jpg')
earth_texture = mpimg.imread(texture_path)
if earth_texture.dtype == np.uint8:
    earth_texture = earth_texture.astype(np.float32) / 255.0
earth_radius = 1.0
u, v = np.linspace(0, 2 * np.pi, 100), np.linspace(0, np.pi, 50)
u, v = np.meshgrid(u, v)
x_earth = earth_radius * np.cos(u) * np.sin(v)
y_earth = earth_radius * np.sin(u) * np.sin(v)
z_earth = earth_radius * np.cos(v)

ax.plot_surface(x_earth, y_earth, z_earth, rstride=1, cstride=1,
                facecolors=earth_texture, linewidth=0, antialiased=False, shade=False, zorder=0)

ax.set_facecolor("black")
fig.patch.set_facecolor("black")
ax.grid(False)
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

scatters = []

def update(frame):
    print(f"📽️ Frame {frame}: Using flux index {frame % len(flux_data['Flux'])}")
    flux_values = flux_data["Flux"][frame % len(flux_data["Flux"])]
    print(f"🧪 Flux frame shape: {flux_values.shape}")
    if flux_values.ndim > 1:
        flux_values = flux_values[0]
    if flux_values.shape[0] < seeds.shape[0]:
        flux_values = np.tile(flux_values, int(np.ceil(seeds.shape[0] / flux_values.shape[0])))[:seeds.shape[0]]
    elif flux_values.shape[0] > seeds.shape[0]:
        flux_values = flux_values[:seeds.shape[0]]

    for coll in list(ax.collections):
        coll.remove()

    # Trace field lines for this frame
    points = []
    flux_per_point = []
    raw_time = flux_data["time"][frame % len(flux_data["time"])]
    if isinstance(raw_time, np.ndarray):
        raw_time = raw_time.item()

    import datetime
    if isinstance(raw_time, float) or isinstance(raw_time, np.float64):
        # Assuming MATLAB datenum format
        time_for_frame = datetime.datetime.fromordinal(int(raw_time)) + datetime.timedelta(days=raw_time % 1) - datetime.timedelta(days=366)
    else:
        from dateutil import parser
        time_for_frame = parser.parse(str(raw_time))
    for i, pt in enumerate(seeds):
        try:
            trace = model.trace_field_line({
                "dateTime": time_for_frame.isoformat(),
                "x1": float(pt[0]), "x2": float(pt[1]), "x3": float(pt[2])
            }, maginput={"Kp": 2})
        except Exception as e:
            print(f"❌ Error tracing field line for seed {i}: {e}")
            continue
        if "POSIT" in trace:
            sampled = trace["POSIT"][::5]
            if len(sampled) == 0:
                print(f"⚠️ No field line returned for seed {i} at frame {frame}")
            points.extend(sampled)
            flux_per_point.extend([flux_values[i]] * len(sampled))
    points = np.array(points)
    flux_per_point = np.array(flux_per_point)

    # Apply mirroring
    xyz_cloud = []
    flux_cloud = []
    for x in [-1, 1]:
        for y in [-1, 1]:
            for z in [-1, 1]:
                xyz_cloud.append(points * [x, y, z])
                flux_cloud.append(flux_per_point)
    xyz_cloud = np.vstack(xyz_cloud)
    flux_cloud = np.concatenate(flux_cloud)

    flux = np.log10(flux_cloud + 1e-6)
    norm = Normalize(vmin=np.min(flux), vmax=np.max(flux))

    if mlt_data is not None and "MLT" in mlt_data:
        mlt_val = mlt_data["MLT"][frame % len(mlt_data["MLT"]), 0]
        mlt_factor = np.cos((mlt_val - 12) * np.pi / 12)**2
        flux *= mlt_factor

    colors = cm.plasma(norm(flux))
    alphas = np.clip(norm(flux), 0, 1)
    colors[:, -1] = alphas * 0.9

    scatter = ax.scatter(xyz_cloud[:, 0], xyz_cloud[:, 1], xyz_cloud[:, 2],
                         c=colors, s=6)
    ax.plot([0, 8], [0, 0], [0, 0], color="yellow", linestyle="--", linewidth=2)
    return [scatter]

ani = FuncAnimation(fig, update, frames=25, interval=200, blit=False)
writer = FFMpegWriter(fps=5)
ani.save("donut_flux_animation.mp4", writer=writer, dpi=200)
plt.show()