from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib import image as mpimg
from IRBEM import MagFields, Coords
import os

# ---- Configuration ----
input_system = "GSM"
output_system = "GSM"
selected_model = "T89"

# ---- IRBEM Setup ----
sysaxes_dict = {
    "GEO": 1, "GSE": 2, "GSM": 3, "SM": 4, "MAG": 5, "GEI": 6
}
model = MagFields(kext=selected_model, options=[1, 0, 0, 0, 0],
                  sysaxes=sysaxes_dict.get(input_system, 4), verbose=False)
coord = Coords(verbose=False)

# ---- Time Range ----
start_time = datetime(2024, 5, 10, 0)
end_time = datetime(2024, 5, 11, 0)
times = [start_time + timedelta(hours=i) for i in range(int((end_time - start_time).total_seconds() // 3600))]

# ---- Seed Ring ----
def generate_seed_ring(r=5.5, n=360):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = np.zeros_like(x)
    return np.column_stack((x, y, z))

# ---- Trace and Collect Points ----
def trace_donut_fieldlines(seeds, model, coord, time, input_sys, output_sys):
    traced_points = []
    for seed in seeds:
        X = {'dateTime': time, 'x1': seed[0], 'x2': seed[1], 'x3': seed[2]}
        try:
            result = model.trace_field_line(X, {'Kp': 20}, R0=2.0)['POSIT']
            # if result.shape[0] < 15:
            #     continue
            traced_points.extend(result)
        except:
            continue
    if not traced_points:
        return np.empty((0, 3))
    traced_points = np.array(traced_points)
    times_list = [np.datetime64(time, 's').astype('O')] * len(traced_points)
    return coord.transform(times_list, traced_points, "GEO", output_sys)

# ---- Flux and Alpha ----
def assign_flux_alpha(positions, time_index, total_times, alpha_scale=0.3):
    r = np.linalg.norm(positions, axis=1)
    variation = 1 + 0.5 * np.sin(2 * np.pi * time_index / total_times)
    flux = np.exp(-((r - 5.5) ** 2) / 1.3) * variation
    alpha = alpha_scale * (flux / np.max(flux))
    return flux, alpha

# ---- Generate Flux Grid ----
def generate_flux_grid(time_index, total_times):
    xg, yg, zg = np.mgrid[-8:8:200j, -8:8:200j, -6:6:160j]
    points = np.vstack([xg.ravel(), yg.ravel(), zg.ravel()]).T
    r = np.linalg.norm(points, axis=1)
    variation = 1 + 0.5 * np.sin(2 * np.pi * time_index / total_times)
    flux = np.exp(-((r - 5.5) ** 2) / 1.3) * variation
    alpha = 0.3 * (flux / np.max(flux))

    # mask out close points
    mask = r > 2
    points, flux, alpha = points[mask], flux[mask], alpha[mask]

    # apply strict sun mask
    # sun_mask = mask_points_away_from_sun(points, angle_deg=100)
    # return points[sun_mask], flux[sun_mask], alpha[sun_mask]
    print(f"Frame {time_index}: {len(points)} points after masking")
    return points, flux, alpha

# ---- Directional Mask (strict sunward exclusion) ----
def mask_points_away_from_sun(points, sun_vector=np.array([-1, 0, 0]), angle_deg=90):
    sun_vector = sun_vector / np.linalg.norm(sun_vector)
    vectors = points / np.linalg.norm(points, axis=1)[:, np.newaxis]
    dot_products = np.dot(vectors, sun_vector)
    angles = np.arccos(np.clip(dot_products, -1, 1)) * 180 / np.pi
    return angles > angle_deg

# ---- Mirror Points (all octants) ----
def mirror_all_octants(points, flux, alpha):
    signs = np.array([
        [1,  1,  1],
        [1,  1, -1],
        [1, -1,  1],
        [1, -1, -1],
        [-1,  1,  1],
        [-1,  1, -1],
        [-1, -1,  1],
        [-1, -1, -1]
    ])
    mirrored_pts, mirrored_flux, mirrored_alpha = [], [], []
    for s in signs:
        mirrored = points * s
        mask = mask_points_away_from_sun(mirrored, angle_deg=100)
        mirrored_pts.append(mirrored[mask])
        mirrored_flux.append(flux[mask])
        mirrored_alpha.append(alpha[mask])
    return (np.vstack(mirrored_pts),
            np.hstack(mirrored_flux),
            np.hstack(mirrored_alpha))

# ---- Draw Earth ----
def draw_earth(ax, time):
    texture_path = os.path.join(os.path.dirname(__file__), 'earth_texture.jpg')
    if not os.path.isfile(texture_path):
        print("⚠️ Earth texture image not found.")
        return
    texture = mpimg.imread(texture_path)
    if texture.dtype == np.uint8:
        texture = texture.astype(np.float32) / 255.0

    u, v = np.mgrid[0:2*np.pi:300j, 0:np.pi:150j]
    x0 = np.cos(u) * np.sin(v)
    y0 = np.sin(u) * np.sin(v)
    z0 = np.cos(v)

    spin_angle = (360 / 24) * ((time - times[0]).total_seconds() / 3600)
    theta_spin = np.radians(spin_angle)
    Rz = np.array([
        [np.cos(theta_spin), -np.sin(theta_spin), 0],
        [np.sin(theta_spin),  np.cos(theta_spin), 0],
        [0,                   0,                  1]
    ])
    x_spin = Rz[0, 0]*x0 + Rz[0, 1]*y0
    y_spin = Rz[1, 0]*x0 + Rz[1, 1]*y0
    z_spin = z0

    img_x = (u / (2 * np.pi) * texture.shape[1]).astype(int)
    img_y = (v / np.pi * texture.shape[0]).astype(int)
    facecolors = texture[img_y % texture.shape[0], img_x % texture.shape[1], :3]

    ax.plot_surface(x_spin, y_spin, z_spin, facecolors=facecolors,
                    rstride=1, cstride=1, antialiased=False, shade=False)

# ---- Plot Frame ----
def update(frame):
    ax.clear()
    t = times[frame]
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')
    ax.view_init(elev=20, azim=250)

    # traced = trace_donut_fieldlines(seeds, model, coord, t, input_system, output_system)
    # if traced.shape[0] == 0:
    #     return
    # flux, alpha = assign_flux_alpha(traced, frame, total_frames)
    # all_pts, all_flux, all_alpha = mirror_all_octants(traced, flux, alpha)

    all_pts, all_flux, all_alpha = generate_flux_grid(frame, total_frames)

    if all_flux.size == 0:
        return
    norm = colors.LogNorm(vmin=all_flux.min(), vmax=all_flux.max())
    ax.scatter(all_pts[:, 0], all_pts[:, 1], all_pts[:, 2],
               c=all_flux, cmap='plasma', norm=norm, alpha=all_alpha, s=6)

    draw_earth(ax, t)
    ax.plot([0, -10], [0, 0], [0, 0], color='yellow', linestyle='dotted', linewidth=1.8)
    ax.text(-10.5, 0, 0.3, 'Earth-Sun line', color='yellow', fontsize=8)

    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    ax.set_zlim(-6, 6)
    ax.set_title(f"Donut Flux Cloud\n{t.strftime('%Y-%m-%d %H:%M UTC')} | Coord: {output_system}", color='Black')
    # Disable all gridlines and 3D panes
    ax.grid(False)
    ax.xaxis.pane.set_visible(False)
    ax.yaxis.pane.set_visible(False)
    ax.zaxis.pane.set_visible(False)
    ax.xaxis._axinfo['grid'].update(color='none')
    ax.yaxis._axinfo['grid'].update(color='none')
    ax.zaxis._axinfo['grid'].update(color='none')

# ---- Setup and Run Animation ----
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
seeds = np.vstack([
    generate_seed_ring(r=3.5, n=720),
    generate_seed_ring(r=4.0, n=720),
    generate_seed_ring(r=4.5, n=720),
    generate_seed_ring(r=5.0, n=720),
    generate_seed_ring(r=5.5, n=720),
    generate_seed_ring(r=6.0, n=720),
    generate_seed_ring(r=6.5, n=720),
    generate_seed_ring(r=7.0, n=720)
])
total_frames = len(times)

anim = FuncAnimation(fig, update, frames=total_frames, interval=250)
anim.save("donut_flux_cloud_animation.mp4", writer=FFMpegWriter(fps=3, bitrate=1800), dpi=100)
plt.show()