from datetime import datetime, timedelta, timezone
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.animation import FuncAnimation, FFMpegWriter
from IRBEM import MagFields, Coords
from matplotlib import colors
import matplotlib.image as mpimg
import os
from data_management.io.kp.read_kp_from_multiple_models import read_kp_from_multiple_models
import os
os.environ["RT_KP_NIEMEGK_STREAM_DIR"] = "/Users/ramsay/IRBEM/data/niemegk_kp"
os.environ["OMNI_LOW_RES_STREAM_DIR"] = "/Users/ramsay/IRBEM/data/omni_low_res"
os.environ["RT_KP_ENSEMBLE_STREAM_DIR"] = "/Users/ramsay/IRBEM/data/ensemble_kp"
os.environ["RT_KP_SWPC_STREAM_DIR"] = "/Users/ramsay/IRBEM/data/swpc_kp"
os.environ["KP_ENSEMBLE_OUTPUT_DIR"] = "/Users/ramsay/IRBEM/data/ensemble_kp"
import pandas as pd
# Time range for Kp data
start = datetime(2024, 5, 10, tzinfo=timezone.utc)
end = datetime(2024, 5, 12, tzinfo=timezone.utc)


# Read Kp data from multiple models (interpolation handled below)
kp_df = read_kp_from_multiple_models(start_time=start, end_time=end, download=True)
if not kp_df.empty:
    kp_df = kp_df.resample("1H").interpolate(method="linear")
    # --- Time Base ---
    times = list(pd.to_datetime(kp_df.index))

# Placeholder for Kp source info (update if metadata becomes available)
kp_source_info = {'model': 'default'}

# Save Kp data to CSV
save_dir = os.path.dirname(__file__)
csv_path = os.path.join(save_dir, "kp_data_reference.csv")
kp_df.to_csv(csv_path)

print(f"💾 Saved Kp data to {csv_path}")

# --- Load satellite orbit data ---
satellite_base_path = "/home/pager/FLAG_DEV/data/external_data/satellite_data_processed"

def load_satellite_data(name):
    path = os.path.join(satellite_base_path, name, f"{name.lower()}.csv")
    df = pd.read_csv(path, parse_dates=["datetime"])
    return df.sort_values("datetime").set_index("datetime")

arase_df = load_satellite_data("ARASE")
goes_df  = load_satellite_data("GOES")
poes_df  = load_satellite_data("POES")

def interpolate_satellite_positions(df, target_times):
    interp_times_ns = np.array([pd.Timestamp(t).value for t in target_times])
    def interp_column(col): return interp1d(df.index.astype(np.int64), df[col],
                                            kind='linear', bounds_error=False, fill_value='extrapolate')
    x = interp_column("x")(interp_times_ns)
    y = interp_column("y")(interp_times_ns)
    z = interp_column("z")(interp_times_ns)
    return np.column_stack([x, y, z])

arase_pos = interpolate_satellite_positions(arase_df, times)
goes_pos  = interpolate_satellite_positions(goes_df, times)
poes_pos  = interpolate_satellite_positions(poes_df, times)


# --- Satellite trail memory ---
sat_path = []

# --- Coordinate system setup ---
input_system = "GSM"  
output_system = "GEO"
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

# --- Unified Seed Points (magnetic equator rings) ---
Rs = np.array([6])  # L-shells in Re
lons = np.linspace(90, 270, 18)  # restrict to night-side (GSM negative X)
Rs, lons = np.meshgrid(Rs, lons)
pol2cart = lambda r, theta, phi: (
    r * np.sin(theta) * np.cos(phi),
    r * np.sin(theta) * np.sin(phi),
    r * np.cos(theta)
)
X_geo, Y_geo, Z_geo = pol2cart(Rs, np.deg2rad(90), np.deg2rad(lons))
Xs, Ys, _ = X_geo.copy(), Y_geo.copy(), Z_geo.copy()

# --- Plot Setup ---
fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111, projection='3d')
fig.patch.set_facecolor('black')
ax.set_facecolor('black')

def draw_static_elements(ax, frame, azim_angle):
    ax.clear()
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')

    ax.set_title(f"{input_system} → {output_system}", color='white', fontsize=8)

    ax.view_init(elev=25, azim=255)
    # Increased spatial margins for clearer structures
    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    ax.set_zlim(-6, 6)
    
    ax.grid(False)
    ax.xaxis.pane.set_visible(False)
    ax.yaxis.pane.set_visible(False)
    ax.zaxis.pane.set_visible(False)
    ax.xaxis._axinfo['grid'].update(color='black', linewidth=0)
    ax.yaxis._axinfo['grid'].update(color='black', linewidth=0)
    ax.zaxis._axinfo['grid'].update(color='black', linewidth=0)

    # --- Compute Dipole Orientation ---
    sm_z = np.array([[0, 0, 0], [0, 0, 1]])  # SM Z-axis
    dipole_times = [np.datetime64(times[frame], 's').astype('O')] * 2
    dipole_xyz = coord.transform(dipole_times, sm_z, "SM", output_system)
    dipole_dir = dipole_xyz[1] - dipole_xyz[0]
    dipole_dir /= np.linalg.norm(dipole_dir)

    # Earth texture
    texture_path = os.path.join(os.path.dirname(__file__), 'earth_texture.jpg')
    earth_texture = mpimg.imread(texture_path)
    if earth_texture.dtype == np.uint8:
        earth_texture = earth_texture.astype(np.float32) / 255.0

    # Create Earth sphere
    u, v = np.mgrid[0:2*np.pi:300j, 0:np.pi:150j]
    x0 = np.cos(u) * np.sin(v)
    y0 = np.sin(u) * np.sin(v)
    z0 = np.cos(v)

    # Earth's rotation angle (1 full rotation every 24 hours)
    spin_angle = (360 / 24) * frame  # degrees per frame (1 hour step)
    theta_spin = np.radians(spin_angle)

    # Rotation matrix around Z axis (Earth's spin axis in GEO)
    Rz = np.array([
        [np.cos(theta_spin), -np.sin(theta_spin), 0],
        [np.sin(theta_spin),  np.cos(theta_spin), 0],
        [0,                   0,                  1]
    ])

    # Apply Earth's spin to sphere coordinates
    x_spin = Rz[0, 0]*x0 + Rz[0, 1]*y0
    y_spin = Rz[1, 0]*x0 + Rz[1, 1]*y0
    z_spin = z0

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

    img_x = (u / (2 * np.pi) * earth_texture.shape[1]).astype(int)
    img_y = (v / np.pi * earth_texture.shape[0]).astype(int)
    facecolors = earth_texture[img_y % earth_texture.shape[0], img_x % earth_texture.shape[1], :3]
    ax.plot_surface(x_rot, y_rot, z_rot, facecolors=facecolors,
                    rstride=1, cstride=1, antialiased=False, shade=False)
    # Suppress axis ticks and panes for a cleaner look
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.set_edgecolor('none')
    ax.yaxis.pane.set_edgecolor('none')
    ax.zaxis.pane.set_edgecolor('none')
    # Reduce gridlines
    ax.grid(False)

    # --- Geosynchronous Orbit Ring (6.6 Re) ---
    geo_radius = 6.6
    theta = np.linspace(0, 2 * np.pi, 400)
    geo_ring = np.column_stack([
        geo_radius * np.cos(theta),
        geo_radius * np.sin(theta),
        np.zeros_like(theta)
    ])
    geo_times_ring = [np.datetime64(times[frame], 's').astype('O')] * len(geo_ring)
    if output_system != "GEO":
        geo_ring_transformed = coord.transform(geo_times_ring, geo_ring, "GEO", output_system)
    else:
        geo_ring_transformed = geo_ring

    ax.plot(geo_ring_transformed[:, 0], geo_ring_transformed[:, 1], geo_ring_transformed[:, 2],
            color='white', linestyle='--', linewidth=1, alpha=0.5)
    if frame == 0:
        ax.text(geo_ring_transformed[0, 0] + 0.3, geo_ring_transformed[0, 1], geo_ring_transformed[0, 2] + 0.2,
                'GEO Orbit', color='white', fontsize=7)

    # --- Geosynchronous satellite with dynamic angle ---
    # Advance satellite 15° per hour (1 full orbit per 24h)
    sat_angle_deg = (15 * frame) % 360
    sat_angle_rad = np.radians(sat_angle_deg)
    sat_pos = np.array([[
        geo_radius * np.cos(sat_angle_rad),
        geo_radius * np.sin(sat_angle_rad),
        0.0
    ]])
    geo_time = [np.datetime64(times[frame], 's').astype('O')]
    if output_system != "GEO":
        sat_pos = coord.transform(geo_time, sat_pos, "GEO", output_system)

    # Add satellite to global path buffer
    global sat_path
    if frame == 0:
        sat_path = [sat_pos[0]]
    else:
        sat_path.append(sat_pos[0])

    # Optionally make the satellite marker blink
    if (frame % 2) == 0:
        ax.scatter(sat_pos[0, 0], sat_pos[0, 1], sat_pos[0, 2], color='white', s=20)
    # Plot the full trail
    trail = np.array(sat_path)
    ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], color='white', linestyle=':', linewidth=0.8, alpha=0.6)
    if frame % 6 == 0:
        ax.text(sat_pos[0, 0] + 0.2, sat_pos[0, 1] + 0.2, sat_pos[0, 2] + 0.2,
                'GeoSat', color='white', fontsize=6)

def update(frame):
    # Get Kp for this frame and set maginput
    kp_now = kp_df.iloc[frame]['kp']
    print(f"[{frame+1}/{len(kp_df)}] Time = {times[frame]}, Kp = {kp_now}")
    print("▇" * (frame + 1) + f" {frame + 1}/{len(kp_df)} frames complete")
    ax.text2D(0.05, 0.92, f"Kp Index: {kp_now:.2f}", transform=ax.transAxes, fontsize=10,
              color='yellow', bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.3'))
    maginput = {'Kp': kp_now * 10}  # IRBEM expects Kp × 10
    draw_static_elements(ax, frame, azim_angle=0)

    # --- Show seed points transformed into output system ---
    seed_points = np.column_stack((X_geo.flatten(), Y_geo.flatten(), Z_geo.flatten()))
    times_seeds = [np.datetime64(times[frame], 's').astype('O')] * len(seed_points)
    if input_system == "GEO":
        transformed_seeds = coord.transform(times_seeds, seed_points, "GEO", output_system)
    else:
        transformed_seeds = coord.transform(times_seeds, seed_points, input_system, output_system)
    from matplotlib import cm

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
        times = [np.datetime64(t, 's').astype('O')] * 3
        transformed = coord.transform(times, unit_vectors, output_system, output_system)
        axis_colors = ['red', 'green', 'blue']
        axis_labels = ['X', 'Y', 'Z']
        for vec, color, label in zip(transformed, axis_colors, axis_labels):
            ax.quiver(0, 0, 0, vec[0], vec[1], vec[2], color=color, linewidth=1.5, arrow_length_ratio=0.1)
            ax.text(vec[0], vec[1], vec[2], f'{output_system}-{label}', color=color, fontsize=6)
    
    plot_single_system_axes()

    used_seed_indices = range(0, len(X_geo.flatten()), 2)
    for idx in used_seed_indices:
        x, y, z = X_geo.flatten()[idx], Y_geo.flatten()[idx], Z_geo.flatten()[idx]
        seed_trace = np.array([x, y, z])
        trace_time = [np.datetime64(t, 's').astype('O')]

        # Transform seed point to output system for highlighting
        try:
            highlighted_point = coord.transform(trace_time, np.array([[x, y, z]]), input_system, output_system)[0]
            ax.scatter(highlighted_point[0], highlighted_point[1], highlighted_point[2],
                       color='deepskyblue', s=10, alpha=0.8, edgecolors='black',
                       linewidths=0.6, marker='o', zorder=6)
        except Exception as e:
            print(f"⚠️ Failed to highlight seed point ({x:.1f}, {y:.1f}, {z:.1f}): {e}")

        X = {'dateTime': t, 'x1': float(seed_trace[0]), 'x2': float(seed_trace[1]), 'x3': float(seed_trace[2])}
        print(f"🚧 TRACE INPUT (sys={input_system}): {seed_trace}")
        # Diagnostic: print if tracing from GEO
        if input_system == "GEO":
            print(f"🧭 Tracing from GEO: {X}")
        try:
            # Print sysaxes and other diagnostics before trace call
            print(f"🔁 SYSAXES = {model.sysaxes.value}, KEXT = {model.kext.value}, X = ({X['x1']}, {X['x2']}, {X['x3']})")
            r_mag = np.linalg.norm(seed_trace)
            print(f"📍 GEO Input | X = {X} | |X| = {r_mag:.2f} Re")
            out = model.trace_field_line(X, maginput, R0=2.0)  # IRBEM returns positions in GEO
            transformed_pos = out['POSIT']
            print(f"✅ FIELD LINE LENGTH: {transformed_pos.shape[0]}")
            if transformed_pos.shape[0] < 10:
                print(f"⚠️ Skipped: too short from ({x:.1f}, {y:.1f}, {z:.1f})")
                continue
            times_irbem = [np.datetime64(t, 's').astype('O')] * transformed_pos.shape[0]
            # Transform from GEO to output_system (should always be "GEO" → output_system)
            transformed_pos = coord.transform(times_irbem, transformed_pos, "GEO", output_system)
            x_, y_, z_ = transformed_pos[:, 0], transformed_pos[:, 1], transformed_pos[:, 2]
            ax.plot(x_, y_, z_, color='yellow', linewidth=1.2, alpha=0.3)
            ax.text(x_[len(x_)//2], y_[len(y_)//2], z_[len(z_)//2],
                    f"Kp={kp_now:.1f}", fontsize=6, color='yellow', alpha=0.6)
        except Exception as e:
            print(f"⚠️ Failed field line: {e}")
            continue

    # Dipole axis (±Z_SM → output_system) on subplot
    dipole_line = np.array([[0, 0, -4], [0, 0, 4]])
    times_dipole = [np.datetime64(t, 's').astype('O')] * 2
    dipole_out = coord.transform(times_dipole, dipole_line, input_system, output_system)
    ax.plot(dipole_out[:, 0], dipole_out[:, 1], dipole_out[:, 2],
            color='magenta', linestyle='--', linewidth=1.5)
    ax.scatter(dipole_out[1, 0], dipole_out[1, 1], dipole_out[1, 2],
               color='magenta', s=40)
    ax.text(dipole_out[1, 0] + 0.2, dipole_out[1, 1] - 0.2, dipole_out[1, 2] + 0.3,
            'Dipole Axis', color='magenta', fontsize=6)
    # Dipole axis arrow to show directionality and rotation
    dipole_vector = dipole_out[1] - dipole_out[0]
    ax.quiver(dipole_out[0, 0], dipole_out[0, 1], dipole_out[0, 2],
              dipole_vector[0], dipole_vector[1], dipole_vector[2],
              color='magenta', arrow_length_ratio=0.2, linewidth=1.5, alpha=0.8)

    # Rotational axis (Z in GEO)
    rot_axis = np.array([[0, 0, -6], [0, 0, 6]])
    times_rot = [np.datetime64(t, 's').astype('O')] * 2
    rot_out = coord.transform(times_rot, rot_axis, "GEO", output_system)
    ax.plot(rot_out[:, 0], rot_out[:, 1], rot_out[:, 2],
            color='dodgerblue', linestyle='--', linewidth=2.5)
    ax.scatter(rot_out[1, 0], rot_out[1, 1], rot_out[1, 2],
               color='dodgerblue', s=40)
    ax.text(rot_out[1, 0] + 0.2, rot_out[1, 1] - 0.2, rot_out[1, 2] + 0.3,
            'Rotational Axis', color='dodgerblue', fontsize=6)
    # Rotational axis arrow to show directionality
    rot_vector = rot_out[1] - rot_out[0]
    ax.quiver(rot_out[0, 0], rot_out[0, 1], rot_out[0, 2],
              rot_vector[0], rot_vector[1], rot_vector[2],
              color='dodgerblue', arrow_length_ratio=0.2, linewidth=1.5, alpha=0.8)

    # --- Sunline (GSE → output_system) --- on subplot
    sun_vec = np.array([[0, 0, 0], [10, 0, 0]])  # Sunward in GSE
    times_sun = [np.datetime64(t, 's').astype('O')] * 2
    sun_out = coord.transform(times_sun, sun_vec, "GSE", output_system)
    ax.plot(sun_out[:, 0], sun_out[:, 1], sun_out[:, 2],
            color='orange', linestyle='-', linewidth=1.5)
    ax.scatter(sun_out[1, 0], sun_out[1, 1], sun_out[1, 2],
               color='orange', s=40)
    ax.text(sun_out[1, 0] + 0.2, sun_out[1, 1] + 0.1, sun_out[1, 2] + 0.3,
            'Sunline (to GEO)', color='orange', fontsize=6)

    # --- Static transformed GSE Sunline reference at t=0 --- on subplot
    global static_sunline
    if frame == 0:
        ref_sun_vec = np.array([[0, 0, 0], [10, 0, 0]])
        ref_time = [np.datetime64(times[0], 's').astype('O')] * 2
        static_sunline = coord.transform(ref_time, ref_sun_vec, "GSE", output_system)
    
    ax.plot(static_sunline[:, 0], static_sunline[:, 1], static_sunline[:, 2],
            color='cyan', linestyle=':', linewidth=1.5)
    ax.scatter(static_sunline[1, 0], static_sunline[1, 1], static_sunline[1, 2],
               color='cyan', s=30)
    ax.text(static_sunline[1, 0] + 0.2, static_sunline[1, 1] + 0.1, static_sunline[1, 2] + 0.2,
            'Sunline ref (GSE @ t₀)', color='cyan', fontsize=6)

    # Overlay timestamp (UTC)
    ax.text2D(0.82, 0.92, t.strftime('%Y-%m-%d %H:%M UTC'),
              transform=ax.transAxes, fontsize=9, color='white',
              bbox=dict(facecolor='black', alpha=0.6, boxstyle='round,pad=0.3'))

    # --- Plot real satellite positions ---
    for label, pos_arr, color in [("ARASE", arase_pos, 'lime'),
                                  ("GOES", goes_pos,  'deepskyblue'),
                                  ("POES", poes_pos,  'orange')]:
        pos_geo = pos_arr[frame]
        t_frame = [np.datetime64(times[frame], 's').astype('O')]
        if output_system != "GEO":
            pos_trans = coord.transform(t_frame, pos_geo[np.newaxis, :], "GEO", output_system)[0]
        else:
            pos_trans = pos_geo
        ax.scatter(*pos_trans, color=color, s=18, edgecolors='black', linewidths=0.5)
        ax.text(*(pos_trans + 0.3), label, fontsize=6, color=color)


def add_axes_inset(fig, frame_time, coord):
    ax_inset = fig.add_axes([0.78, 0.78, 0.2, 0.2], projection='3d')
    ax_inset.set_facecolor('none')
    ax_inset.set_xlim([-1, 1])
    ax_inset.set_ylim([-1, 1])
    ax_inset.set_zlim([-1, 1])
    ax_inset.axis('off')

    coord_descriptions = {
        "GEO": ["X = 0° Lon", "Y = 90° Lon", "Z = North"],
        "GSE": ["X = Sunward", "Y = duskward", "Z = North"],
        "GSM": ["X = Sunward", "Y = duskward", "Z = magnetic North"],
        "SM": ["X = SM-X", "Y = SM-Y", "Z = magnetic North"],
        "MAG": ["X = MAG-X", "Y = MAG-Y", "Z = MAG-Z"],
        "GEI": ["X = Vernal Eq", "Y = 90° ahead", "Z = North"]
    }

    labels = coord_descriptions.get(output_system, ["X", "Y", "Z"])
    colors = ['red', 'green', 'blue']
    vecs = np.eye(3)

    times = [np.datetime64(frame_time, 's').astype('O')] * 3
    transformed = coord.transform(times, vecs, output_system, output_system)

    for i in range(3):
        vec = transformed[i]
        ax_inset.quiver(0, 0, 0, vec[0], vec[1], vec[2],
                        color=colors[i], arrow_length_ratio=0.15, linewidth=2)
        ax_inset.text(vec[0]*1.1, vec[1]*1.1, vec[2]*1.1,
                      labels[i], color=colors[i], fontsize=7)

# --- Animate ---
anim = FuncAnimation(fig, update, frames=len(kp_df), interval=240)
output_filename = f"{input_system}_{output_system}_{selected_model}_{kp_source_info['model']}.mp4"
anim.save(output_filename, writer=FFMpegWriter(fps=3, bitrate=1800), dpi=100)
add_axes_inset(fig, times[0], coord)
plt.show()
