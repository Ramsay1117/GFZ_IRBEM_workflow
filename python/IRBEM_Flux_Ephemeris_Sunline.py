from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, FFMpegWriter
from IRBEM import MagFields, Coords
import matplotlib.image as mpimg
import pandas as pd
import os

from skyfield.api import load
from data_management.io.kp.read_kp_from_multiple_models import read_kp_from_multiple_models

# --- Time range for Kp data ---
start = datetime(2024, 5, 10, tzinfo=timezone.utc)
end = datetime(2024, 5, 12, tzinfo=timezone.utc)
kp_df = read_kp_from_multiple_models(start_time=start, end_time=end, download=True)
if not kp_df.empty:
    kp_df = kp_df.resample("1H").interpolate(method="linear")

# --- Ephemeris setup for Sun-Earth vector ---
ts = load.timescale()
planets = load('de421.bsp')
earth = planets['earth']
sun = planets['sun']

# --- Coordinate systems ---
input_system = "GSM"
output_system = "GSE"
coord = Coords(verbose=True)
valid_coords = ["GEO", "GSE", "GSM", "SM", "MAG", "GEI"]
if input_system not in valid_coords or output_system not in valid_coords:
    raise ValueError(f"Invalid coordinate system: {input_system} or {output_system}")

# --- Magnetic field model setup ---
selected_model = "T89"
sysaxes_dict = {"GEO": 1, "GSE": 2, "GSM": 3, "SM": 4, "MAG": 5, "GEI": 6}
model = MagFields(kext=selected_model, options=[1, 0, 0, 0, 0],
                  sysaxes=sysaxes_dict[input_system], verbose=False)

# --- Sunline computation using Skyfield ---
def compute_sunline_ephemeris(t_datetime):
    t_sf = ts.utc(t_datetime.year, t_datetime.month, t_datetime.day,
                  t_datetime.hour, t_datetime.minute)
    sun_pos = sun.at(t_sf).observe(earth).position.km / 6371.0  # km → Re
    vec = np.array([[0, 0, 0], sun_pos])
    times_sun = [t_datetime] * 2
    return coord.transform(times_sun, vec, "GSE", output_system)

# --- Plot Setup ---
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')
fig.patch.set_facecolor('black')
ax.set_facecolor('black')
ax.view_init(elev=20, azim=200)
ax.set_xlim([-8, 8])
ax.set_ylim([-8, 8])
ax.set_zlim([-6, 6])
ax.axis('off')

# --- Earth texture ---
texture_path = os.path.join(os.path.dirname(__file__), 'earth_texture.jpg')
earth_texture = mpimg.imread(texture_path)
if earth_texture.dtype == np.uint8:
    earth_texture = earth_texture.astype(np.float32) / 255.0

u, v = np.mgrid[0:2*np.pi:300j, 0:np.pi:150j]
x = np.cos(u) * np.sin(v)
y = np.sin(u) * np.sin(v)
z = np.cos(v)
img_x = (u / (2 * np.pi) * earth_texture.shape[1]).astype(int)
img_y = (v / np.pi * earth_texture.shape[0]).astype(int)
facecolors = earth_texture[img_y % earth_texture.shape[0], img_x % earth_texture.shape[1], :3]
ax.plot_surface(x, y, z, facecolors=facecolors, rstride=1, cstride=1,
                antialiased=False, shade=False)

# --- Static Sunline using Ephemeris ---
frame_time = kp_df.index[0].to_pydatetime()
sunline = compute_sunline_ephemeris(frame_time)
ax.plot(sunline[:, 0], sunline[:, 1], sunline[:, 2],
        color='orange', linestyle='-', linewidth=2)
ax.scatter(sunline[1, 0], sunline[1, 1], sunline[1, 2], color='orange', s=60)
ax.text(sunline[1, 0], sunline[1, 1], sunline[1, 2] + 0.4,
        'Sun Direction (ephem)', color='orange', fontsize=9)

plt.title(f"Earth and Ephemeris-based Sunline in {output_system}", color='white')
plt.show()