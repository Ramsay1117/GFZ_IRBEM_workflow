import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import medfilt

# Load Skyfield-generated data
data = np.load("GOES_13_2024-04-23.npz")
positions = data["positions"]  # shape: (N, 3) = [lon, lat, alt]
timestamps = data["times"]

# --- Step 1: Unwrap longitudes ---
longitudes_rad = np.deg2rad(positions[:, 0])
longitudes_unwrapped_rad = np.unwrap(longitudes_rad)
positions[:, 0] = np.rad2deg(longitudes_unwrapped_rad)

# --- Step 2: Smooth altitude with median filter (in km) ---
positions[:, 2] = medfilt(positions[:, 2], kernel_size=5)

# --- Step 3: Convert spherical to Cartesian in Earth radii ---
R_earth_km = 6371.0
r_km = R_earth_km + positions[:, 2]  # altitudes in km
lon_rad = np.deg2rad(positions[:, 0])
lat_rad = np.deg2rad(positions[:, 1])

x = r_km * np.cos(lat_rad) * np.cos(lon_rad) / R_earth_km
y = r_km * np.cos(lat_rad) * np.sin(lon_rad) / R_earth_km
z = r_km * np.sin(lat_rad) / R_earth_km

# --- Step 4: Save cleaned .npz ---
np.savez("GOES_13_cleaned_cartesian.npz", x=x, y=y, z=z, times=timestamps)
print("✅ Cleaned orbit saved as GOES_13_cleaned_cartesian.npz")

# --- Step 5: Optional inspection plot ---
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot(x, y, z, color='lime', linewidth=1)
ax.set_title("GOES-13 Orbit (Corrected + Smoothed)", color='white')
ax.set_facecolor('black')
fig.patch.set_facecolor('black')
ax.tick_params(colors='white')
ax.set_xlabel("X (Re)", color='white')
ax.set_ylabel("Y (Re)", color='white')
ax.set_zlabel("Z (Re)", color='white')
plt.show()