import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from IRBEM import MagFields

# Initialize IRBEM
model = MagFields(options=[0, 0, 0, 0, 0], verbose=True)

# Input position and time
input_pos = {
    'x1': 6.0,       # Radial distance from Earth's center (Re)
    'x2': 0.0,       # Latitude (deg)
    'x3': 0.0,       # Longitude (deg)
    'dateTime': '2024-06-01T12:00:00'
}
# Magnetic field model input (Kp index)
maginput = {
    'Kp': 2.0
}

# Trace the magnetic field line
trace_output = model.trace_field_line(input_pos, maginput)

# Extract positions
POSIT = np.array(trace_output['POSIT'])
x, y, z = POSIT[:, 0], POSIT[:, 1], POSIT[:, 2]

# Plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Earth
u, v = np.mgrid[0:2*np.pi:100j, 0:np.pi:100j]
earth_x = np.cos(u)*np.sin(v)
earth_y = np.sin(u)*np.sin(v)
earth_z = np.cos(v)
ax.plot_surface(earth_x, earth_y, earth_z, color='blue', alpha=0.3)

# Magnetic field line
ax.plot(x, y, z, color='red', linewidth=2)

# Labels and aspect
ax.set_xlabel('X (Re)')
ax.set_ylabel('Y (Re)')
ax.set_zlabel('Z (Re)')
ax.set_title("Magnetic Field Line traced with IRBEM")
ax.set_box_aspect([1,1,1])

plt.show()