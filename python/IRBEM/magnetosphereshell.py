import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import colors
from IRBEM import MagFields

# Initialize IRBEM model
model = MagFields(kext="T89", options=[0, 0, 0, 0, 0], verbose=False)
maginput = {'Kp': 2}

# Create 3D plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Set black background
ax.set_facecolor('black')         # Plot pane
fig.patch.set_facecolor('black')  # Full figure background
ax.tick_params(colors='white')    # Tick labels
ax.xaxis.label.set_color('white')
ax.yaxis.label.set_color('white')
ax.zaxis.label.set_color('white')
ax.title.set_color('white')

# Earth sphere in blue
u, v = np.mgrid[0:2*np.pi:50j, 0:np.pi:25j]
x_sphere = np.cos(u) * np.sin(v)
y_sphere = np.sin(u) * np.sin(v)
z_sphere = np.cos(v)
ax.plot_surface(x_sphere, y_sphere, z_sphere, color='blue', alpha=0.3)

# Lat/Lon starting grid for field line tracing
lats = np.linspace(-60, 60, 10)    # degrees
lons = np.linspace(0, 360, 20)     # degrees

# Loop over field lines
for lat in lats:
    for lon in lons:
        X = {
            'dateTime': '2024-04-23T12:00:00',
            'x1': 2.5,  # radial distance in Re
            'x2': lat,  # latitude
            'x3': lon   # longitude
        }

        try:
            out = model.trace_field_line(X, maginput)
            pos = out['POSIT']
            Bmag = np.array(out['blocal'])

            if np.nanmin(Bmag) < 5 or np.nanmax(Bmag) > 1000:
                continue  # Skip noisy/flat lines

            x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
            norm = colors.Normalize(vmin=10, vmax=300)
            ax.plot(x, y, z, color=plt.cm.plasma(norm(Bmag[0])), linewidth=1.5)
        except:
            continue  # skip failed traces

# Set 3D axes and view
ax.set_xlabel('X (Re)')
ax.set_ylabel('Y (Re)')
ax.set_zlabel('Z (Re)')
ax.set_title('Magnetosphere Field Lines (IRBEM Model)')

ax.set_box_aspect([1, 1, 1])
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)
ax.set_zlim(-5, 5)

plt.tight_layout()
plt.show()