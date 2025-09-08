from IdealNeutronEOS import IdealNeutronEOS  # or if in same file, just instantiate
from TOV_solver import integrate_TOV        # replace with your actual solver
import matplotlib.pyplot as plt

eos = IdealNeutronEOS()

# Pressure range (Pa)
central_pressures = np.logspace(32, 35, 50)

masses = []
radii = []

for Pc in central_pressures:
    try:
        radius, mass = integrate_TOV(Pc, eos)
        masses.append(mass / 1.9885e30)   # Convert kg → M_sun
        radii.append(radius / 1000)       # Convert m → km
    except Exception as e:
        print(f"Failed at Pc={Pc:.2e}: {e}")

plt.plot(radii, masses, label="Ideal Neutron Gas")
plt.xlabel("Radius [km]")
plt.ylabel("Mass [$M_\odot$]")
plt.title("Mass-Radius Relation for Ideal Neutron Gas")
plt.grid(True)
plt.legend()
plt.show()