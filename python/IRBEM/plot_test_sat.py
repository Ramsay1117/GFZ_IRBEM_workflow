import pyvista as pv

plotter = pv.Plotter(window_size=(800, 600))
plotter.set_background("black")
sphere = pv.Sphere()
plotter.add_mesh(sphere, color='skyblue')
plotter.show()