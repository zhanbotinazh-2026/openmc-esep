import os
import openmc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

xs_path = os.path.abspath("endfb-vii.1-hdf5/cross_sections.xml")
if os.path.exists(xs_path):
    os.environ["OPENMC_CROSS_SECTIONS"] = xs_path

water = openmc.Material(name="Су (H2O)")
water.add_element("H", 2.0)
water.add_element("O", 1.0)
water.set_density("g/cm3", 1.0)

lead = openmc.Material(name="Қорғасын (Pb)")
lead.add_element("Pb", 1.0)
lead.set_density("g/cm3", 11.34)

materials = openmc.Materials([water, lead])
materials.export_to_xml()

x0 = openmc.XPlane(x0=0.0, boundary_type="vacuum")
x1 = openmc.XPlane(x0=5.0)
x2 = openmc.XPlane(x0=10.0, boundary_type="vacuum")
y_min = openmc.YPlane(y0=-5.0, boundary_type="reflective")
y_max = openmc.YPlane(y0=5.0, boundary_type="reflective")
z_min = openmc.ZPlane(z0=-5.0, boundary_type="reflective")
z_max = openmc.ZPlane(z0=5.0, boundary_type="reflective")

cell_water = openmc.Cell(
    name="Су қабаты",
    fill=water,
    region=+x0 & -x1 & +y_min & -y_max & +z_min & -z_max,
)
cell_lead = openmc.Cell(
    name="Қорғасын қабаты",
    fill=lead,
    region=+x1 & -x2 & +y_min & -y_max & +z_min & -z_max,
)

geometry = openmc.Geometry([cell_water, cell_lead])
geometry.export_to_xml()

plot = openmc.Plot()
plot.filename = "neytron_2d_model"
plot.width = (12.0, 12.0)
plot.pixels = (400, 400)
plot.color_by = "material"
plot.colors = {water: "dodgerblue", lead: "slategray"}
plots = openmc.Plots([plot])
plots.export_to_xml()
openmc.plot_geometry()

source = openmc.IndependentSource()
source.space = openmc.stats.Point((0.1, 0.0, 0.0))
source.angle = openmc.stats.Monodirectional((1.0, 0.0, 0.0))
source.energy = openmc.stats.Discrete([2.0e6], [1.0])

settings = openmc.Settings()
settings.run_mode = "fixed source"
settings.batches = 20
settings.particles = 5000
settings.source = source
settings.export_to_xml()

mesh = openmc.RegularMesh()
mesh.dimension = [20, 1, 1]
mesh.lower_left = [0.0, -5.0, -5.0]
mesh.upper_right = [10.0, 5.0, 5.0]

tally = openmc.Tally(name="Нейтрон ағыны")
tally.filters = [openmc.MeshFilter(mesh)]
tally.scores = ["flux"]
tallies = openmc.Tallies([tally])
tallies.export_to_xml()

openmc.run()

sp = openmc.StatePoint("statepoint.20.h5")
t = sp.get_tally(name="Нейтрон ағыны")
flux = t.mean.flatten()
err = t.std_dev.flatten()
x_mid = np.linspace(0.25, 9.75, 20)
material_label = ["Су (H2O)" if x < 5.0 else "Қорғасын (Pb)" for x in x_mid]

df = pd.DataFrame({
    "x_ортасы_см": np.round(x_mid, 2),
    "Қабат": material_label,
    "Нейтрон_ағыны": np.round(flux, 5),
    "Қателік_pm": np.round(err, 5),
})

print("\n=== НЕЙТРОН АҒЫНЫНЫҢ КЕСТЕСІ ===")
print(df.to_string(index=False))
df.to_csv("neytron_keste.csv", index=False)

plt.figure(figsize=(8, 5))
plt.errorbar(
    x_mid,
    flux,
    yerr=err,
    fmt="-o",
    color="darkblue",
    ecolor="crimson",
    capsize=3,
    label="Нейтрон ағыны",
)
plt.axvline(5.0, color="darkgreen", linestyle="--", label="Шекара: Су | Қорғасын (5 см)")
plt.title("Қабырға қалыңдығы бойынша нейтрон ағынының өзгеруі (2 МэВ)")
plt.xlabel("Қабырға қалыңдығы x (см)")
plt.ylabel("Нейтрон ағыны")
plt.grid(True, linestyle=":")
plt.legend()
plt.tight_layout()
plt.savefig("neytron_grafik.png", dpi=150)

print("\nДайын! Файлдар тізімінен neytron_2d_model.png, neytron_grafik.png және neytron_keste.csv файлдарын аш.")