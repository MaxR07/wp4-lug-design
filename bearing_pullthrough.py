"""Bearing and pull-through check of the back-up plate (reader 4.7 and 4.9).

Bearing:      sigma_br = P / (D2 t2) <= F_bry                    ->  t_br = P / (D2 F_bry)
Pull-through: shear on a cylinder at the inner edge of the head (reader fig. 4.7), D_fi = clearance hole
              tau = N / (pi D_fi t2) <= tau_y = F_ty / sqrt(3)    ->  t_pt = N / (pi D_fi tau_y)
Compression under the head: sigma = 4 N / (pi (D_fo^2 - D_fi^2)) <= F_bry

N is the largest |axial force| of all launch load cases, compression included (A-20). P is the largest
in-plane force. Both come from the fastener forces of backplate_sizing.py for the layout of each design.
The plate thickness t2 is the larger of t_br and t_pt, rounded up to 0.01 mm.

Ti-6Al-4V is the main design (4 x M5). Al 7075-T73 (4 x M4) is the material comparison.

    python bearing_pullthrough.py
"""
from math import ceil, pi, sqrt
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "output"

DESIGNS = {
    #               plate material and fastener of the design
    "titanium": dict(material="Ti-6Al-4V", size="M5",
                     Fty=869.5,   # tensile yield, A-basis [MPa]
                     Fbry=1179,   # bearing yield, e/D = 1.5 [MPa]
                     N=12859,     # max |axial force| per fastener, LC1 [N]
                     P=5240,      # max in-plane force per fastener, LC1 [N]
                     N_tension_LC9=12339,   # max fastener tension in the thermal hot case LC9 [N]
                     D2=5.0,      # fastener diameter [mm]
                     Dfi=5.5,     # clearance hole, ISO 273 medium [mm]
                     Dfo=8.72),   # head diameter, ISO 4762 [mm]
    "aluminium": dict(material="Al 7075-T73", size="M4",
                      Fty=434,     # tensile yield, report Table 3.4 [MPa]
                      Fbry=579,    # bearing yield, e/D = 1.5 (not in Table 3.4) [MPa]
                      N=9885, P=4773,
                      D2=4.0, Dfi=4.5, Dfo=7.22),
}


def check(d):
    tau_y = d["Fty"] / sqrt(3)
    t_br = d["P"] / (d["D2"] * d["Fbry"])
    t_pt = d["N"] / (pi * d["Dfi"] * tau_y)
    t2 = ceil(max(t_br, t_pt) * 100) / 100
    sigma = 4 * d["N"] / (pi * (d["Dfo"] ** 2 - d["Dfi"] ** 2))
    tau = d["N"] / (pi * d["Dfi"] * t2)
    sigma_br = d["P"] / (d["D2"] * t2)
    return dict(tau_y=tau_y, t_br=t_br, t_pt=t_pt, t2=t2, sigma=sigma, tau=tau, sigma_br=sigma_br,
                ms_pt=tau_y / tau - 1, ms_br=d["Fbry"] / sigma_br - 1, ms_c=d["Fbry"] / sigma - 1)


def bearing_plot(name, d, r):
    t = [0.5 + 0.02 * i for i in range(176)]
    stress = [d["P"] / (d["D2"] * ti) for ti in t]
    plt.figure(figsize=(8, 5))
    plt.plot(t, stress, label=f"Bearing stress (P = {d['P'] / 1000:.2f} kN)")
    plt.axhline(d["Fbry"], color="black", linestyle="--", label=f"Allowable = {d['Fbry']} MPa")
    plt.plot(r["t_br"], d["Fbry"], "ro", label=f"Minimum thickness = {r['t_br']:.2f} mm")
    plt.annotate(f"t = {r['t_br']:.3f} mm", (r["t_br"], d["Fbry"]), textcoords="offset points", xytext=(5, 10))
    plt.xlabel("Back-up plate thickness $t_2$ [mm]")
    plt.ylabel(r"Bearing stress $\sigma_{br}$ [MPa]")
    plt.title(f"{d['material']}, {d['size']}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    OUT.mkdir(exist_ok=True)
    plt.savefig(OUT / f"bearing_thickness_{name}.png", dpi=300)


def thermal_check(d, r):
    """Pull-through with the thermal hot case (LC9, report Ch. 5). F_DT_HOT acts on every fastener.

    Report convention (A-20): the largest |N| sets pull-through, so a negative thermal force adds to
    the largest compression. Physically, compression goes through plate-wall contact and the hot
    thermal force lowers the bolt tension, so it does not load the head against the plate. Both are printed.
    The thermal forces are for the Ti-15-3 bolt in the Ti-6Al-4V plate only.
    """
    from loads import F_DT_HOT, F_DT_COLD
    N_th = d["N"] + abs(F_DT_HOT)
    t_pt = N_th / (pi * d["Dfi"] * r["tau_y"])
    ms = r["tau_y"] / (N_th / (pi * d["Dfi"] * r["t2"])) - 1
    print(f"  Thermal hot case (LC9, F_dT = {F_DT_HOT:.1f} N per fastener, cold case {F_DT_COLD:.1f} N in orbit):")
    print(f"    report convention, |N| = {N_th:.0f} N:  t_min = {t_pt:.3f} mm,  MS at t2 = {r['t2']:.2f} mm: {ms:.4f}")
    print(f"    tension only (LC9 max tension {d['N_tension_LC9']:.0f} N): thermal force lowers it, not critical")


def main():
    for name, d in DESIGNS.items():
        r = check(d)
        print(f"{d['material']}, 4 x {d['size']}")
        print(f"  Bearing:      t_min = {r['t_br']:.3f} mm")
        print(f"  Pull-through: t_min = {r['t_pt']:.3f} mm   (tau_y = {r['tau_y']:.1f} MPa)")
        print(f"  Chosen t2     = {r['t2']:.2f} mm ({'pull-through' if r['t_pt'] > r['t_br'] else 'bearing'} governs)")
        print(f"  Pull-through: tau      = {r['tau']:.1f} MPa,  MS = {r['ms_pt']:.3f}")
        print(f"  Bearing:      sigma_br = {r['sigma_br']:.1f} MPa,  MS = {r['ms_br']:.3f}")
        print(f"  Under head:   sigma    = {r['sigma']:.1f} MPa,  MS = {r['ms_c']:.3f}")
        if "N_tension_LC9" in d:
            thermal_check(d, r)
        bearing_plot(name, d, r)
    plt.show()


if __name__ == "__main__":
    main()
