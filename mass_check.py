"""Mass check of the back-up plate sizing (verification of the minimum-area assumption).

backplate_sizing.py picks the smallest fastener diameter that passes, which gives the smallest
plate area. A larger diameter, however, also makes the plate thinner (bearing, reader 4.7) and the
fasteners heavier. This script compares the total mass of the plate and the fasteners for the
chosen standard size and the next larger sizes.

Method (per standard size D2, positions from corner_layout in backplate_sizing.py):
    bearing (reader 4.7):      t_br = max P_i / (D2 sigma_br,allow)      P_i: in-plane force on fastener i
    pull-through (reader 4.9): t_pt = max |N_i| / (pi D_fi tau_y)        D_fi: inner edge of the head
                               shear on a cylinder at the inboard edge of the head (reader fig. 4.7), taken
                               as the clearance hole D_h. tau_y = F_ty / sqrt(3) (reader eq. 4.8). |N_i|
                               includes compression, as loads towards the wall count as pull-out (A-20).
    plate thickness:           t2 = max(t_br, t_pt)
    plate mass:                m_plate = rho_plate (W H - 4 pi D_h^2 / 4) t2
    fastener mass (bolt + nut, 4 of each):
        m_f = 4 [rho_b (pi/4 D2^2 l + pi/4 d_k^2 k) + rho_n (sqrt(3)/2 s^2 - pi/4 D2^2) m]
        with bolt length l = t2 + t_wall + m + 2 P   (grip + nut + two threads protruding)
Head (d_k, k = D2) from ISO 4762, nut (width across flats s, height m) from the DIN 934 table,
clearance hole D_h from ISO 273, coarse pitch P from ISO 261. Washers are ignored.

Run:
    python mass_check.py                                   # Ti-15-3 bolts, steel nuts, as in the report
    python mass_check.py --bearing 579 --fty 386           # other plate material: F_bry and F_ty [MPa]
    python mass_check.py --material "Al 7075-T6" --nut-rho 2810
    python mass_check.py --sigma-y 385 --rho 2810 --nut-rho 2810   # any other bolt material
"""
import argparse

import numpy as np

import backplate_sizing as bp
import fasteners as fs
from loads import launch_load_cases

PITCH_ISO261 = {"M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0, "M8": 1.25, "M10": 1.5, "M12": 1.75}
# DIN 934 hexagon nuts: width across flats s and height m [mm]
NUT_DIN934 = {"M3": (5.5, 2.4), "M4": (7.0, 3.2), "M5": (8.0, 4.0), "M6": (10.0, 5.0), "M8": (13.0, 6.5),
              "M10": (17.0, 8.0), "M12": (19.0, 10.0)}

RHO_PLATE = 4430        # Ti-6Al-4V back-up plate [kg/m^3]
RHO_NUT = 7850          # steel nut (DIN 934, class 10.9) [kg/m^3]
T_WALL = 2.5e-3         # spacecraft wall thickness [m]
SIGMA_BR = 1179e6       # bearing yield allowable of the plate, F_bry at e/D = 1.5 (Ti-6Al-4V, A-basis) [Pa]
F_TY_PLATE = 869.5e6    # tensile yield of the plate (Ti-6Al-4V, A-basis), as in the pull-through section [Pa]
TAU_PT = F_TY_PLATE / np.sqrt(3)   # shear yield of the plate for pull-through (reader eq. 4.8) [Pa]


def mass_of_size(size, cases, sigma_y, rho_b, rho_n=RHO_NUT, rho_p=RHO_PLATE, sigma_br=SIGMA_BR,
                 tau_pt=TAU_PT, t_wall=T_WALL, n=4, geo=None, L=None, **kw):
    """Plate thickness and masses for one standard size. geo = (lug w, t1, h) and L in m (default: the
    report lug); kw: include_My / include_Mx as in backplate_sizing."""
    f = fs.FASTENERS[size]
    D = f["d"] * 1e-3
    geo = geo or (bp.LUG_W * 1e-3, bp.LUG_T1 * 1e-3, bp.LUG_H * 1e-3)
    L = bp.LUG_L * 1e-3 if L is None else L
    x, z, W, H = bp.corner_layout(n, D, geo)

    V_max = N_max = 0.0
    for lc in cases:
        F, M = fs.loads_at_plate(lc, L, **kw)
        r = fs.fastener_forces(x, z, D, F, M)
        V_max = max(V_max, float(r["P"].max()))
        N_max = max(N_max, float(np.abs(r["T"]).max()))   # tension and compression (A-20)
    Q, _ = bp.critical_load(x, z, cases, L, **kw)
    ms = sigma_y * np.pi * D ** 2 / 4 / Q - 1

    d_k, D_h = f["head"] * 1e-3, f["hole"] * 1e-3
    s, m_nut_h = (v * 1e-3 for v in NUT_DIN934[size])
    t_br = V_max / (D * sigma_br)
    t_pt = N_max / (np.pi * D_h * tau_pt)          # shear cylinder at the inner edge of the head
    t2 = max(t_br, t_pt)
    m_plate = rho_p * (W * H - n * np.pi / 4 * D_h ** 2) * t2

    length = t2 + t_wall + m_nut_h + 2 * PITCH_ISO261[size] * 1e-3
    v_bolt = np.pi / 4 * D ** 2 * length + np.pi / 4 * d_k ** 2 * D
    v_nut = (np.sqrt(3) / 2 * s ** 2 - np.pi / 4 * D ** 2) * m_nut_h
    m_f = n * (rho_b * v_bolt + rho_n * v_nut)     # n bolts and n nuts
    return dict(size=size, W=W, H=H, V=V_max, N=N_max, t_br=t_br, t_pt=t_pt, t2=t2, l=length,
                m_plate=m_plate, m_f=m_f, m_tot=m_plate + m_f, ms=ms)


def main():
    ap = argparse.ArgumentParser(description="Total mass of back-up plate and fasteners per fastener size")
    ap.add_argument("--material", choices=list(bp.MATERIALS), default="Ti-15-3", help="bolt material")
    ap.add_argument("--sigma-y", type=float, help="bolt yield strength [MPa] (overrides --material)")
    ap.add_argument("--rho", type=float, help="bolt density [kg/m^3] (overrides --material)")
    ap.add_argument("--nut-rho", type=float, default=RHO_NUT, help="nut density [kg/m^3], default steel")
    ap.add_argument("--plate-rho", type=float, default=RHO_PLATE, help="plate density [kg/m^3]")
    ap.add_argument("--bearing", type=float, default=SIGMA_BR / 1e6, help="bearing allowable of the plate [MPa]")
    ap.add_argument("--fty", type=float, default=F_TY_PLATE / 1e6,
                    help="tensile yield of the plate [MPa]; pull-through uses tau_y = F_ty / sqrt(3)")
    ap.add_argument("--extra", type=int, default=2, help="number of larger sizes to compare (default 2)")
    a = ap.parse_args()

    sigma_y, rho_b = bp.MATERIALS[a.material]
    sigma_y = a.sigma_y * 1e6 if a.sigma_y else sigma_y
    rho_b = a.rho if a.rho else rho_b
    cases = launch_load_cases()

    geo = (bp.LUG_W * 1e-3, bp.LUG_T1 * 1e-3, bp.LUG_H * 1e-3)
    d = bp.solve_direct(4, sigma_y, 1.0, cases, bp.LUG_L * 1e-3, geo)
    if d is None:
        raise SystemExit("No fastener size up to M12 passes.")
    sizes = list(fs.FASTENERS)
    i0 = sizes.index(d.size)
    sizes = sizes[i0:i0 + 1 + a.extra]

    rows = [mass_of_size(s, cases, sigma_y, rho_b, a.nut_rho, a.plate_rho, a.bearing * 1e6, a.fty * 1e6 / np.sqrt(3))
            for s in sizes]
    print(f"Bolt: sigma_y = {sigma_y / 1e6:.0f} MPa, rho = {rho_b:.0f} kg/m^3; nut rho = {a.nut_rho:.0f}; "
          f"plate rho = {a.plate_rho:.0f}; sigma_br,allow = {a.bearing:.0f} MPa; tau_y = {a.fty / np.sqrt(3):.0f} MPa\n")
    print(f"{'size':<5}{'W x H [mm]':>13}{'V_max':>8}{'N_max':>8}{'t_br':>6}{'t_pt':>6}{'t2':>6}"
          f"{'l':>6}{'plate[g]':>10}{'fast.[g]':>10}{'total[g]':>10}{'MS':>8}")
    for r in rows:
        print(f"{r['size']:<5}{r['W'] * 1e3:7.1f} x{r['H'] * 1e3:5.1f}{r['V']:8.0f}{r['N']:8.0f}"
              f"{r['t_br'] * 1e3:6.2f}{r['t_pt'] * 1e3:6.2f}{r['t2'] * 1e3:6.2f}{r['l'] * 1e3:6.1f}"
              f"{r['m_plate'] * 1e3:10.1f}{r['m_f'] * 1e3:10.1f}{r['m_tot'] * 1e3:10.1f}{r['ms']:8.3f}")
    best = min(rows, key=lambda r: r["m_tot"])
    print(f"\nLightest: {best['size']} ({best['m_tot'] * 1e3:.1f} g)"
          + ("  -> the minimum-area design is also the lightest" if best["size"] == d.size else ""))

    bp.OUT.mkdir(exist_ok=True)
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Mass of the back-up plate and fasteners for the selected and the next larger fastener sizes.}",
             r"\label{tab:mass_check}", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Size & $t_2$ [mm] & $W \times H$ [mm] & $m_{bp}$ [g] & $m_f$ [g] & $m_{tot}$ [g] \\",
             r"\midrule"]
    for r in rows:
        lines.append(f"{r['size']} & {r['t2'] * 1e3:.2f} & {r['W'] * 1e3:.1f} $\\times$ {r['H'] * 1e3:.1f} & "
                     f"{r['m_plate'] * 1e3:.1f} & {r['m_f'] * 1e3:.1f} & {r['m_tot'] * 1e3:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (bp.OUT / "tab_mass_check.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"Table written to {bp.OUT / 'tab_mass_check.tex'}")


if __name__ == "__main__":
    main()
