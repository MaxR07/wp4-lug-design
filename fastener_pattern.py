"""WP4 4.4 - 4.9: search fastener patterns for the lug back-up plate and pick the lightest one.

Run:   python fastener_pattern.py
       python fastener_pattern.py --w 47.5 --t1 6.5 --h 30 --L 82 --loads my_loads.csv
       python fastener_pattern.py --composite-spacing     # 4-5 D2 pitch (CFRP rule) instead of 2-3 D2
       python fastener_pattern.py --no-my --no-mx         # if My / Mx are not carried by the lug

Pattern family (as in reader Fig. 4.4): fasteners in columns on both sides of the lug flanges,
symmetric about the lug centre.
    n_cols  columns per side (1 or 2)
    n_rows  fasteners per column (1 - 6)
    D2      standard metric size (M3 - M12)
    pitch   centre-to-centre spacing (reader: 2-3 D2 metal, 4-5 D2 composite)
    e       edge distance (reader: >= 1.5 D2)
For each pattern, the loads give the fastener forces; the thinnest t2 (back-up plate) and t3 (wall)
that pass bearing and pull-through follow directly, and the total mass is
back-up plate + fasteners + local wall pad-up above the 2.5 mm shell.
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import fasteners as fs
from loads import launch_load_cases, load_cases_from_csv

OUT = Path(__file__).parent / "output"

# lug geometry from 4.3 (mm), used for the footprint the fasteners must clear
LUG_W, LUG_T1, LUG_H, LUG_L = 47.5, 6.5, 30.0, 82.0

SIZES = list(fs.FASTENERS)
N_COLS = (1, 2)
N_ROWS = (1, 2, 3, 4, 5, 6)
EDGE_FACTORS = (1.5, 2.0)
PITCH_METAL = (2.0, 2.5, 3.0)
PITCH_COMPOSITE = (4.0, 4.5, 5.0)
HEAD_CLEARANCE = 1.0e-3  # gap between the fastener head and the lug flange [m]
X_EXTRA = (0.0, 5e-3, 10e-3, 20e-3, 30e-3, 40e-3)  # extra distance of the columns from the lug [m]


@dataclass
class Config:
    size: str
    n_cols: int
    n_rows: int
    pitch_f: float
    edge_f: float
    x: np.ndarray
    z: np.ndarray
    W: float          # plate width (x) [m]
    H: float          # plate height (z) [m]
    t2: float = 0.0
    t3: float = 0.0
    t2_req: float = 0.0
    t3_req: float = 0.0
    mass: float = np.inf
    P_max: float = 0.0
    T_max: float = 0.0
    lc_P: str = ""
    lc_T: str = ""
    ms: dict = None

    @property
    def n(self):
        return len(self.x)

    @property
    def D2(self):
        return fs.FASTENERS[self.size]["d"] * 1e-3

    x_extra: float = 0.0

    def label(self):
        return (f"{self.n:>2} x {self.size:<3} ({self.n_cols} col/side x {self.n_rows} rows), "
                f"pitch {self.pitch_f:.1f}D, edge {self.edge_f:.1f}D, +{self.x_extra * 1e3:.0f} mm")


def build_pattern(size, n_cols, n_rows, pitch_f, edge_f, lug_w, lug_t1, lug_h, x_extra=0.0):
    """Fastener coordinates and plate size for one pattern (all in m).

    x_extra moves the columns further away from the lug: a longer lever arm for My
    (smaller fastener forces) at the cost of a wider, heavier plate.
    """
    f = fs.FASTENERS[size]
    D2 = f["d"] * 1e-3
    pitch, edge = pitch_f * D2, edge_f * D2
    half_lug = (lug_h + 2 * lug_t1) / 2
    # first column: clear of the flange by the washer radius + clearance, and at least one edge distance
    x1 = half_lug + max(f["washer"] * 1e-3 / 2 + HEAD_CLEARANCE, edge) + x_extra
    xs = [x1 + i * pitch for i in range(n_cols)]
    zs = [(j - (n_rows - 1) / 2) * pitch for j in range(n_rows)]
    x = np.array([s * xc for s in (-1, 1) for xc in xs for _ in zs])
    z = np.array([zc for _ in (-1, 1) for _ in xs for zc in zs])
    W = 2 * (xs[-1] + edge)
    H = max((n_rows - 1) * pitch + 2 * edge, lug_w)
    cfg = Config(size, n_cols, n_rows, pitch_f, edge_f, x, z, W, H)
    cfg.x_extra = x_extra
    return cfg


def evaluate(cfg, cases, L, plate=fs.TI6AL4V_PLATE, wall=fs.CFRP_WALL, include_My=True, include_Mx=True):
    """Fill in thicknesses, margins and mass for a pattern (worst over all load cases)."""
    f = fs.FASTENERS[cfg.size]
    D2 = cfg.D2
    D_fo_plate = f["head"] * 1e-3   # bolt head bears on the back-up plate
    D_fo_wall = f["nut"] * 1e-3     # nut bears on the inside of the wall
    P_max = T_max = -np.inf
    for lc in cases:
        F, M = fs.loads_at_plate(lc, L, include_My, include_Mx)
        r = fs.fastener_forces(cfg.x, cfg.z, D2, F, M)
        if r["P"].max() > P_max:
            P_max, cfg.lc_P = r["P"].max(), lc.name
        if r["T"].max() > T_max:
            T_max, cfg.lc_T = r["T"].max(), lc.name
    cfg.P_max, cfg.T_max = P_max, T_max
    if not np.isfinite(T_max):
        cfg.mass = np.inf  # mechanism: e.g. one row of fasteners cannot react Mx
        return cfg
    cfg.t2, cfg.t2_req = fs.required_thickness(P_max, T_max, D2, D_fo_plate, plate)
    cfg.t3, cfg.t3_req = fs.required_thickness(P_max, T_max, D2, D_fo_wall, wall)
    cfg.t3 = max(cfg.t3, fs.T_SHELL)
    ms_br2, ms_pt2 = fs.margins(P_max, T_max, D2, D_fo_plate, cfg.t2, plate)
    ms_br3, ms_pt3 = fs.margins(P_max, T_max, D2, D_fo_wall, cfg.t3, wall)
    cfg.ms = {"backplate_bearing": ms_br2, "backplate_pull_through": ms_pt2,
              "wall_bearing": ms_br3, "wall_pull_through": ms_pt3,
              "fastener_shear": fs.fastener_shear_ms(P_max, D2)}
    if cfg.ms["fastener_shear"] < 0:
        cfg.mass = np.inf  # fastener shank fails in shear; a thicker plate does not help
        return cfg

    area = cfg.W * cfg.H
    m_plate = area * cfg.t2 * plate.rho - cfg.n * np.pi * (f["hole"] * 1e-3) ** 2 / 4 * cfg.t2 * plate.rho
    m_pad = area * (cfg.t3 - fs.T_SHELL) * wall.rho
    grip = cfg.t2 + cfg.t3
    m_fast = cfg.n * np.pi * D2 ** 2 / 4 * (grip + 1.8 * D2) * fs.RHO_FASTENER  # shank + head + nut approx.
    cfg.mass = m_plate + m_pad + m_fast
    return cfg


def search(cases, L, lug_w, lug_t1, lug_h, composite_spacing=False, **kw):
    pitches = PITCH_COMPOSITE if composite_spacing else PITCH_METAL
    results, seen = [], set()
    for size in SIZES:
        for nc in N_COLS:
            for nr in N_ROWS:
                for pf in pitches:
                    for ef in EDGE_FACTORS:
                        for xe in X_EXTRA:
                            cfg = build_pattern(size, nc, nr, pf, ef, lug_w, lug_t1, lug_h, xe)
                            key = (size, round(cfg.W, 6), round(cfg.H, 6),
                                   tuple(np.round(cfg.x, 6)), tuple(np.round(cfg.z, 6)))
                            if key in seen:  # e.g. the pitch does not matter for 1 x 1 patterns
                                continue
                            seen.add(key)
                            results.append(evaluate(cfg, cases, L, **kw))
    results = [c for c in results if np.isfinite(c.mass)]
    results.sort(key=lambda c: (c.mass, c.n))
    return results


def mm(v):
    return f"{v * 1e3:.1f}"


def print_config_table(results, top=10):
    print(f"{'#':>2}  {"pattern":<62}{'W x H [mm]':>14}{'t2':>6}{'t3':>6}{'mass [g]':>10}{'min MS':>8}")
    for i, c in enumerate(results[:top], 1):
        print(f"{i:>2}  {c.label():<62}{mm(c.W) + ' x ' + mm(c.H):>14}{mm(c.t2):>6}{mm(c.t3):>6}"
              f"{c.mass * 1e3:10.1f}{min(c.ms.values()):8.2f}")


def fastener_table(cfg, cases, L, **kw):
    """Spreadsheet-style table of every fastener for the governing (bearing) load case."""
    lc = next(c for c in cases if c.name == cfg.lc_P)
    F, M = fs.loads_at_plate(lc, L, **kw)
    return lc, F, M, fs.fastener_forces(cfg.x, cfg.z, cfg.D2, F, M)


def write_outputs(results, best, lc, r, top=10):
    OUT.mkdir(exist_ok=True)
    with open(OUT / "fastener_forces.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["fastener", "x_mm", "z_mm", "dx_mm", "dz_mm", "r_mm", "F_x_direct_N", "F_z_direct_N",
                     "F_x_My_N", "F_z_My_N", "P_inplane_N", "T_Fy_N", "T_Mx_N", "T_Mz_N", "T_total_N"])
        for i in range(len(r["x"])):
            wr.writerow([i + 1, *(f"{r[k][i] * 1e3:.2f}" for k in ("x", "z", "dx", "dz", "r")),
                         *(f"{r[k][i]:.2f}" for k in ("F_x_direct", "F_z_direct", "F_x_M", "F_z_M", "P",
                                                       "T_Fy", "T_Mx", "T_Mz", "T"))])

    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Lightest fastener patterns for the back-up plate (worst of all load cases).}",
             r"\label{tab:fastener_configs}", r"\begin{tabular}{rlrrrrr}", r"\toprule",
             r"\# & Pattern & $W \times H$ [mm] & $t_2$ [mm] & $t_3$ [mm] & Mass [g] & min MS \\", r"\midrule"]
    for i, c in enumerate(results[:top], 1):
        lines.append(rf"{i} & {c.n}$\times${c.size}, {c.n_cols}$\times${c.n_rows} per side, "
                     rf"$s={c.pitch_f:.1f}D_2$, $e={c.edge_f:.1f}D_2$ & {mm(c.W)} $\times$ {mm(c.H)} & "
                     rf"{mm(c.t2)} & {mm(c.t3)} & {c.mass * 1e3:.1f} & {min(c.ms.values()):.2f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_fastener_configs.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = [r"\begin{table}[H]", r"\centering",
             rf"\caption{{Fastener forces for the selected pattern, load case {lc.name}.}}",
             r"\label{tab:fastener_forces}", r"\begin{tabular}{rrrrrrr}", r"\toprule",
             r"\# & $x_i$ [mm] & $z_i$ [mm] & $r_i$ [mm] & $P_i$ [N] & $F_{y,i}$ [N] & $\sigma_{br,2}$ [MPa] \\",
             r"\midrule"]
    for i in range(len(r["x"])):
        sig = fs.bearing_stress(r["P"][i], best.D2, best.t2) / 1e6
        lines.append(rf"{i + 1} & {r['x'][i] * 1e3:.1f} & {r['z'][i] * 1e3:.1f} & {r['r'][i] * 1e3:.1f} & "
                     rf"{r['P'][i]:.1f} & {r['T'][i]:.1f} & {sig:.1f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_fastener_forces.tex").write_text("\n".join(lines), encoding="utf-8")

    names = {"backplate_bearing": "Back-up plate bearing", "backplate_pull_through": "Back-up plate pull-through",
             "wall_bearing": "Vehicle wall bearing", "wall_pull_through": "Vehicle wall pull-through", "fastener_shear": "Fastener shank shear"}
    lines = [r"\begin{table}[H]", r"\centering", r"\caption{Margins of safety of the selected fastener pattern.}",
             r"\label{tab:fastener_ms}", r"\begin{tabular}{lr}", r"\toprule", r"Failure mode & MS \\", r"\midrule"]
    lines += [rf"{names[k]} & {v:.3f} \\" for k, v in best.ms.items()]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_fastener_ms.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="WP4 4.4-4.9 fastener pattern search")
    ap.add_argument("--w", type=float, default=LUG_W, help="lug flange width w [mm]")
    ap.add_argument("--t1", type=float, default=LUG_T1, help="lug flange thickness t1 [mm]")
    ap.add_argument("--h", type=float, default=LUG_H, help="gap between flanges h [mm]")
    ap.add_argument("--L", type=float, default=LUG_L, help="pin centre height above the wall [mm]")
    ap.add_argument("--loads", help="CSV with design load cases at the pin centre (see README)")
    ap.add_argument("--composite-spacing", action="store_true", help="use the 4-5 D2 pitch rule")
    ap.add_argument("--no-my", action="store_true", help="My not carried by the lug / back-up plate")
    ap.add_argument("--no-mx", action="store_true", help="Mx not carried by the lug / back-up plate")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-size", default="M3", choices=SIZES, help="smallest fastener size allowed")
    ap.add_argument("--max-fasteners", type=int, default=99, help="largest number of fasteners allowed")
    a = ap.parse_args()

    cases = load_cases_from_csv(a.loads) if a.loads else launch_load_cases()
    L = a.L / 1e3
    kw = dict(include_My=not a.no_my, include_Mx=not a.no_mx)
    results = search(cases, L, a.w / 1e3, a.t1 / 1e3, a.h / 1e3, a.composite_spacing, **kw)
    results = [c for c in results
               if SIZES.index(c.size) >= SIZES.index(a.min_size) and c.n <= a.max_fasteners]
    if not results:
        raise SystemExit("No pattern passes all checks; relax --min-size / --max-fasteners or widen the search.")

    print(f"Lug footprint {a.h + 2 * a.t1:.1f} x {a.w:.1f} mm, L = {a.L:.1f} mm, {len(cases)} load cases, "
          f"My {'on' if kw['include_My'] else 'off'}, Mx {'on' if kw['include_Mx'] else 'off'}, "
          f"pitch rule {'composite 4-5' if a.composite_spacing else 'metal 2-3'} D2")
    print(f"Back-up plate: {fs.TI6AL4V_PLATE.name};  wall: {fs.CFRP_WALL.name} (shell {mm(fs.T_SHELL)} mm)\n")
    print_config_table(results, a.top)
    print("\nLightest pattern per fastener size:")
    print_config_table([next(c for c in results if c.size == s) for s in SIZES
                        if any(c.size == s for c in results)], len(SIZES))

    best = results[0]
    lc, F, M, r = fastener_table(best, cases, L, **kw)
    print(f"\nSelected: {best.label()}")
    print(f"  plate {mm(best.W)} x {mm(best.H)} mm, t2 = {mm(best.t2)} mm (needs {mm(best.t2_req)}), "
          f"t3 = {mm(best.t3)} mm (needs {mm(best.t3_req)}), mass = {best.mass * 1e3:.1f} g")
    print(f"  max in-plane load P = {best.P_max:.1f} N ({best.lc_P}), "
          f"max tension = {best.T_max:.1f} N ({best.lc_T})")
    for k, v in best.ms.items():
        print(f"  MS {k:<24} = {v:7.3f}")
    print(f"\nFastener forces, {lc.name}: loads at the plate F = {np.round(F, 1)} N, M = {np.round(M, 1)} Nm")
    print(f"  c.g. = ({mm(r['x_cg'])}, {mm(r['z_cg'])}) mm, M_cgy = {r['M_cgy']:.1f} Nm")
    print(f"{'#':>3}{'x':>8}{'z':>8}{'r':>8}{'Fx/n':>9}{'Fz/n':>9}{'F_My,x':>9}{'F_My,z':>9}{'P_i':>9}{'T_i':>9}")
    for i in range(best.n):
        print(f"{i + 1:>3}{r['x'][i] * 1e3:8.1f}{r['z'][i] * 1e3:8.1f}{r['r'][i] * 1e3:8.1f}"
              f"{r['F_x_direct'][i]:9.1f}{r['F_z_direct'][i]:9.1f}{r['F_x_M'][i]:9.1f}{r['F_z_M'][i]:9.1f}"
              f"{r['P'][i]:9.1f}{r['T'][i]:9.1f}")

    write_outputs(results, best, lc, r, a.top)
    print(f"\nTables written to {OUT}")


if __name__ == "__main__":
    main()
