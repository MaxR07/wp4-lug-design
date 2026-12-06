"""WP4 task 4.3: size the solar-array lug (D1, w, t1) with Bruhn D1.13, yield as failure condition.

Run:  python design_lug.py
Writes LaTeX tables and a CSV to ./output/ and prints a summary.

Choices made here (see the assumptions in the report):
- Single lug with two flanges (clevis); each flange takes half of Fy and Fz.
- My and Mz are reacted as a force couple between the two flanges (F1 = M / d, d = h + t1).
  Mx is assumed to be carried, as the reader instructs.
- Bruhn's ultimate equations are used with F_ty instead of F_tu (yield design).
- Axial loads towards the wall (compression) are treated like pull-out loads (conservative).
- Round-ended flange: e = w / 2.
- One flange carries all of Fx in out-of-plane bending (conservative); arm L = p = 82 mm.
- Design loads already contain f_d = 1.8975 (includes the 1.15 fitting factor), so no extra factor.
- Digitised Bruhn curves; Ti-6Al-4V uses the steel curves (see bruhn_curves.py).
"""
import csv
from pathlib import Path

import numpy as np

import lug
from bruhn_curves import kbry, kt, kty
from loads import F_D, design_load_cases
from materials import MATERIALS, TI6AL4V

# ------------------------------------------------------------------ design inputs
H_GAP = 0.030      # gap between flanges = system tang thickness + clearance [m]  (TO CONFIRM)
L_ARM = 0.082      # flange root to pin centre, = p from section 4.1 [m]
D1_MIN = 0.005     # smallest pin diameter considered [m]

# search grid [m]
D1_GRID = np.arange(D1_MIN, 0.0301, 0.0005)
W_GRID = np.arange(0.0075, 0.1501, 0.0005)
T1_GRID = np.arange(0.001, 0.0401, 0.0005)
WD_RANGE = (1.5, 5.0)   # W/D limits of Fig. D1.12 (and e/D >= 0.75)
TD_MIN = 0.06           # lowest t/D curve in Fig. D1.14

OUT = Path(__file__).parent / "output"


def optimise(mat, cases, h=H_GAP, L=L_ARM, fx_one_flange=True):
    """Lightest geometry on the grid with all MS >= 0. Returns (D1, w, t1, mass, ms, gov) or None."""
    D1, w, t1 = np.meshgrid(D1_GRID, W_GRID, T1_GRID, indexing="ij")
    ok = (w / D1 >= WD_RANGE[0]) & (w / D1 <= WD_RANGE[1]) & (t1 / D1 >= TD_MIN)
    D1, w, t1 = D1[ok], w[ok], t1[ok]
    ms, gov = lug.check(D1, w, t1, mat, cases, h, L, fx_one_flange=fx_one_flange)
    feasible = ms["min"] >= 0
    if not feasible.any():
        return None
    m = np.where(feasible, lug.mass(D1, w, t1, L, mat, h=h), np.inf)
    i = int(np.argmin(m))
    for name, v, grid in (("D1", D1[i], D1_GRID), ("w", w[i], W_GRID), ("t1", t1[i], T1_GRID)):
        if np.isclose(v, grid[0]) or np.isclose(v, grid[-1]):
            print(f"  WARNING: optimum {name} = {mm(v)} mm lies on the edge of the search grid")
    return D1[i], w[i], t1[i], m[i], {k: v[i] for k, v in ms.items()}, {k: v[i] for k, v in gov.items()}


def no_moment_cases(cases):
    """Same load cases with My, Mz removed (i.e. if HDRMs/other supports take them)."""
    from loads import LoadCase
    return [LoadCase(c.name, c.F, np.array([c.M[0], 0.0, 0.0])) for c in cases]


def mm(x):
    return f"{x * 1e3:.1f}"


def describe(D1, w, t1, mat, cases, h=H_GAP, L=L_ARM):
    """Print geometry ratios, Bruhn factors and all margins for one geometry."""
    ms, gov = lug.check(D1, w, t1, mat, cases, h, L)
    m = float(lug.mass(D1, w, t1, L, mat, h=h))
    ar = float(lug.aav_over_abr(D1, w))
    print(f"  D1 = {mm(D1)} mm, w = {mm(w)} mm, t1 = {mm(t1)} mm, e = {mm(w / 2)} mm, "
          f"mass (2 flanges + pin) = {m * 1e3:.1f} g")
    print(f"  W/D = {w / D1:.2f}, e/D = {w / 2 / D1:.2f}, t/D = {t1 / D1:.3f}, Aav/Abr = {ar:.3f}")
    if not WD_RANGE[0] <= w / D1 <= WD_RANGE[1] or ar > 1.4:
        print("  NOTE: outside the plotted range of a Bruhn curve; value clamped to the curve end")
    print(f"  Kt = {float(kt(w / D1)):.3f}, Kbry = {float(kbry(w / 2 / D1, t1 / D1)):.3f}, "
          f"Kty = {float(kty(ar)):.3f}")
    for k in ("lug_oblique", "root_bending_Fx", "root_combined", "pin_shear"):
        print(f"  MS {k:<17} = {float(ms[k]):7.3f}   (governing {cases[int(gov[k])].name})")


def main(cases=None):
    OUT.mkdir(exist_ok=True)
    cases = cases or design_load_cases()

    # ---------------------------------------------------------------- loads on the lug
    print(f"Design factor f_d = {F_D:.4f}; flange gap h = {mm(H_GAP)} mm; arm L = {mm(L_ARM)} mm\n")
    print("Net in-plane load and flange loads (initial t1 = 10 mm for d = h + t1):")
    print(f"{'LC':<5}{'P [N]':>9}{'angle_y':>9}{'Fy_A':>9}{'Fz_A':>9}{'Fy_B':>9}{'Fz_B':>9}{'P_fl,max':>10}")
    load_rows = []
    for lc in cases:
        P, ang = lug.net_load(lc)
        (fyA, fzA), (fyB, fzB), _ = lug.flange_loads(lc, H_GAP, 0.010)
        pmax = max(np.hypot(fyA, fzA), np.hypot(fyB, fzB))
        load_rows.append((lc.name, P, ang, fyA, fzA, fyB, fzB, pmax))
        print(f"{lc.name:<5}{P:9.1f}{ang:9.1f}{fyA:9.1f}{fzA:9.1f}{fyB:9.1f}{fzB:9.1f}{pmax:10.1f}")

    # ---------------------------------------------------------------- baseline design
    res = optimise(TI6AL4V, cases)
    if res is None:
        raise SystemExit("No feasible design on the grid; widen the grid.")
    D1, w, t1, m, ms, gov = res
    print(f"\nLightest feasible design, {TI6AL4V.name}:")
    describe(D1, w, t1, TI6AL4V, cases)

    # ---------------------------------------------------------------- sensitivity to h and to My
    print("\nSensitivity of the optimum to the flange gap h and to whether the lug carries My/Mz:")
    print(f"{'case':<26}{'h [mm]':>8}{'D1':>7}{'w':>7}{'t1':>7}{'mass [g]':>10}")
    sens_rows = []
    for label, cs in (("My, Mz on lug", cases), ("My, Mz not on lug", no_moment_cases(cases))):
        for h in (0.010, 0.020, 0.030, 0.040, 0.060, 0.080):
            r = optimise(TI6AL4V, cs, h=h)
            if r is None:
                print(f"{label:<26}{mm(h):>8}   no feasible design on grid")
                continue
            sens_rows.append((label, h, *r[:4]))
            print(f"{label:<26}{mm(h):>8}{mm(r[0]):>7}{mm(r[1]):>7}{mm(r[2]):>7}{r[3] * 1e3:10.1f}")
            if label.startswith("My, Mz not"):
                break  # h has almost no effect without the moment couple

    # ---------------------------------------------------------------- material comparison (prep for 4.13)
    print("\nMaterial comparison (same loads and h):")
    mat_rows = []
    for name, mat in MATERIALS.items():
        r = optimise(mat, cases)
        if r is None:
            print(f"  {name:<10} no feasible design on grid")
            continue
        mat_rows.append((name, *r[:4], r[4]["min"]))
        print(f"  {name:<10} D1 = {mm(r[0])}, w = {mm(r[1])}, t1 = {mm(r[2])} mm, "
              f"mass = {r[3] * 1e3:.1f} g, min MS = {r[4]['min']:.3f}")

    write_outputs(load_rows, (D1, w, t1, m, ms, gov), cases, mat_rows)
    print(f"\nTables written to {OUT}")


def write_outputs(load_rows, design, cases, mat_rows, h=None):
    D1, w, t1, m, ms, gov = design
    h = H_GAP if h is None else h
    with open(OUT / "lug_loads.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["LC", "P_N", "angle_to_y_deg", "Fy_A_N", "Fz_A_N", "Fy_B_N", "Fz_B_N", "P_flange_max_N"])
        wr.writerows([[r[0], *(f"{v:.2f}" for v in r[1:])] for r in load_rows])

    names = {"lug_oblique": "Lug, oblique load (Bruhn D1.13)",
             "root_bending_Fx": "Flange root, bending from $F_x$",
             "root_combined": "Flange root, combined stress",
             "pin_shear": "Pin, double shear"}
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Lug design (4.3): final dimensions and margins of safety against yield.}",
             r"\label{tab:lug_design}", r"\begin{tabular}{lr}", r"\toprule",
             r"Parameter & Value \\", r"\midrule",
             rf"$D_1$ [mm] & {mm(D1)} \\", rf"$w$ [mm] & {mm(w)} \\", rf"$t_1$ [mm] & {mm(t1)} \\",
             rf"$h$ [mm] & {mm(h)} \\", rf"Mass, two flanges and pin [g] & {m * 1e3:.1f} \\", r"\midrule",
             r"Failure mode & MS (governing LC) \\", r"\midrule"]
    lines += [rf"{names[k]} & {ms[k]:.3f} ({cases[gov[k]].name}) \\" for k in names]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_lug_design.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Net in-plane load on the lug and resulting flange loads per load case.}",
             r"\label{tab:lug_loads}", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"LC & $P$ [N] & $\theta_y$ [deg] & $F_{y,A}$ [N] & $F_{z,A}$ [N] & $P_{fl,max}$ [N] \\",
             r"\midrule"]
    lines += [rf"{r[0]} & {r[1]:.1f} & {r[2]:.1f} & {r[3]:.1f} & {r[4]:.1f} & {r[7]:.1f} \\" for r in load_rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_lug_loads.tex").write_text("\n".join(lines), encoding="utf-8")

    if not mat_rows:
        return
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Lightest lug design per material.}", r"\label{tab:lug_materials}",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Material & $D_1$ [mm] & $w$ [mm] & $t_1$ [mm] & Mass [g] & min MS \\", r"\midrule"]
    lines += [rf"{r[0]} & {mm(r[1])} & {mm(r[2])} & {mm(r[3])} & {r[4] * 1e3:.1f} & {r[5]:.3f} \\"
              for r in mat_rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_lug_materials.tex").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="WP4 4.3 lug sizing")
    ap.add_argument("--check", nargs=3, type=float, metavar=("D1", "W", "T1"),
                    help="only check this geometry (mm) instead of optimising")
    ap.add_argument("--material", default="Ti-6Al-4V", choices=list(MATERIALS))
    ap.add_argument("--h", type=float, help="flange gap h in mm (default %.0f)" % (H_GAP * 1e3))
    ap.add_argument("--loads", help="CSV with design load cases (columns: name,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm); "
                                    "default: the 8 launch cases and 2 thermal cases from loads.py")
    args = ap.parse_args()
    if args.h is not None:
        H_GAP = args.h / 1e3
    from loads import load_cases_from_csv
    user_cases = load_cases_from_csv(args.loads) if args.loads else design_load_cases()
    if args.check:
        D1_, w_, t1_ = (v / 1e3 for v in args.check)
        print(f"{MATERIALS[args.material].name}, h = {mm(H_GAP)} mm, L = {mm(L_ARM)} mm, "
              f"{len(user_cases)} load cases")
        describe(D1_, w_, t1_, MATERIALS[args.material], user_cases, h=H_GAP)
    else:
        main(user_cases)
