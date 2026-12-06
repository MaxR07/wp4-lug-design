"""Back-up plate and fastener sizing with Mohr's circle + von Mises (WP4 reader 4.4 - 4.8).

Method
------
n fasteners (default 4) sit at the corners of the back-up plate, where the lever arms for the
moments are largest. At every fastener the joint carries an in-plane shear force V_i (from Fx, Fz
and My, reader 4.6) and a normal force N_i (from Fy, Mx and Mz, reader 4.8). Only tension loads the
fastener: N+ = max(N, 0). Over the fastener cross-section A = pi D^2 / 4 this gives
        tau = V / A          sigma = N+ / A
Mohr's circle (plane stress, sigma_3 = 0):
        centre C = sigma / 2,   radius R = sqrt((sigma/2)^2 + tau^2)
        sigma_1 = C + R,        sigma_2 = C - R  (<= 0),   tau_max = R
von Mises:
        sigma_vm = sqrt(sigma_1^2 - sigma_1 sigma_2 + sigma_2^2) = sqrt(sigma^2 + 3 tau^2) <= sigma_y / SF
Tresca (--criterion tresca, for comparison): sigma_1 - sigma_2 = sqrt(sigma^2 + 4 tau^2).

Positions (they depend on D):
        z = w/2 - 1.5 D                   (rows at the plate edge; the plate is as tall as the lug)
        x = (h + 2 t1)/2 + 1.5 D          (columns as close to the lug as the clearance allows)
All fasteners have the same area, so the strength condition is written in forces,
        pi D^2 / 4 * sigma_y / SF = max over fasteners and load cases of sqrt((N+)^2 + 3 V^2),
and solved for D by bisection. The result is rounded up to the next standard size (M3 - M12)
and checked again at that size.

Run:
    python backplate_sizing.py                          # Ti-15-3, 4 fasteners (the design in the report)
    python backplate_sizing.py --material "Al 7075-T6" --n 8
    python backplate_sizing.py --criterion tresca       # same, checked with Tresca
"""
import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import fasteners as fs
from loads import launch_load_cases, load_cases_from_csv

OUT = Path(__file__).parent / "output"

# lug geometry from 4.3 (mm): the fasteners must clear the flanges
LUG_W, LUG_T1, LUG_H, LUG_L = 47.5, 6.5, 30.0, 82.0

# Candidate materials: tensile yield strength [Pa] and density [kg/m^3].
# Typical room-temperature tensile yield strengths.
MATERIALS = {
    "Al 2024-T3":       (324e6, 2780),
    "Al 7075-T6":       (469e6, 2810),
    "Al 7075-T73":      (434e6, 2810),   # report Table 3.4 (material comparison)
    "Stainless A2-70":  (450e6, 7900),
    "Steel 8.8":        (640e6, 7850),
    "Ti-6Al-4V":        (827e6, 4430),
    "A286":             (585e6, 7920),
    "Steel 10.9":       (940e6, 7850),
    "Ti-15-3":          (985e6, 4760),   # Ti-15V-3Cr-3Sn-3Al, aged, 0.2 % proof stress
    "Inconel 718":      (1034e6, 8190),
    "Steel 12.9":       (1100e6, 7850),
}

PITCH = 2.0      # minimum column pitch, in D (reader 4.4: 2-3 D for a metal plate)
EDGE = 1.5       # edge distance, in D (reader 4.4: at least 1.5 D)
SIZES = list(fs.FASTENERS)


# ------------------------------------------------------------------ failure criterion
CRITERION = "von_mises"                         # "von_mises" (default) or "tresca"
SHEAR_WEIGHT = {"von_mises": 3.0, "tresca": 4.0}  # k in sqrt(sigma^2 + k tau^2)
CRITERION_NAME = {"von_mises": "von Mises", "tresca": "Tresca"}


def k_shear():
    return SHEAR_WEIGHT[CRITERION]


# ------------------------------------------------------------------ Mohr's circle
@dataclass
class Mohr:
    sigma: float   # normal stress [Pa] (tension +)
    tau: float     # shear stress [Pa]

    @property
    def centre(self):
        return self.sigma / 2

    @property
    def radius(self):
        return float(np.hypot(self.sigma / 2, self.tau))

    @property
    def sigma_1(self):
        return self.centre + self.radius

    @property
    def sigma_2(self):
        return self.centre - self.radius

    @property
    def tau_max(self):
        return self.radius

    @property
    def tresca(self):
        """Tresca equivalent stress: largest difference of the principal stresses (sigma_3 = 0)."""
        return max(self.sigma_1 - self.sigma_2, abs(self.sigma_1), abs(self.sigma_2))

    @property
    def von_mises(self):
        """von Mises equivalent stress from the principal stresses (sigma_3 = 0)."""
        s1, s2 = self.sigma_1, self.sigma_2
        return float(np.sqrt(s1 ** 2 - s1 * s2 + s2 ** 2))

    @property
    def equivalent(self):
        """Equivalent stress for the active criterion (CRITERION)."""
        return self.von_mises if CRITERION == "von_mises" else self.tresca


# ------------------------------------------------------------------ fastener positions
def corner_layout(n, D, geo, pitch_f=PITCH, edge_f=EDGE):
    """n fasteners (multiple of 4) at the corners of the plate: two rows at z = +-(H/2 - e) and
    n/4 columns per side, starting as close to the lug flanges as the clearance allows.
    geo = (lug_w, lug_t1, lug_h) in m. Returns the coordinates x, z and the plate size W, H."""
    lug_w, lug_t1, lug_h = geo
    pitch, edge = pitch_f * D, edge_f * D
    half_lug = (lug_h + 2 * lug_t1) / 2
    x1 = half_lug + max(edge, D + 1e-3)     # clear the flange by the edge distance (at least ~washer radius + 1 mm)
    xs = [x1 + i * pitch for i in range(n // 4)]
    H = max(pitch + 2 * edge, lug_w)        # at least as tall as the lug
    zs = [-(H / 2 - edge), H / 2 - edge]    # rows at the plate edge
    x = np.array([s * xc for s in (-1, 1) for xc in xs for _ in zs])
    z = np.array([zc for _ in (-1, 1) for _ in xs for zc in zs])
    W = 2 * (xs[-1] + edge)
    return x, z, W, H


def critical_load(x, z, cases, L, include_My=True, include_Mx=True):
    """Q = max over fasteners and load cases of sqrt(N^2 + k V^2), with N = tension only (k: criterion).

    Compression (N < 0) goes through contact between plate and wall, not through the fastener.
    Returns Q and the details (load case name, fastener index, V, N) of the critical point.
    """
    best = (-1.0, None)
    for lc in cases:
        F, M = fs.loads_at_plate(lc, L, include_My, include_Mx)
        r = fs.fastener_forces(x, z, 1.0, F, M)       # area cancels for equal fasteners
        V = r["P"]
        N = np.maximum(r["T"], 0.0)
        q = np.sqrt(N ** 2 + k_shear() * V ** 2)
        i = int(np.argmax(q))
        if q[i] > best[0]:
            best = (float(q[i]), dict(lc=lc.name, i=i, V=float(V[i]), N=float(N[i]), forces=r))
    return best


# ------------------------------------------------------------------ the direct solve
@dataclass
class Design:
    n_cols: int                  # columns per side
    D_req: float = np.nan        # continuous required diameter [m]
    size: str = ""
    D: float = np.nan            # diameter used [m]
    x: np.ndarray = field(default=None, repr=False)
    z: np.ndarray = field(default=None, repr=False)
    W: float = np.nan
    H: float = np.nan
    Q: float = np.nan
    crit: dict = field(default=None, repr=False)
    sigma_y_req: float = np.nan

    @property
    def n(self):
        return 4 * self.n_cols

    @property
    def area(self):
        return self.W * self.H

    @property
    def row_pitch(self):
        """Distance between the two rows, in units of D."""
        zs = np.unique(np.round(self.z, 9))
        return float(np.min(np.diff(zs)) / self.D) if len(zs) > 1 else np.nan

    def label(self):
        return f"{self.n} x {self.size} at the corners ({self.n_cols} column(s) per side, 2 rows)"


def solve_direct(n, sigma_y, sf, cases, L, geo, **kw):
    """Material and number of fasteners fixed: solve the strength equation for the diameter.

        pi D^2 / 4 * sigma_y / SF = Q(D) = max sqrt((N+)^2 + k V^2)

    One equation, one unknown (D): solved by bisection, then rounded up to a standard size and
    checked again at that size (the positions change with D).
    """
    if n % 4 or n < 4:
        raise ValueError("n must be a multiple of 4 (fasteners at the corners)")

    def f(D):
        x, z, _, _ = corner_layout(n, D, geo)
        return np.pi * D ** 2 / 4 * sigma_y / sf - critical_load(x, z, cases, L, **kw)[0]

    lo, hi = 0.5e-3, 40e-3
    if f(hi) < 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    d = Design(n // 4)
    d.D_req = hi
    for size in SIZES:                       # smallest standard size that passes at its own positions
        if fs.FASTENERS[size]["d"] * 1e-3 < d.D_req - 1e-9:
            continue
        d.size, d.D = size, fs.FASTENERS[size]["d"] * 1e-3
        d.x, d.z, d.W, d.H = corner_layout(n, d.D, geo)
        d.Q, d.crit = critical_load(d.x, d.z, cases, L, **kw)
        d.sigma_y_req = sf * d.Q / (np.pi * d.D ** 2 / 4)
        if d.sigma_y_req <= sigma_y:
            return d
    return None


def hand_estimate(d, cases, L, sigma_y, sf, include_My=True, include_Mx=True):
    """Closed-form check for the 4-fastener corner layout (conservative: absolute values added).
    Only exact for one column per side; with more columns the inner ones have shorter lever arms.

        N = (|Fy| + |Mx|/z + |Mz|/x) / n,   V = (sqrt(Fx^2 + Fz^2) + |My|/r) / n,   r = sqrt(x^2 + z^2)
        r_req = sqrt(SF sqrt(N^2 + k V^2) / (pi sigma_y))
    Uses the worst value of every load term over all load cases.
    """
    x, z = float(np.max(np.abs(d.x))), float(np.max(np.abs(d.z)))
    Fs = [fs.loads_at_plate(lc, L, include_My, include_Mx) for lc in cases]
    Fy = max(abs(F[1]) for F, _ in Fs)
    Fxz = max(np.hypot(F[0], F[2]) for F, _ in Fs)
    Mx = max(abs(M[0]) for _, M in Fs)
    My = max(abs(M[1]) for _, M in Fs)
    Mz = max(abs(M[2]) for _, M in Fs)
    N = (Fy + Mx / z + Mz / x) / d.n
    V = (Fxz + My / np.hypot(x, z)) / d.n
    Q = np.sqrt(N ** 2 + k_shear() * V ** 2)
    return dict(x=x, z=z, N=N, V=V, Q=Q, r_req=np.sqrt(sf * Q / (np.pi * sigma_y)))

def pitch_note(d):
    """Note when the rows at the plate edges are further apart than the reader's 2-3 D guideline."""
    if np.isfinite(d.row_pitch) and d.row_pitch > 3.0 + 1e-9:
        return f"row pitch {d.row_pitch:.1f} D is above the reader's 2-3 D range (rows placed at the plate edges)"
    return ""


# ------------------------------------------------------------------ reporting
def mm(v):
    return f"{v * 1e3:.2f}"


def mohr_of(d):
    A = np.pi * d.D ** 2 / 4
    return Mohr(d.crit["N"] / A, d.crit["V"] / A)


def print_mohr(d, sigma_y, sf):
    m = mohr_of(d)
    print(f"  Critical point: fastener {d.crit['i'] + 1}, load case {d.crit['lc']}: "
          f"V = {d.crit['V']:.1f} N (shear), N = {d.crit['N']:.1f} N (tension)")
    print(f"  A = pi r^2 = {np.pi * d.D ** 2 / 4 * 1e6:.2f} mm^2  ->  sigma = {m.sigma / 1e6:.1f} MPa, "
          f"tau = {m.tau / 1e6:.1f} MPa")
    print(f"  Mohr's circle: centre = {m.centre / 1e6:.1f} MPa, radius = {m.radius / 1e6:.1f} MPa, "
          f"sigma_1 = {m.sigma_1 / 1e6:.1f}, sigma_2 = {m.sigma_2 / 1e6:.1f} MPa, tau_max = {m.tau_max / 1e6:.1f} MPa")
    if CRITERION == "von_mises":
        print(f"  von Mises: sqrt(sigma_1^2 - sigma_1 sigma_2 + sigma_2^2) = sqrt(sigma^2 + 3 tau^2) = "
              f"{m.von_mises / 1e6:.1f} MPa   (Tresca would give {m.tresca / 1e6:.1f} MPa)")
    else:
        print(f"  Tresca: sigma_1 - sigma_2 = {m.tresca / 1e6:.1f} MPa   (von Mises would give {m.von_mises / 1e6:.1f} MPa)")
    print(f"  required sigma_y = SF x {m.equivalent / 1e6:.1f} = {sf * m.equivalent / 1e6:.1f} MPa")
    if sigma_y:
        print(f"  MS = sigma_y / (SF x sigma_eq) - 1 = {sigma_y / (sf * m.equivalent) - 1:.3f}")


def print_coordinates(d):
    r = d.crit["forces"]
    print(f"\n  Fastener coordinates (plate plane, origin at lug centre; x across the lug, z along the lug) "
          f"and forces in {d.crit['lc']}:")
    print(f"  {'#':>3}{'x [mm]':>9}{'z [mm]':>9}{'V_i [N]':>10}{'N_i [N]':>10}")
    for i in range(d.n):
        print(f"  {i + 1:>3}{r['x'][i] * 1e3:9.2f}{r['z'][i] * 1e3:9.2f}{r['P'][i]:10.1f}{r['T'][i]:10.1f}")


def design_table_lines(d, sigma_y, sf, mode_text, material=None):
    """Compact LaTeX table with the determined design parameters of the back-up plate and fasteners."""
    m = mohr_of(d)
    xs = np.unique(np.round(np.abs(d.x) * 1e3, 3))
    zs = np.unique(np.round(np.abs(d.z) * 1e3, 3))
    e = min(d.W / 2 * 1e3 - xs.max(), d.H / 2 * 1e3 - zs.max())
    pos = lambda v: ", ".join(f"$\\pm${a:.2f}" for a in v)
    rows = [("Fasteners", "--", f"{d.n} $\\times$ {d.size}"),
            ("Fastener position (from lug centre)", "$x$, $z$", f"{pos(xs)} mm, {pos(zs)} mm"),
            ("Edge distance", "$e$", f"{e:.1f} mm ($1.5D_2$)" if abs(e - 1.5 * d.D * 1e3) < 1e-6 else f"{e:.1f} mm"),
            ("Back-up plate size", "$W \\times H$", f"{d.W * 1e3:.1f} $\\times$ {d.H * 1e3:.1f} mm"),
            ("Governing fastener / load case", "--", f"{d.crit['i'] + 1} / {d.crit['lc']}"),
            ("Normal and shear force", "$N$, $V$", f"{d.crit['N']:.0f} N, {d.crit['V']:.0f} N"),
            (f"{CRITERION_NAME[CRITERION]} stress", "$\\sigma_{vm}$" if CRITERION == "von_mises"
             else "$\\sigma_{Tresca}$", f"{m.equivalent / 1e6:.1f} MPa")]
    if sigma_y:
        mat = f"{material}, " if material else ""
        sf_txt = f", SF = {sf:g}" if sf != 1 else ""
        rows.append((f"Margin of safety ({mat}$\\sigma_y$ = {sigma_y / 1e6:.0f} MPa{sf_txt})", "MS",
                     f"{sigma_y / (sf * m.equivalent) - 1:+.3f}"))
    else:
        rows.append(("Required yield strength", "$\\sigma_{y,req}$", f"{sf * m.equivalent / 1e6:.0f} MPa"))
    lines = [r"\begin{table}[H]", r"\centering",
             rf"\caption{{Back-up plate and fastener design ({mode_text}).}}",
             r"\label{tab:backplate_design}", r"\begin{tabular}{llr}", r"\toprule",
             r"Parameter & Symbol & Value \\", r"\midrule"]
    lines += [rf"{a} & {b} & {c} \\" for a, b, c in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


def write_outputs(d, sigma_y, sf, mode_text, geo=None):
    OUT.mkdir(exist_ok=True)
    if geo is not None:
        report_figures(d, sigma_y, sf, geo)
    r = d.crit["forces"]
    with open(OUT / "backplate_coordinates.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["fastener", "x_mm", "z_mm", "V_N", "N_N"])
        for i in range(d.n):
            wr.writerow([i + 1, f"{r['x'][i] * 1e3:.2f}", f"{r['z'][i] * 1e3:.2f}",
                         f"{r['P'][i]:.2f}", f"{r['T'][i]:.2f}"])
    lines = design_table_lines(d, sigma_y, sf, mode_text)
    (OUT / "tab_backplate_sizing.tex").write_text("\n".join(lines), encoding="utf-8")

    A = np.pi * d.D ** 2 / 4
    s_eq = np.sqrt(np.maximum(r["T"], 0.0) ** 2 + k_shear() * r["P"] ** 2) / A / 1e6
    lines = [r"\begin{table}[H]", r"\centering",
             rf"\caption{{Fastener positions, forces and {CRITERION_NAME[CRITERION]} stress for "
             rf"{d.n} $\times$ {d.size} ({d.crit['lc']}, governing load case). $N_i > 0$: tension, "
             rf"$N_i < 0$: compression (taken by plate--wall contact). Fastener {d.crit['i'] + 1} is critical.}}",
             r"\label{tab:backplate_coordinates}", r"\begin{tabular}{crrrrc}", r"\toprule",
             rf"Fastener & $x_i$ [mm] & $z_i$ [mm] & $V_i$ [N] & $N_i$ [N] & $\sigma_{{eq,i}}$ [MPa] \\",
             r"\midrule"]
    for i in range(d.n):
        vals = [f"{i + 1}", f"{r['x'][i] * 1e3:.2f}", f"{r['z'][i] * 1e3:.2f}", f"{r['P'][i]:.0f}",
                f"{r['T'][i]:+.0f}", f"{s_eq[i]:.0f}"]
        bold = i == d.crit["i"]
        cells = [(r"{\boldmath$" if bold else "$") + v + (r"$}" if bold else "$") for v in vals]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_backplate_coordinates.tex").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ report figures: plate + Mohr's circle
_INK, _INK2, _MUTED, _GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
_TENSION, _COMPRESSION, _BLUE = "#e34948", "#2a78d6", "#2a78d6"


def _dim(ax, p0, p1, text, offset, horizontal=True, fontsize=8):
    """Dimension line with extension lines; offset moves it away from the measured edge (mm)."""
    (x0, y0), (x1, y1) = p0, p1
    if horizontal:
        yd = y0 + offset
        for x, y in ((x0, y0), (x1, y1)):
            ax.plot([x, x], [y, yd + np.sign(offset) * 1.2], color=_MUTED, lw=0.6)
        ax.annotate("", (x0, yd), (x1, yd), arrowprops=dict(arrowstyle="<->", color=_INK2, lw=0.8,
                                                             shrinkA=0, shrinkB=0))
        ax.text((x0 + x1) / 2, yd + np.sign(offset) * 1.0, text, ha="center",
                va="bottom" if offset > 0 else "top", fontsize=fontsize, color=_INK)
    else:
        xd = x0 + offset
        for x, y in ((x0, y0), (x1, y1)):
            ax.plot([x, xd + np.sign(offset) * 1.2], [y, y], color=_MUTED, lw=0.6)
        ax.annotate("", (xd, y0), (xd, y1), arrowprops=dict(arrowstyle="<->", color=_INK2, lw=0.8,
                                                             shrinkA=0, shrinkB=0))
        ax.text(xd + np.sign(offset) * 1.0, (y0 + y1) / 2, text, ha="left" if offset > 0 else "right",
                va="center", fontsize=fontsize, color=_INK, rotation=90 if offset < 0 else 0)


def plot_plate_figure(d, geo, path_base, mm_per_kN=1.2):
    """To-scale drawing of the back-up plate for the report: plate outline, lug flanges, fastener holes
    (muted fill: tension / compression), in-plane force V as thin arrows, N and V per fastener,
    centre lines, c.g. and the main dimensions (mm). Uses the governing load case."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle

    INK, GREY, LIGHT = "#1a1a1a", "#6b6b6b", "#e4e4e1"
    TENS, COMP, ARROW = "#f2c9c6", "#cddff2", "#4a4a4a"          # muted red / blue fills
    lug_w, lug_t1, lug_h = (g * 1e3 for g in geo)
    W, H, D = d.W * 1e3, d.H * 1e3, d.D * 1e3
    r = d.crit["forces"]
    xs, zs = r["x"] * 1e3, r["z"] * 1e3
    Vx, Vz = r["F_x_direct"] + r["F_x_M"], r["F_z_direct"] + r["F_z_M"]
    T, V = r["T"], r["P"]
    crit = d.crit["i"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(5.8, 4.5))
    ax.set_aspect("equal")
    ax.axis("off")

    def dim(p0, p1, text, off, horizontal=True):
        """Dimension: thin extension lines, a dimension line with small arrow heads, value centred."""
        (x0, y0), (x1, y1) = p0, p1
        kw = dict(color=GREY, lw=0.5)
        style = dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.12", color=INK, lw=0.6, shrinkA=0, shrinkB=0)
        box = dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none")
        if horizontal:
            yd = y0 + off
            for x, y in ((x0, y0), (x1, y1)):
                ax.plot([x, x], [y + np.sign(off) * 0.8, yd + np.sign(off) * 1.0], **kw)
            ax.annotate("", (x0, yd), (x1, yd), arrowprops=style)
            ax.text((x0 + x1) / 2, yd, text, ha="center", va="center", fontsize=7.5, color=INK, bbox=box)
        else:
            xd = x0 + off
            for x, y in ((x0, y0), (x1, y1)):
                ax.plot([x + np.sign(off) * 0.8, xd + np.sign(off) * 1.0], [y, y], **kw)
            ax.annotate("", (xd, y0), (xd, y1), arrowprops=style)
            ax.text(xd, (y0 + y1) / 2, text, ha="center", va="center", fontsize=7.5, color=INK, rotation=90,
                    bbox=box)

    # plate and lug flanges
    ax.add_patch(Rectangle((-W / 2, -H / 2), W, H, facecolor="white", edgecolor=INK, lw=1.1, zorder=1))
    for x0 in (-(lug_h / 2 + lug_t1), lug_h / 2):
        ax.add_patch(Rectangle((x0, -lug_w / 2), lug_t1, lug_w, facecolor=LIGHT, edgecolor=INK, lw=0.7, zorder=2))

    # centre lines through the lug centre (= fastener c.g.)
    cl = dict(color=GREY, lw=0.45, ls=(0, (10, 2, 2, 2)), zorder=1.5)
    ax.plot([-W / 2 - 4, W / 2 + 4], [0, 0], **cl)
    ax.plot([0, 0], [-H / 2 - 4, H / 2 + 4], **cl)
    ax.text(1.2, 1.2, "c.g.", fontsize=7, color=GREY, ha="left", va="bottom", zorder=4)

    # fastener holes: muted fill for tension / compression, centre marks, V arrow, label with N and V
    for i, (x, z) in enumerate(zip(xs, zs)):
        tension = T[i] > 0
        ax.add_patch(Circle((x, z), D / 2, facecolor=TENS if tension else COMP, edgecolor=INK,
                            lw=1.6 if i == crit else 0.9, zorder=3))
        ax.plot([x - D * 0.75, x + D * 0.75], [z, z], color=GREY, lw=0.45, zorder=4)
        ax.plot([x, x], [z - D * 0.75, z + D * 0.75], color=GREY, lw=0.45, zorder=4)
        L = V[i] / 1e3 * mm_per_kN
        ux, uz = Vx[i] / V[i], Vz[i] / V[i]
        ax.add_patch(FancyArrowPatch((x, z), (x + ux * L, z + uz * L), arrowstyle="-|>,head_length=2.2,head_width=1.1",
                                     color=ARROW, lw=0.8, shrinkA=0, shrinkB=0, zorder=5))
        sz = np.sign(z)
        label = (f"{i + 1}{' (critical)' if i == crit else ''}\n"
                 f"N = {T[i] / 1e3:+.2f} kN\nV = {V[i] / 1e3:.2f} kN").replace("-", "−")
        ax.text(x, z - sz * (D / 2 + 5.0), label, ha="center", va="top" if sz > 0 else "bottom", fontsize=6.5,
                color=INK, linespacing=1.25, fontweight="bold" if i == crit else "normal", zorder=4)

    # dimensions
    xo, zo = float(np.max(np.abs(xs))), float(np.max(np.abs(zs)))
    dim((-W / 2, -H / 2), (W / 2, -H / 2), f"W = {W:.1f}", -8)
    dim((-W / 2, -H / 2), (-W / 2, H / 2), f"H = {H:.1f}", -7, horizontal=False)
    dim((-xo, H / 2), (xo, H / 2), f"2x = {2 * xo:.1f}", 6)
    dim((W / 2, -zo), (W / 2, zo), f"2z = {2 * zo:.1f}", 7, horizontal=False)
    dim((xo, H / 2), (W / 2, H / 2), f"{W / 2 - xo:.1f}", 12)

    # axes
    ox, oz = -W / 2 - 15, -H / 2 - 10
    for dx, dz, lab in ((6, 0, "x"), (0, 6, "z")):
        ax.annotate("", (ox + dx, oz + dz), (ox, oz),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.15", color=INK, lw=0.7))
        ax.text(ox + dx * 1.3, oz + dz * 1.3, lab, ha="center", va="center", fontsize=8, color=INK)

    # legend below the drawing
    handles = [Patch(facecolor=TENS, edgecolor=INK, lw=0.6, label="fastener in tension"),
               Patch(facecolor=COMP, edgecolor=INK, lw=0.6, label="fastener in compression"),
               Line2D([], [], color=ARROW, lw=0.8, marker=">", ms=3.5,
                      label=f"in-plane force V ({5 * mm_per_kN:.0f} mm = 5 kN)"),
               Patch(facecolor=LIGHT, edgecolor=INK, lw=0.6, label="lug flanges"),
               Line2D([], [], ls="none", marker="o", ms=7, mfc="white", mec=INK, mew=1.6, label="critical fastener")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
              fontsize=7, handlelength=1.4, columnspacing=1.6, handletextpad=0.5)
    ax.text(W / 2 + 12, -H / 2 - 10, f"{d.n} × {d.size}, {d.crit['lc']}, dimensions in mm", ha="right",
            va="center", fontsize=7, color=GREY)

    ax.set_xlim(-W / 2 - 18, W / 2 + 14)
    ax.set_ylim(-H / 2 - 13, H / 2 + 15)
    fig.tight_layout(pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return [f"{path_base}.png", f"{path_base}.pdf"]


def plot_mohr_figure(d, sigma_y, sf, path_base):
    """Mohr's circle of the critical fastener for the report, with the principal stresses and the
    equivalent stress of the active criterion."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mohr_of(d)
    s, t, C, R = m.sigma / 1e6, m.tau / 1e6, m.centre / 1e6, m.radius / 1e6
    s1, s2 = m.sigma_1 / 1e6, m.sigma_2 / 1e6
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": _INK2,
                         "xtick.color": _INK2, "ytick.color": _INK2})
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.set_aspect("equal")
    ax.grid(True, color=_GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.axhline(0, color=_INK2, lw=0.9)
    ax.axvline(0, color=_INK2, lw=0.9)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(C + R * np.cos(th), R * np.sin(th), color=_BLUE, lw=2)
    ax.plot([s, 0], [t, -t], color=_MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.plot([s, 0], [t, -t], "o", color=_BLUE, ms=6, mec="white", mew=1.2, zorder=3)
    ax.annotate(f"A ($\\sigma$, $\\tau$) = ({s:.1f}, {t:.1f})", (s, t), xytext=(8, 8), textcoords="offset points",
                fontsize=8, color=_INK)
    ax.annotate(f"B (0, $-\\tau$) = (0, {-t:.1f})", (0, -t), xytext=(8, -14), textcoords="offset points",
                fontsize=8, color=_INK)
    for v, name, dx in ((s1, "$\\sigma_1$", 6), (s2, "$\\sigma_2$", -6)):
        ax.plot([v], [0], "o", color=_INK, ms=6, mec="white", mew=1.2, zorder=3)
        ax.annotate(f"{name} = {v:.1f}", (v, 0), xytext=(dx, 7), textcoords="offset points",
                    ha="left" if dx > 0 else "right", fontsize=8, color=_INK)
    ax.plot([C], [0], marker="+", color=_INK, ms=8, mew=1.2)
    ax.annotate(f"C = {C:.1f}", (C, 0), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8)
    ax.plot([C, C], [0, R], color=_MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.annotate(f"$\\tau_{{max}}$ = R = {R:.1f}", (C, R), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=8)
    crit_name = CRITERION_NAME[CRITERION]
    eq = (f"$\\sigma_{{vm}} = \\sqrt{{\\sigma_1^2 - \\sigma_1\\sigma_2 + \\sigma_2^2}}$ = {m.von_mises / 1e6:.1f} MPa"
          if CRITERION == "von_mises" else f"$\\sigma_{{Tresca}} = \\sigma_1 - \\sigma_2$ = {m.tresca / 1e6:.1f} MPa")
    txt = (f"fastener #{d.crit['i'] + 1}, {d.crit['lc']}:  N = {d.crit['N'] / 1e3:.2f} kN,  V = {d.crit['V'] / 1e3:.2f} kN\n"
           f"$\\sigma$ = N/A = {s:.1f} MPa,  $\\tau$ = V/A = {t:.1f} MPa  (A = {np.pi * d.D ** 2 / 4 * 1e6:.2f} mm$^2$)\n"
           + eq + (f"\nMS = {sigma_y / 1e6:.0f} / ({sf:g} $\\times$ {m.equivalent / 1e6:.1f}) $-$ 1 = "
                   f"{sigma_y / (sf * m.equivalent) - 1:+.3f}" if sigma_y else ""))
    ax.text(0.0, -0.16, txt, transform=ax.transAxes, fontsize=7.5, color=_INK, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=_GRID))
    pad = 0.15 * R
    ax.set_xlim(min(s2, 0) - pad - 0.15 * R, s1 + pad + 0.75 * R)
    ax.set_ylim(-R - 2 * pad, R + 2 * pad)
    ax.set_xlabel("normal stress $\\sigma$ [MPa]")
    ax.set_ylabel("shear stress $\\tau$ [MPa]")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=250, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return [f"{path_base}.png", f"{path_base}.pdf"]


def plot_vonmises_figure(d, sigma_y, sf, path_base):
    """von Mises yield surface for the critical fastener (Tresca dashed for comparison).
    (a) principal-stress plane: sigma_1^2 - sigma_1 sigma_2 + sigma_2^2 = S^2, S = sigma_y / SF
    (b) sigma-tau plane:        sigma^2 + 3 tau^2 = S^2; the ray from the origin through the stress
        point meets the surface at k = S / sigma_vm times the stress, so MS = k - 1 (proportional loading)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ORANGE = "#eb6834"
    m = mohr_of(d)
    S = (sigma_y or sf * m.equivalent) / sf / 1e6          # allowable equivalent stress [MPa]
    s, t, s1, s2 = m.sigma / 1e6, m.tau / 1e6, m.sigma_1 / 1e6, m.sigma_2 / 1e6
    vm = m.von_mises / 1e6
    k = S / vm
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": _INK2,
                         "xtick.color": _INK2, "ytick.color": _INK2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.6))
    th = np.linspace(0, 2 * np.pi, 721)

    # (a) principal stresses
    rad = S / np.sqrt(np.cos(th) ** 2 - np.cos(th) * np.sin(th) + np.sin(th) ** 2)
    a1.plot(rad * np.cos(th), rad * np.sin(th), color=_BLUE, lw=2, label="von Mises")
    hx = np.array([S, S, 0, -S, -S, 0, S])
    hy = np.array([0, S, S, 0, -S, -S, 0])
    a1.plot(hx, hy, color=ORANGE, lw=1.4, ls=(0, (5, 3)), label="Tresca")
    a1.plot([0, k * s1], [0, k * s2], color=_MUTED, lw=0.9, ls=(0, (3, 3)))
    a1.plot([s1], [s2], "o", color=_INK, ms=7, mec="white", mew=1.2, zorder=4)
    a1.annotate(f"($\\sigma_1$, $\\sigma_2$) = ({s1:.1f}, {s2:.1f})", (s1, s2), xytext=(-10, -16),
                textcoords="offset points", ha="right", fontsize=8)
    a1.plot([k * s1], [k * s2], "o", color=_BLUE, ms=5, mec="white", mew=1, zorder=4)
    a1.set_title("(a) Principal-stress plane", loc="left", fontsize=9.5, color=_INK)
    a1.set_xlabel("$\\sigma_1$ [MPa]")
    a1.set_ylabel("$\\sigma_2$ [MPa]")
    lim = 1.25 * S
    a1.set_xlim(-lim, lim)
    a1.set_ylim(-lim, lim)
    a1.text(0.03, 0.97, f"$\\sigma_1^2 - \\sigma_1\\sigma_2 + \\sigma_2^2 = (\\sigma_y/SF)^2$\n"
            f"$\\sigma_y$/SF = {S:.0f} MPa", transform=a1.transAxes, va="top", fontsize=7.5, color=_INK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=_GRID))
    a1.legend(frameon=False, fontsize=8, loc="lower right")

    # (b) sigma - tau
    a2.plot(S * np.cos(th), S / np.sqrt(3) * np.sin(th), color=_BLUE, lw=2, label="von Mises: $\\sigma^2 + 3\\tau^2 = (\\sigma_y/SF)^2$")
    a2.plot(S * np.cos(th), S / 2 * np.sin(th), color=ORANGE, lw=1.4, ls=(0, (5, 3)),
            label="Tresca: $\\sigma^2 + 4\\tau^2 = (\\sigma_y/SF)^2$")
    a2.plot([0, k * s], [0, k * t], color=_MUTED, lw=0.9, ls=(0, (3, 3)))
    a2.plot([s], [t], "o", color=_INK, ms=7, mec="white", mew=1.2, zorder=4)
    a2.annotate(f"fastener #{d.crit['i'] + 1}, {d.crit['lc']}\n($\\sigma$, $\\tau$) = ({s:.1f}, {t:.1f})",
                (s, t), xytext=(-12, -8), textcoords="offset points", ha="right", va="top", fontsize=8)
    a2.plot([k * s], [k * t], "o", color=_BLUE, ms=5, mec="white", mew=1, zorder=4)
    a2.annotate(f"yield at {k:.3f} $\\times$ load\n= ({k * s:.0f}, {k * t:.0f})", (k * s, k * t), xytext=(10, 8),
                textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=_INK2)
    a2.set_title("(b) Normal-shear stress plane", loc="left", fontsize=9.5, color=_INK)
    a2.set_xlabel("normal stress $\\sigma$ = N/A [MPa]")
    a2.set_ylabel("shear stress $\\tau$ = V/A [MPa]")
    a2.set_xlim(-0.05 * S, 1.4 * S)
    a2.set_ylim(-0.1 * S, 0.75 * S)
    a2.legend(frameon=False, fontsize=7.5, loc="upper right")
    a2.text(0.03, 0.04, f"$\\sigma_{{vm}} = \\sqrt{{\\sigma^2 + 3\\tau^2}}$ = {vm:.1f} MPa\n"
            f"MS = {S:.0f} / {vm:.1f} $-$ 1 = {k - 1:+.3f}", transform=a2.transAxes, va="bottom",
            fontsize=8, color=_INK, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=_GRID))
    for ax in (a1, a2):
        ax.set_aspect("equal")
        ax.grid(True, color=_GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.axhline(0, color=_INK2, lw=0.8)
        ax.axvline(0, color=_INK2, lw=0.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=250, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return [f"{path_base}.png", f"{path_base}.pdf"]


def report_figures(d, sigma_y, sf, geo):
    """The report figures for design d (governing load case): plate, Mohr's circle, von Mises surface."""
    OUT.mkdir(exist_ok=True)
    tag = f"{d.n}x{d.size}"
    return (plot_plate_figure(d, geo, OUT / f"fig_backplate_{tag}")
            + plot_mohr_figure(d, sigma_y, sf, OUT / f"fig_mohr_{tag}")
            + plot_vonmises_figure(d, sigma_y, sf, OUT / f"fig_vonmises_{tag}"))

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Back-up plate and fastener sizing: n fasteners at the corners, "
                                             "Mohr's circle + von Mises")
    ap.add_argument("--material", choices=list(MATERIALS), default="Ti-15-3", help="fastener material")
    ap.add_argument("--n", type=int, default=4, help="number of fasteners (multiple of 4), default 4")
    ap.add_argument("--sf", type=float, default=1.0,
                    help="extra safety factor on top of the design loads (default 1.0: f_d is already included)")
    ap.add_argument("--w", type=float, default=LUG_W, help="lug flange width w [mm]")
    ap.add_argument("--t1", type=float, default=LUG_T1, help="lug flange thickness t1 [mm]")
    ap.add_argument("--h", type=float, default=LUG_H, help="gap between flanges h [mm]")
    ap.add_argument("--L", type=float, default=LUG_L, help="pin centre height above the wall [mm]")
    ap.add_argument("--loads", help="CSV with design load cases at the pin centre")
    ap.add_argument("--no-my", action="store_true", help="My not carried by the lug / back-up plate")
    ap.add_argument("--no-mx", action="store_true", help="Mx not carried by the lug / back-up plate")
    ap.add_argument("--criterion", choices=list(SHEAR_WEIGHT), default="von_mises",
                    help="yield criterion: von_mises (default) or tresca (for comparison)")
    a = ap.parse_args()
    global CRITERION
    CRITERION = a.criterion

    cases = load_cases_from_csv(a.loads) if a.loads else launch_load_cases()
    L, geo = a.L / 1e3, (a.w / 1e3, a.t1 / 1e3, a.h / 1e3)
    kw = dict(include_My=not a.no_my, include_Mx=not a.no_mx)
    sigma_y = MATERIALS[a.material][0]
    print(f"DIRECT SOLVE: {a.material} (sigma_y = {sigma_y / 1e6:.0f} MPa), {a.n} fasteners at the corners, "
          f"{len(cases)} load cases, My {'on' if kw['include_My'] else 'off'}, "
          f"Mx {'on' if kw['include_Mx'] else 'off'}, SF = {a.sf}")
    print("  z at the plate edge: z = w/2 - 1.5 D (free, the plate is as tall as the lug)")
    print("  x as close to the lug as the clearance allows: x = (h + 2 t1)/2 + 1.5 D (smallest plate)")
    print(f"  solve  pi D^2/4 * sigma_y / SF = max sqrt(N^2 + {k_shear():.0f} V^2)  for D\n")
    try:
        d = solve_direct(a.n, sigma_y, a.sf, cases, L, geo, **kw)
    except ValueError as e:
        raise SystemExit(str(e))
    if d is None:
        raise SystemExit("No solution up to M12. Use more fasteners or a stronger material.")
    print(f"  exact solution: D = {d.D_req * 1e3:.3f} mm  (r = {d.D_req * 500:.3f} mm)")
    print(f"  standard size:  {d.size}  (r = {d.D * 500:.2f} mm, clearance hole r = "
          f"{fs.FASTENERS[d.size]['hole'] / 2:.2f} mm)")
    print(f"  positions:      x = +-{np.max(np.abs(d.x)) * 1e3:.2f} mm, z = +-{np.max(np.abs(d.z)) * 1e3:.2f} mm")
    print(f"  plate W x H:    {d.W * 1e3:.1f} x {d.H * 1e3:.1f} mm")
    note = pitch_note(d)
    if note:
        print(f"  NOTE: {note}")
    if d.n_cols == 1:  # the closed form is exact only with one column per side
        h = hand_estimate(d, cases, L, sigma_y, a.sf, **kw)
        print(f"\n  Hand check (absolute values added, conservative): N = {h['N']:.0f} N, V = {h['V']:.0f} N, "
              f"Q = {h['Q']:.0f} N  ->  r_req = {h['r_req'] * 1e3:.3f} mm")
    print_mohr(d, sigma_y, a.sf)
    print_coordinates(d)
    write_outputs(d, sigma_y, a.sf, f"material {a.material}, {a.n} fasteners, direct solve", geo)
    print(f"\nTables written to {OUT}")


if __name__ == "__main__":
    main()
