"""Back-up plate sizing with Mohr's circle + von Mises (WP4, 4.4 - 4.8 alternative method).

Idea
----
At every fastener the joint carries an in-plane shear force V_i (from Fx, Fz and My, reader 4.6)
and a normal force N_i (from Fy, Mx and Mz, reader 4.8). Over the fastener cross-section
A = pi r^2 this gives
        tau = V / A          sigma = N / A
Mohr's circle (plane stress, sigma_3 = 0):
        centre C = sigma / 2,   radius R = sqrt((sigma/2)^2 + tau^2)
        sigma_1 = C + R,        sigma_2 = C - R  (<= 0),   tau_max = R
von Mises (default, reader eq. 4.8):
        sigma_vm = sqrt(sigma_1^2 - sigma_1 sigma_2 + sigma_2^2) = sqrt(sigma^2 + 3 tau^2) <= sigma_y / SF
        ->  sigma_y,req = SF * sqrt(N^2 + 3 V^2) / (pi r^2)
Tresca (--criterion tresca, for comparison):
        sigma_1 - sigma_2 = 2 R = sqrt(sigma^2 + 4 tau^2)   ->  sqrt(N^2 + 4 V^2)
In general: sigma_y,req = SF * sqrt(N^2 + k V^2) / (pi r^2) with k = 3 (von Mises) or 4 (Tresca).

Ways to use it
--------------
1. Material unknown, size chosen (--size M5 or --radius 2.5):
       required yield strength  ->  list of materials that are strong enough.
2. Material known (--material Ti-6Al-4V):
       required radius  r_req = sqrt(SF * Q / (pi sigma_y)),  Q = max_i,LC sqrt(N_i^2 + k V_i^2).
3. Material and number of fasteners known (--direct 4): radius and corner positions in one solve.

Coordinates
-----------
V_i and N_i depend on where the fasteners are, and the minimum spacing depends on the radius
(pitch 2-3 D, edge 1.5 D, reader 4.4). So for every layout (columns per side x rows, pitch, edge)
the program iterates radius <-> coordinates until they agree, rounds up to a standard metric size,
and keeps the layout with the smallest plate.

Run:
    python backplate_sizing.py --material Ti-6Al-4V
    python backplate_sizing.py --size M5
    python backplate_sizing.py --material "Steel 12.9" --no-my --sf 1.0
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
# Typical room-temperature values; replace with sourced values (MMPDS / ISO 898-1 / datasheets) for the report.
MATERIALS = {
    "Al 2024-T3":       (324e6, 2780),
    "Al 7075-T6":       (469e6, 2810),
    "Stainless A2-70":  (450e6, 7900),
    "Steel 8.8":        (640e6, 7850),
    "Ti-6Al-4V":        (827e6, 4430),
    "A286":             (585e6, 7920),
    "Steel 10.9":       (940e6, 7850),
    "Inconel 718":      (1034e6, 8190),
    "Steel 12.9":       (1100e6, 7850),
}

N_COLS = (1, 2)
N_ROWS = (1, 2, 3, 4, 5, 6)
PITCH_METAL = (2.0, 2.5, 3.0)
PITCH_COMPOSITE = (4.0, 4.5, 5.0)
EDGE_FACTORS = (1.5, 2.0)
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


# ------------------------------------------------------------------ layout geometry
def layout(n_cols, n_rows, pitch_f, edge_f, D, lug_w, lug_t1, lug_h, spread=False):
    """Fastener coordinates (x, z) and plate size for fastener diameter D (all in m).
    Columns on both sides of the lug, symmetric about the lug centre (reader Fig. 4.4).

    spread=False: rows at exactly pitch_f * D (reader: 2-3 D), centred on the lug.
    spread=True : pitch_f * D is only the minimum; the rows are spread evenly over the full plate
                  height, keeping the edge distance. The plate is at least as tall as the lug (w),
                  so this gives Mx a longer lever arm without making the plate bigger.
    """
    pitch, edge = pitch_f * D, edge_f * D
    half_lug = (lug_h + 2 * lug_t1) / 2
    x1 = half_lug + max(edge, D + 1e-3)     # clear the flange by about a washer radius (~D) + 1 mm
    xs = [x1 + i * pitch for i in range(n_cols)]
    H = max((n_rows - 1) * pitch + 2 * edge, lug_w)
    if spread and n_rows > 1:
        zs = list(np.linspace(-(H / 2 - edge), H / 2 - edge, n_rows))
    else:
        zs = [(j - (n_rows - 1) / 2) * pitch for j in range(n_rows)]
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


# ------------------------------------------------------------------ the two modes
@dataclass
class Design:
    n_cols: int
    n_rows: int
    pitch_f: float
    edge_f: float
    D_req: float = np.nan        # continuous required diameter [m] (material mode)
    size: str = ""
    D: float = np.nan            # diameter used [m]
    x: np.ndarray = field(default=None, repr=False)
    z: np.ndarray = field(default=None, repr=False)
    W: float = np.nan
    H: float = np.nan
    Q: float = np.nan
    crit: dict = field(default=None, repr=False)
    sigma_y_req: float = np.nan
    spread: bool = False

    @property
    def n(self):
        return 2 * self.n_cols * self.n_rows

    @property
    def area(self):
        return self.W * self.H

    @property
    def row_pitch(self):
        """Actual distance between rows, in units of D (nan for a single row)."""
        zs = np.unique(np.round(self.z, 9))
        return float(np.min(np.diff(zs)) / self.D) if len(zs) > 1 and np.isfinite(self.D) else np.nan

    def label(self):
        if getattr(self, "map_point", False):
            return f"{self.n:>2} x {self.size} at the corners of its smallest plate (map)"
        if getattr(self, "plate_solved", False):
            return f"{self.n:>2} x {self.size} at the corners ({self.n_cols} col/side x 2 rows), plate solved"
        if getattr(self, "direct", False):
            return f"{self.n:>2} fasteners at the corners ({self.n_cols} col/side x 2 rows), direct solve"
        if self.spread and self.n_rows > 1 and np.isfinite(self.row_pitch):
            pitch = f"row pitch {self.row_pitch:.1f}D (spread)"
        else:
            pitch = f"pitch {self.pitch_f:.1f}D"
        return f"{self.n:>2} fasteners ({self.n_cols} col/side x {self.n_rows} rows), {pitch}, edge {self.edge_f:.1f}D"


def size_for_material(d, sigma_y, sf, cases, L, geo, **kw):
    """Material known: iterate radius <-> coordinates, then round up to a standard size."""
    D = 3e-3
    for _ in range(100):
        x, z, W, H = layout(d.n_cols, d.n_rows, d.pitch_f, d.edge_f, D, *geo, spread=d.spread)
        Q, crit = critical_load(x, z, cases, L, **kw)
        if not np.isfinite(Q):
            return None                     # mechanism, e.g. one row cannot carry Mx
        D_new = 2 * np.sqrt(sf * Q / (np.pi * sigma_y))
        if abs(D_new - D) < 1e-7:
            break
        D = D_new
    d.D_req = D_new
    std = [s for s in SIZES if fs.FASTENERS[s]["d"] * 1e-3 >= d.D_req - 1e-9]
    if not std:
        return None                         # larger than M12
    return evaluate_size(d, std[0], sf, cases, L, geo, **kw)


def evaluate_size(d, size, sf, cases, L, geo, **kw):
    """Size known: coordinates for this size and the required yield strength."""
    d.size = size
    d.D = fs.FASTENERS[size]["d"] * 1e-3
    d.x, d.z, d.W, d.H = layout(d.n_cols, d.n_rows, d.pitch_f, d.edge_f, d.D, *geo, spread=d.spread)
    d.Q, d.crit = critical_load(d.x, d.z, cases, L, **kw)
    if not np.isfinite(d.Q):
        return None
    d.sigma_y_req = sf * d.Q / (np.pi * d.D ** 2 / 4)
    return d


def corner_layout(n, D, geo, pitch_f, edge_f=1.5, x_outer=None):
    """n fasteners (multiple of 4) at the corners: 2 rows at z = +-(H/2 - e), n/4 columns per side
    starting as close to the lug as the clearance allows. x_outer (m) optionally pushes the outer
    column further out (a wider plate chosen by the user)."""
    x, z, W, H = layout(n // 4, 2, pitch_f, edge_f, D, *geo, spread=True)
    if x_outer is not None:
        shift = x_outer - np.max(np.abs(x))
        if shift > 0:
            x = np.sign(x) * (np.abs(x) + shift)
            W += 2 * shift
    return x, z, W, H


def solve_direct(n, sigma_y, sf, cases, L, geo, composite=False, x_outer=None, **kw):
    """Material and number of fasteners fixed: solve the strength equation for the diameter directly.

        pi D^2 / 4 * sigma_y / SF = Q(D) = max sqrt(N^2 + k V^2)

    The fasteners sit at the corners (largest lever arms for the moments). z is at the plate edge,
    which costs nothing because the plate is as tall as the lug; x is as close to the lug as the
    clearance allows (smallest plate) unless x_outer is given. One equation, one unknown (D):
    solved by bisection, then rounded up to a standard size and checked at that size.
    """
    if n % 4 or n < 4:
        raise ValueError("n must be a multiple of 4 (fasteners at the corners)")
    pitch_f = (PITCH_COMPOSITE if composite else PITCH_METAL)[0]

    def f(D):
        x, z, _, _ = corner_layout(n, D, geo, pitch_f, x_outer=x_outer)
        return np.pi * D ** 2 / 4 * sigma_y / sf - critical_load(x, z, cases, L, **kw)[0]

    lo, hi = 0.5e-3, 40e-3
    if f(hi) < 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    d = Design(n // 4, 2, pitch_f, 1.5, spread=True)
    d.direct, d.x_outer = True, x_outer
    d.D_req = hi
    for size in SIZES:                       # smallest standard size that passes at its own positions
        if fs.FASTENERS[size]["d"] * 1e-3 < d.D_req - 1e-9:
            continue
        d.size, d.D = size, fs.FASTENERS[size]["d"] * 1e-3
        d.x, d.z, d.W, d.H = corner_layout(n, d.D, geo, pitch_f, x_outer=x_outer)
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


def corner_positions(n, D, x_inner, z, pitch_f):
    """n fasteners (multiple of 4): n/4 columns per side starting at x_inner, two rows at z = +-z."""
    xs = [x_inner + i * pitch_f * D for i in range(n // 4)]
    x = np.array([s * xc for s in (-1, 1) for xc in xs for _ in (0, 1)])
    zz = np.array([zc for _ in (-1, 1) for _ in xs for zc in (-z, z)])
    return x, zz


def solve_plate(n, size, sigma_y, sf, cases, L, geo, composite=False, x_range=80e-3, x_step=1e-3, **kw):
    """Material, fastener size and number of fasteners fixed: solve the plate size.

    The fastener can carry  sqrt(N^2 + k V^2) <= C = sigma_y * pi D^2 / 4 / SF.
    The moment forces drop with the distance from the neutral axis (the fastener c.g.), so for a
    given column position x the required distance z_req of the rows from the neutral axis follows
    from  max sqrt(N^2 + k V^2) (x, z_req) = C  (solved by bisection over z). Then
        W = 2 (x_outer + 1.5 D),   H = max(w_lug, 2 (z_req + 1.5 D)).
    x starts as close to the lug as the clearance allows and is swept outwards; the x that gives
    the smallest plate area is kept. If the lug width already gives a plate tall enough, the rows
    are put at its edge (more margin for free).
    """
    if n % 4 or n < 4:
        raise ValueError("n must be a multiple of 4 (fasteners at the corners)")
    D = fs.FASTENERS[size]["d"] * 1e-3
    A, e = np.pi * D ** 2 / 4, 1.5 * D
    pitch_f = (PITCH_COMPOSITE if composite else PITCH_METAL)[0]
    lug_w, lug_t1, lug_h = geo
    x_min = (lug_h + 2 * lug_t1) / 2 + max(e, D + 1e-3)
    cap = sigma_y * A / sf
    z_min = pitch_f * D / 2                    # the two rows at least one pitch apart

    def q(x_in, z):
        return critical_load(*corner_positions(n, D, x_in, z, pitch_f), cases, L, **kw)[0]

    best, at_min = None, None
    for x_in in np.arange(x_min, x_min + x_range + 1e-9, x_step):
        if q(x_in, z_min) <= cap:
            z_req = z_min
        else:
            lo, hi = z_min, 0.5
            if q(x_in, hi) > cap:
                continue                       # even z = 500 mm is not enough at this x
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if q(x_in, mid) > cap else (lo, mid)
            z_req = hi
        x_out = x_in + (n // 4 - 1) * pitch_f * D
        W, H = 2 * (x_out + e), max(lug_w, 2 * (z_req + e))
        cand = (W * H, W, x_in, z_req, H)
        if at_min is None:
            at_min = cand
        if best is None or cand[0] < best[0] - 1e-12:
            best = cand
    if best is None:
        return None
    _, W, x_in, z_req, H = best
    z_use = H / 2 - e                          # rows at the plate edge
    d = Design(n // 4, 2, pitch_f, 1.5, spread=True)
    d.plate_solved, d.z_req, d.x_in = True, z_req, x_in
    d.at_min_x = dict(x=at_min[2], z_req=at_min[3], W=at_min[1], H=at_min[4]) if at_min else None
    d.size, d.D, d.D_req = size, D, D
    d.x, d.z = corner_positions(n, D, x_in, z_use, pitch_f)
    d.W, d.H = W, H
    d.Q, d.crit = critical_load(d.x, d.z, cases, L, **kw)
    d.sigma_y_req = sf * d.Q / A
    return d


def hand_z(d, cases, L, sigma_y, sf, include_My=True, include_Mx=True):
    """Closed-form distance from the neutral axis for 4 fasteners (conservative, absolute values):

        allowed normal force   N_allow = sqrt(C^2 - k V^2),   C = sigma_y pi D^2 / (4 SF)
        V = (sqrt(Fx^2 + Fz^2) + |My| / r) / n         (r at the solved position)
        N = (|Fy| + |Mx| / z + |Mz| / x) / n  = N_allow   ->   z_req = |Mx| / (n N_allow - |Fy| - |Mz| / x)
    """
    x, z = float(np.max(np.abs(d.x))), float(np.max(np.abs(d.z)))
    Fs = [fs.loads_at_plate(lc, L, include_My, include_Mx) for lc in cases]
    Fy = max(abs(F[1]) for F, _ in Fs)
    Fxz = max(np.hypot(F[0], F[2]) for F, _ in Fs)
    Mx = max(abs(M[0]) for _, M in Fs)
    My = max(abs(M[1]) for _, M in Fs)
    Mz = max(abs(M[2]) for _, M in Fs)
    C = sigma_y * np.pi * d.D ** 2 / 4 / sf
    V = (Fxz + My / np.hypot(x, z)) / d.n
    if k_shear() * V ** 2 >= C ** 2:
        return None
    N_allow = np.sqrt(C ** 2 - k_shear() * V ** 2)
    denom = d.n * N_allow - Fy - Mz / x
    return dict(V=V, N_allow=N_allow, z_req=Mx / denom if denom > 0 else np.inf, x=x)


# ------------------------------------------------------------------ the D - plate size curve
def envelope_loads(cases, L, include_My=True, include_Mx=True):
    """Largest absolute value of every load term at the plate over all load cases (conservative envelope)."""
    Fs = [fs.loads_at_plate(lc, L, include_My, include_Mx) for lc in cases]
    return dict(Fy=max(abs(F[1]) for F, _ in Fs), Fxz=max(np.hypot(F[0], F[2]) for F, _ in Fs),
                Mx=max(abs(M[0]) for _, M in Fs), My=max(abs(M[1]) for _, M in Fs),
                Mz=max(abs(M[2]) for _, M in Fs))


def curve_terms(n, D, z, env, geo, pitch_f):
    """N and V on the worst (corner) fastener for n fasteners at the corners (closed form).

    Columns per side c = n/4 at x_j = x_1 + (j-1) p D, x_1 = (h + 2 t1)/2 + max(1.5 D, D + 1 mm);
    two rows at +-z, so  sum z^2 = n z^2,  sum x^2 = 4 sum_j x_j^2,  r_o = sqrt(x_o^2 + z^2).
        N = |Fy|/n + |Mx|/(n z) + |Mz| x_o / (4 sum_j x_j^2)
        V = sqrt(Fx^2 + Fz^2)/n + |My| r_o / (4 sum_j x_j^2 + n z^2)
    """
    lug_w, lug_t1, lug_h = geo
    x1 = (lug_h + 2 * lug_t1) / 2 + max(1.5 * D, D + 1e-3)
    xs = x1 + np.arange(n // 4) * pitch_f * D
    sx2 = 4 * np.sum(xs ** 2)
    xo = xs[-1]
    N = env["Fy"] / n + env["Mx"] / (n * z) + env["Mz"] * xo / sx2
    V = env["Fxz"] / n + env["My"] * np.hypot(xo, z) / (sx2 + n * z ** 2)
    return N, V, xo


def curve_z(n, D, sigma_y, sf, env, geo, pitch_f):
    """Solve the curve equation for z at a given D:

        N(D, z)^2 + k V(D, z)^2 = ( sigma_y pi D^2 / (4 SF) )^2        (k = 3 von Mises, 4 Tresca)

    The left side falls monotonically with z, so bisection gives the unique root (or z_min if the
    fastener is already strong enough with the rows one pitch apart)."""
    C = sigma_y * np.pi * D ** 2 / 4 / sf
    z_min = pitch_f * D / 2

    def g(z):
        N, V, _ = curve_terms(n, D, z, env, geo, pitch_f)
        return N ** 2 + k_shear() * V ** 2 - C ** 2

    if g(z_min) <= 0:
        return z_min
    lo, hi = z_min, 1.0
    if g(hi) > 0:
        return np.inf
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g(mid) > 0 else (lo, mid)
    return hi


def curve(n, sigma_y, sf, cases, L, geo, D_values, composite=False, **kw):
    """Points (D, z, W, H, area) on the curve of all valid combinations of fastener diameter and plate size."""
    env = envelope_loads(cases, L, **kw)
    pitch_f = (PITCH_COMPOSITE if composite else PITCH_METAL)[0]
    pts = []
    for D in D_values:
        z = curve_z(n, D, sigma_y, sf, env, geo, pitch_f)
        _, _, xo = curve_terms(n, D, max(z, 1e-6), env, geo, pitch_f) if np.isfinite(z) else (0, 0, np.nan)
        W = 2 * (xo + 1.5 * D)
        H = max(geo[0], 2 * (z + 1.5 * D))
        pts.append(dict(D=D, z=z, W=W, H=H, area=W * H, x=xo))
    return pts, env


# ------------------------------------------------------------------ plate width x height map
def _corner_geometry(n, D, W, H, geo, pitch_f):
    """Fasteners at the plate corners for plate W x H: outer column at W/2 - 1.5D, rows at +-(H/2 - 1.5D).
    Returns the column positions (inner..outer), z, and whether the layout fits (clear of the lug flanges,
    rows at least one pitch apart)."""
    lug_w, lug_t1, lug_h = geo
    e = 1.5 * D
    xo, z = W / 2 - e, H / 2 - e
    c = n // 4
    xs = [xo - (c - 1 - j) * pitch_f * D for j in range(c)]
    x_min = (lug_h + 2 * lug_t1) / 2 + np.maximum(e, D + 1e-3)
    fits = (xs[0] >= x_min - 1e-12) & (2 * z >= pitch_f * D - 1e-12) & (H >= lug_w - 1e-12)
    return xs, z, fits


def _grid_Q(n, D, W, H, loads, geo, pitch_f):
    """max over load cases and fasteners of sqrt(N^2 + k V^2) (N = tension only), vectorised over the grid.
    Same formulas as fasteners.fastener_forces for a symmetric corner pattern (c.g. at the lug centre)."""
    xs, z, fits = _corner_geometry(n, D, W, H, geo, pitch_f)
    sx2 = 4 * sum(x ** 2 for x in xs)
    sz2 = n * z ** 2
    sr2 = sx2 + sz2
    k = k_shear()
    Q = np.zeros(np.broadcast(D, W, H).shape)
    for F, M in loads:
        Fx, Fy, Fz = F
        Mx, My, Mz = M
        for sx in (-1, 1):
            for xj in xs:
                for sz in (-1, 1):
                    dx, dz = sx * xj, sz * z
                    T = Fy / n - Mx * dz / sz2 + Mz * dx / sx2
                    Vx = Fx / n + My * dz / sr2
                    Vz = Fz / n - My * dx / sr2
                    Q = np.maximum(Q, np.sqrt(np.maximum(T, 0) ** 2 + k * (Vx ** 2 + Vz ** 2)))
    return Q, fits


def plate_map(n, sigma_y, sf, cases, L, geo, W, H, composite=False, include_My=True, include_Mx=True):
    """For every plate W x H (arrays, m): the required fastener diameter D_req (continuous, nan if no
    diameter works) and the smallest standard size that works ('' if none). Fasteners at the corners."""
    if n % 4 or n < 4:
        raise ValueError("n must be a multiple of 4 (fasteners at the corners)")
    loads = [fs.loads_at_plate(lc, L, include_My, include_Mx) for lc in cases]
    pitch_f = (PITCH_COMPOSITE if composite else PITCH_METAL)[0]

    def g(D):
        Q, fits = _grid_Q(n, D, W, H, loads, geo, pitch_f)
        return sigma_y * np.pi * D ** 2 / 4 - sf * Q, fits

    lo = np.full(W.shape, 0.5e-3)
    hi = np.full(W.shape, 30e-3)
    for _ in range(45):                       # strength: smallest D with capacity >= load
        mid = (lo + hi) / 2
        ok = g(mid)[0] >= 0
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    gD, fits = g(hi)
    D_req = np.where((gD >= -1e-6) & fits, hi, np.nan)

    size = np.full(W.shape, "", dtype=object)
    works = {}
    for s in reversed(SIZES):                 # smallest standard size that is strong enough and fits
        Ds = fs.FASTENERS[s]["d"] * 1e-3
        gs, fs_ok = g(np.full(W.shape, Ds))
        works[s] = (gs >= 0) & fs_ok
        size = np.where(works[s], s, size)
    return D_req, size, {s: works[s] for s in SIZES}


def plot_map(Wg, Hg, size, best, lug_w, title, path_base):
    """Binned sequential map: which standard fastener size each plate W x H needs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    INK, INK2, NONE = "#0b0b0b", "#52514e", "#eeede9"
    ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # blue 100 -> 700
    present = [s for s in SIZES if (size == s).any()]       # sizes that are the smallest somewhere
    steps = np.round(np.linspace(1, len(ramp) - 1, len(present))).astype(int) if len(present) > 1 else [3]
    idx = np.vectorize(lambda s: present.index(s) if s else -1)(size).astype(float)
    cmap = ListedColormap([NONE] + [ramp[i] for i in steps])
    norm = BoundaryNorm(np.arange(-1.5, len(present), 1.0), cmap.N)
    best = {s: b for s, b in best.items() if s in present}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    W_mm, H_mm = Wg * 1e3, Hg * 1e3
    dW, dH = W_mm[0, 1] - W_mm[0, 0], H_mm[1, 0] - H_mm[0, 0]
    im = ax.imshow(idx, origin="lower", cmap=cmap, norm=norm, aspect="equal", interpolation="nearest",
                   extent=(W_mm.min() - dW / 2, W_mm.max() + dW / 2, H_mm.min() - dH / 2, H_mm.max() + dH / 2))
    for s, b in best.items():
        ax.scatter([b["W"] * 1e3], [b["H"] * 1e3], s=40, color=INK, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{s}: {b['W'] * 1e3:.0f} x {b['H'] * 1e3:.1f}", (b["W"] * 1e3, b["H"] * 1e3),
                    textcoords="offset points", xytext=(6, 4), fontsize=7.5, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xlabel("Plate width W [mm]")
    ax.set_ylabel("Plate height H [mm]")
    ax.set_ylim(H_mm.min() - 3, H_mm.max() + dH / 2)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=9.5)
    cb = fig.colorbar(im, ax=ax, ticks=np.arange(-1, len(present)), shrink=0.6, pad=0.02)
    cb.ax.set_yticklabels(["none fits"] + present)
    cb.set_label("Smallest standard fastener that works", color=INK)
    cb.outline.set_edgecolor(INK2)
    ax.set_title(f"Plates start at the lug width ({lug_w * 1e3:.1f} mm). Dots: smallest plate per size.\n"
                 "'none fits': the fasteners would hit the lug flanges.", loc="left", fontsize=7.5, color=INK2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    return [f"{path_base}.png", f"{path_base}.pdf"]


def all_layouts(composite, spread=False):
    for nc in N_COLS:
        for nr in N_ROWS:
            for pf in (PITCH_COMPOSITE if composite else PITCH_METAL):
                for ef in EDGE_FACTORS:
                    if nr == 1 and pf != (PITCH_COMPOSITE if composite else PITCH_METAL)[0] and nc == 1:
                        continue            # pitch plays no role for a 1 x 1 layout
                    yield Design(nc, nr, pf, ef, spread=spread)


def dedupe(designs):
    """Drop layouts that end up with the same fasteners at the same places (common with spread=True)."""
    seen, out = set(), []
    for d in designs:
        key = (d.size, round(d.W, 7), round(d.H, 7), tuple(np.round(d.x, 7)), tuple(np.round(d.z, 7)))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def pitch_note(d, composite=False):
    """Warn when spreading makes the row pitch larger than the reader's guideline range."""
    hi = 5.0 if composite else 3.0
    if d.spread and np.isfinite(d.row_pitch) and d.row_pitch > hi + 1e-9:
        return f"row pitch {d.row_pitch:.1f} D is above the reader's {'4-5' if composite else '2-3'} D range"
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


# ------------------------------------------------------------------ main
def run_map(n, material, sf, cases, L, geo, composite=False, W_max=160e-3, H_max=160e-3, step=1e-3, **kw):
    """Grid of plates W x H -> required fastener size; per size the smallest / narrowest / lowest plate.
    Writes the CSV and the figure to OUT and returns everything the CLI and the GUI need."""
    sigma_y = MATERIALS[material][0]
    Ws = np.arange(50e-3, W_max + 1e-9, step)
    Hs = np.arange(geo[0], H_max + 1e-9, step)
    Wg, Hg = np.meshgrid(Ws, Hs)
    D_req, size, works = plate_map(n, sigma_y, sf, cases, L, geo, Wg, Hg, composite, **kw)
    area = Wg * Hg
    table, best = [], {}
    for s in SIZES:
        m = works[s]                        # plates on which this size is strong enough and fits
        if not m.any():
            table.append(dict(size=s, ok=False))
            continue
        ia = np.unravel_index(np.argmin(np.where(m, area, np.inf)), area.shape)
        iw = np.unravel_index(np.argmin(np.where(m, Wg + Hg * 1e-6, np.inf)), area.shape)
        ih = np.unravel_index(np.argmin(np.where(m, Hg + Wg * 1e-6, np.inf)), area.shape)
        best[s] = dict(W=Wg[ia], H=Hg[ia])
        table.append(dict(size=s, ok=True, area=(Wg[ia], Hg[ia]), narrow=(Wg[iw], Hg[iw]), low=(Wg[ih], Hg[ih])))

    OUT.mkdir(exist_ok=True)
    csv_path = OUT / f"plate_map_{n}fasteners.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["W_mm", "H_mm", "D_req_mm", "smallest_size"])
        for i in np.ndindex(Wg.shape):
            wr.writerow([f"{Wg[i] * 1e3:.0f}", f"{Hg[i] * 1e3:.1f}",
                         "" if np.isnan(D_req[i]) else f"{D_req[i] * 1e3:.3f}", size[i]])
    title = (f"Smallest fastener per plate size: {n} at the corners, {material}, "
             f"{CRITERION_NAME[CRITERION]}, SF = {sf:g}")
    files = plot_map(Wg, Hg, size, best, geo[0], title, OUT / f"plate_map_{n}fasteners")
    return dict(Wg=Wg, Hg=Hg, D_req=D_req, size=size, works=works, table=table, best=best,
                csv=csv_path, files=files, sigma_y=sigma_y)


def map_design(n, size, W, H, sigma_y, sf, cases, L, geo, composite=False, **kw):
    """Design object for 'n x size at the corners of plate W x H' (to show a map result in detail)."""
    pitch_f = (PITCH_COMPOSITE if composite else PITCH_METAL)[0]
    D = fs.FASTENERS[size]["d"] * 1e-3
    xs, z, fits = _corner_geometry(n, D, W, H, geo, pitch_f)
    d = Design(n // 4, 2, pitch_f, 1.5, spread=True)
    d.map_point, d.size, d.D, d.D_req = True, size, D, D
    d.x, d.z = corner_positions(n, D, xs[0], z, pitch_f)
    d.W, d.H = W, H
    d.Q, d.crit = critical_load(d.x, d.z, cases, L, **kw)
    d.sigma_y_req = sf * d.Q / (np.pi * D ** 2 / 4)
    return d


def main_map(a):
    """--map N: required fastener size for a grid of plate widths and heights (fasteners at the corners)."""
    material = a.material or "Ti-6Al-4V"
    cases = load_cases_from_csv(a.loads) if a.loads else launch_load_cases()
    L, geo = a.L / 1e3, (a.w / 1e3, a.t1 / 1e3, a.h / 1e3)
    kw = dict(include_My=not a.no_my, include_Mx=not a.no_mx)
    n = a.map
    r = run_map(n, material, a.sf, cases, L, geo, a.composite_spacing, **kw)
    Wg, Hg = r["Wg"], r["Hg"]
    print(f"PLATE MAP: {n} fasteners at the plate corners, {material} (sigma_y = {r['sigma_y'] / 1e6:.0f} MPa), "
          f"{CRITERION_NAME[CRITERION]}, SF = {a.sf}")
    print(f"  grid: W = {Wg.min() * 1e3:.0f} ... {Wg.max() * 1e3:.0f} mm, H = {Hg.min() * 1e3:.1f} ... "
          f"{Hg.max() * 1e3:.1f} mm (1 mm steps, {Wg.size} plates)")
    print("  for every plate: fasteners at x = +-(W/2 - 1.5D), z = +-(H/2 - 1.5D); solve the smallest D with")
    print(f"  max sqrt(N^2 + {k_shear():.0f} V^2) <= sigma_y pi D^2 / (4 SF), and check that the fasteners clear the lug\n")
    print(f"  {'size':>5}{'smallest area':>20}{'narrowest (min W)':>22}{'lowest (min H)':>20}")
    fmt = lambda p: f"{p[0] * 1e3:.0f} x {p[1] * 1e3:.1f}"
    for t in r["table"]:
        if not t["ok"]:
            print(f"  {t['size']:>5}   does not work on any plate in the grid")
            continue
        print(f"  {t['size']:>5}{fmt(t['area']):>14} ({t['area'][0] * t['area'][1] * 1e4:4.1f} cm2)"
              f"{fmt(t['narrow']):>16}{fmt(t['low']):>20}")
    print("  (plates in mm: W x H)")
    print(f"\nMap written to {r['csv']}")
    print("Plot written to " + " and ".join(str(f) for f in r["files"]))


def main_curve(a):
    """--curve N: the curve of all valid (fastener diameter, plate size) combinations."""
    material = a.material or "Ti-6Al-4V"
    sigma_y = MATERIALS[material][0]
    cases = load_cases_from_csv(a.loads) if a.loads else launch_load_cases()
    L, geo = a.L / 1e3, (a.w / 1e3, a.t1 / 1e3, a.h / 1e3)
    kw = dict(include_My=not a.no_my, include_Mx=not a.no_mx)
    n, k = a.curve, k_shear()
    D_values = np.round(np.arange(3.0, 12.001, 0.05), 2) / 1e3
    pts, env = curve(n, sigma_y, a.sf, cases, L, geo, D_values, a.composite_spacing, **kw)

    print(f"CURVE: all combinations of fastener diameter D and plate size, {n} fasteners at the corners, "
          f"{material} (sigma_y = {sigma_y / 1e6:.0f} MPa), {CRITERION_NAME[CRITERION]}, SF = {a.sf}\n")
    print("  Equation (n fasteners, 2 rows at +-z, c = n/4 columns per side at x_j):")
    print(f"    [ |Fy|/n + |Mx|/(n z) + |Mz| x_o / (4 sum x_j^2) ]^2")
    print(f"  + {k:.0f} [ sqrt(Fx^2+Fz^2)/n + |My| sqrt(x_o^2 + z^2) / (4 sum x_j^2 + n z^2) ]^2"
          f"  =  [ sigma_y pi D^2 / (4 SF) ]^2")
    print(f"    x_1 = (h + 2 t1)/2 + 1.5 D,  x_j = x_1 + (j-1) {(PITCH_COMPOSITE if a.composite_spacing else PITCH_METAL)[0]:.0f} D")
    print(f"    plate:  W = 2 (x_o + 1.5 D),   H = max(w, 2 (z + 1.5 D))")
    print(f"  Envelope loads at the wall (worst of each term over all load cases):")
    print(f"    |Fy| = {env['Fy']:.1f} N, sqrt(Fx^2+Fz^2) = {env['Fxz']:.1f} N, |Mx| = {env['Mx']:.1f} Nm, "
          f"|My| = {env['My']:.1f} Nm, |Mz| = {env['Mz']:.1f} Nm")
    print(f"    (h + 2 t1)/2 = {(geo[2] + 2 * geo[1]) / 2 * 1e3:.2f} mm, w = {geo[0] * 1e3:.1f} mm\n")

    imin = int(np.argmin([p["area"] for p in pts]))
    print(f"  {'D [mm]':>7}{'z [mm]':>9}{'x_o [mm]':>10}{'W [mm]':>8}{'H [mm]':>8}{'area [cm2]':>12}")
    for i, p in enumerate(pts):
        if abs(p["D"] * 2e3 - round(p["D"] * 2e3)) > 1e-6 and i != imin:
            continue  # print every 0.5 mm (and the minimum)
        mark = "  <- smallest plate" if i == imin else ""
        print(f"  {p['D'] * 1e3:7.2f}{p['z'] * 1e3:9.2f}{p['x'] * 1e3:10.2f}{p['W'] * 1e3:8.1f}{p['H'] * 1e3:8.1f}"
              f"{p['area'] * 1e4:12.1f}{mark}")
    print("\n  Standard sizes on the curve, compared with the exact per-load-case solve (--plate):")
    print(f"  {'size':>5}{'z curve':>9}{'z exact':>9}{'plate (exact)':>16}")
    std = []
    for s in SIZES:
        D = fs.FASTENERS[s]["d"] * 1e-3
        zc = curve(n, sigma_y, a.sf, cases, L, geo, [D], a.composite_spacing, **kw)[0][0]["z"]
        de = solve_plate(n, s, sigma_y, a.sf, cases, L, geo, a.composite_spacing, x_range=0.0, **kw)
        ze = f"{de.z_req * 1e3:9.2f}{de.W * 1e3:8.1f} x{de.H * 1e3:6.1f}" if de else "      n/a"
        print(f"  {s:>5}{zc * 1e3:9.2f}{ze}")
        if de and D <= D_values.max() + 1e-9:
            std.append(dict(size=s, D=D, W=de.W, H=de.H))
    print("  (the curve uses the load envelope, so it is slightly conservative)")

    OUT.mkdir(exist_ok=True)
    with open(OUT / f"curve_D_plate_{n}fasteners.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["D_mm", "z_mm", "x_outer_mm", "W_mm", "H_mm", "area_cm2"])
        for p in pts:
            wr.writerow([f"{p['D'] * 1e3:.2f}", f"{p['z'] * 1e3:.3f}", f"{p['x'] * 1e3:.3f}",
                         f"{p['W'] * 1e3:.2f}", f"{p['H'] * 1e3:.2f}", f"{p['area'] * 1e4:.3f}"])
    print(f"\nCurve written to {OUT / f'curve_D_plate_{n}fasteners.csv'}")
    title = (f"Fastener diameter vs back-up plate size: {n} fasteners at the corners, {material} "
             f"({sigma_y / 1e6:.0f} MPa), {CRITERION_NAME[CRITERION]}, SF = {a.sf:g}")
    files = plot_curve(pts, std, geo[0], title, OUT / f"curve_D_plate_{n}fasteners")
    print("Plot written to " + " and ".join(str(f) for f in files))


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


def plot_curve(pts, std, lug_w, title, path_base):
    """Two panels (one axis each): (a) plate width and height vs D, (b) plate area vs D.
    Lines: the closed-form curve (envelope loads). Dots: standard sizes from the exact solve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e6e5e1", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    D = np.array([p["D"] for p in pts]) * 1e3
    W = np.array([p["W"] for p in pts]) * 1e3
    H = np.array([p["H"] for p in pts]) * 1e3
    area = np.array([p["area"] for p in pts]) * 1e4
    sD = np.array([s["D"] for s in std]) * 1e3
    sW = np.array([s["W"] for s in std]) * 1e3
    sH = np.array([s["H"] for s in std]) * 1e3
    sA = sW * sH / 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Fastener diameter D [mm]")
        ax.set_xlim(D.min() - 0.3, D.max() + 0.3)

    # (a) plate dimensions
    ax1.axhline(lug_w * 1e3, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax1.text(5.2, lug_w * 1e3 - 3, f"lug width w = {lug_w * 1e3:.1f} mm\n(minimum plate height)", ha="left",
             va="top", color=INK2, fontsize=8)
    ax1.plot(D, H, color=BLUE, linewidth=2, label="height H (curve)")
    ax1.plot(D, W, color=ORANGE, linewidth=2, label="width W (curve)")
    ax1.scatter(sD, sH, s=36, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="standard size, exact")
    ax1.scatter(sD, sW, s=36, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
    ax1.set_ylabel("Plate dimension [mm]")
    ax1.set_ylim(0, min(H.max(), 160) * 1.05)
    ax1.set_title("(a) Plate width and height", loc="left", color=INK, fontsize=10)
    ax1.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.93), labelcolor=INK)

    # (b) plate area with the optimum
    i = int(np.argmin(area))
    ax2.plot(D, area, color=BLUE, linewidth=2, label="plate area (curve)")
    ax2.scatter(sD, sA, s=36, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="standard size, exact")
    for s, x, y in zip(std, sD, sA):
        ax2.annotate(s["size"], (x, y), textcoords="offset points", xytext=(0, 7), ha="center",
                     fontsize=8, color=INK2)
    ax2.scatter([D[i]], [area[i]], s=110, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=4)
    nxt = next((s["size"] for s in std if s["D"] * 1e3 >= D[i] - 1e-9), None)
    ax2.annotate(f"smallest plate: D = {D[i]:.2f} mm\n{W[i]:.1f} x {H[i]:.1f} mm"
                 + (f", next size {nxt}" if nxt else ""),
                 (D[i], area[i]), textcoords="offset points", xytext=(20, -50), fontsize=8, color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    ax2.set_ylabel("Plate area W x H [cm²]")
    ax2.set_ylim(0, area.max() * 1.1)
    ax2.set_title("(b) Plate area", loc="left", color=INK, fontsize=10)
    ax2.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)

    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10.5)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    return [f"{path_base}.png", f"{path_base}.pdf"]


def main_plate(a):
    """--plate N: material, fastener size and number fixed -> distance from the neutral axis -> plate size."""
    if not a.size:
        raise SystemExit("--plate needs a fastener size (--size M5) and a material (--material).")
    material = a.material or "Ti-6Al-4V"
    cases = load_cases_from_csv(a.loads) if a.loads else launch_load_cases()
    L, geo = a.L / 1e3, (a.w / 1e3, a.t1 / 1e3, a.h / 1e3)
    kw = dict(include_My=not a.no_my, include_Mx=not a.no_mx)
    sigma_y = MATERIALS[material][0]
    D = fs.FASTENERS[a.size]["d"] * 1e-3
    print(f"PLATE SOLVE: {material} (sigma_y = {sigma_y / 1e6:.0f} MPa), {a.plate} x {a.size}, "
          f"{CRITERION_NAME[CRITERION]}, {len(cases)} load cases, My {'on' if kw['include_My'] else 'off'}, "
          f"Mx {'on' if kw['include_Mx'] else 'off'}, SF = {a.sf}")
    print(f"  fastener capacity  C = sigma_y pi D^2/4 / SF = {sigma_y * np.pi * D ** 2 / 4 / a.sf:.0f} N "
          f"(on sqrt(N^2 + {k_shear():.0f} V^2))")
    print("  solve z_req (distance of the rows from the neutral axis) for each column position x,")
    print("  plate W = 2 (x_outer + 1.5 D), H = max(w_lug, 2 (z_req + 1.5 D)); keep the smallest area\n")
    try:
        d = solve_plate(a.plate, a.size, sigma_y, a.sf, cases, L, geo, a.composite_spacing, **kw)
    except ValueError as e:
        raise SystemExit(str(e))
    if d is None:
        raise SystemExit("No plate up to 0.5 m works: use more or larger fasteners, or a stronger material.")
    m0 = d.at_min_x
    print(f"  columns closest to the lug: x = +-{m0['x'] * 1e3:.2f} mm -> z_req = {m0['z_req'] * 1e3:.2f} mm "
          f"-> plate {m0['W'] * 1e3:.1f} x {m0['H'] * 1e3:.1f} mm")
    print(f"  smallest plate:             x = +-{d.x_in * 1e3:.2f} mm -> z_req = {d.z_req * 1e3:.2f} mm "
          f"-> plate {d.W * 1e3:.1f} x {d.H * 1e3:.1f} mm")
    if d.H > 2 * (d.z_req + 1.5 * D) + 1e-9:
        print(f"  (the plate height is set by the lug width; the rows go to its edge at z = "
              f"+-{np.max(np.abs(d.z)) * 1e3:.2f} mm, more than needed)")
    note = pitch_note(d, a.composite_spacing)
    if note:
        print(f"  NOTE: {note}")
    if d.n_cols == 1:
        h = hand_z(d, cases, L, sigma_y, a.sf, **kw)
        if h:
            print(f"\n  Hand check (conservative): V = {h['V']:.0f} N, N_allow = sqrt(C^2 - {k_shear():.0f} V^2) = "
                  f"{h['N_allow']:.0f} N  ->  z_req = |Mx| / (4 N_allow - |Fy| - |Mz|/x) = {h['z_req'] * 1e3:.2f} mm")
    print_mohr(d, sigma_y, a.sf)
    print_coordinates(d)
    write_outputs(d, sigma_y, a.sf, f"material {material}, {a.plate} x {a.size}, plate solved", geo)
    print(f"\nTables written to {OUT}")


def main_direct(a):
    """--direct N: material and number of fasteners fixed -> radius and positions in one solve."""
    if not a.material:
        raise SystemExit("--direct needs a known material (--material); it solves for the radius.")
    cases = load_cases_from_csv(a.loads) if a.loads else launch_load_cases()
    L, geo = a.L / 1e3, (a.w / 1e3, a.t1 / 1e3, a.h / 1e3)
    kw = dict(include_My=not a.no_my, include_Mx=not a.no_mx)
    sigma_y = MATERIALS[a.material][0]
    x_outer = a.x / 1e3 if a.x else None
    print(f"DIRECT SOLVE: {a.material} (sigma_y = {sigma_y / 1e6:.0f} MPa), {a.direct} fasteners at the corners, "
          f"{len(cases)} load cases, My {'on' if kw['include_My'] else 'off'}, "
          f"Mx {'on' if kw['include_Mx'] else 'off'}, SF = {a.sf}")
    print("  z at the plate edge: z = w/2 - 1.5 D (free, the plate is as tall as the lug)")
    print("  x " + (f"set by the user: outer column at {a.x:.1f} mm" if x_outer else
                    "as close to the lug as the clearance allows: x = (h + 2 t1)/2 + 1.5 D (smallest plate)"))
    print(f"  solve  pi D^2/4 * sigma_y / SF = max sqrt(N^2 + {k_shear():.0f} V^2)  for D\n")
    try:
        d = solve_direct(a.direct, sigma_y, a.sf, cases, L, geo, a.composite_spacing, x_outer, **kw)
    except ValueError as e:
        raise SystemExit(str(e))
    if d is None:
        raise SystemExit("No solution up to M12. Use more fasteners, a stronger material or a larger x.")
    print(f"  exact solution: D = {d.D_req * 1e3:.3f} mm  (r = {d.D_req * 500:.3f} mm)")
    print(f"  standard size:  {d.size}  (r = {d.D * 500:.2f} mm, clearance hole r = "
          f"{fs.FASTENERS[d.size]['hole'] / 2:.2f} mm)")
    print(f"  positions:      x = +-{np.max(np.abs(d.x)) * 1e3:.2f} mm, z = +-{np.max(np.abs(d.z)) * 1e3:.2f} mm")
    print(f"  plate W x H:    {d.W * 1e3:.1f} x {d.H * 1e3:.1f} mm")
    note = pitch_note(d, a.composite_spacing)
    if note:
        print(f"  NOTE: {note}")
    if d.n_cols == 1:  # the closed form is exact only with one column per side
        h = hand_estimate(d, cases, L, sigma_y, a.sf, **kw)
        print(f"\n  Hand check (absolute values added, conservative): N = {h['N']:.0f} N, V = {h['V']:.0f} N, "
              f"Q = {h['Q']:.0f} N  ->  r_req = {h['r_req'] * 1e3:.3f} mm")
    print_mohr(d, sigma_y, a.sf)
    print_coordinates(d)
    write_outputs(d, sigma_y, a.sf, f"material {a.material}, {a.direct} fasteners, direct solve", geo)
    print(f"\nTables written to {OUT}")


def main():
    ap = argparse.ArgumentParser(description="Back-up plate sizing with Mohr's circle + von Mises / Tresca")
    mode = ap  # --material / --size / --radius: one of them, or --material + --size with --plate
    mode.add_argument("--material", choices=list(MATERIALS), help="material known -> required radius")
    mode.add_argument("--size", choices=SIZES, help="fastener size known -> required strength / material")
    mode.add_argument("--radius", type=float, help="fastener radius in mm known -> required strength / material")
    ap.add_argument("--sf", type=float, default=1.0,
                    help="extra safety factor on top of the design loads (default 1.0: f_d is already included)")
    ap.add_argument("--w", type=float, default=LUG_W, help="lug flange width w [mm]")
    ap.add_argument("--t1", type=float, default=LUG_T1, help="lug flange thickness t1 [mm]")
    ap.add_argument("--h", type=float, default=LUG_H, help="gap between flanges h [mm]")
    ap.add_argument("--L", type=float, default=LUG_L, help="pin centre height above the wall [mm]")
    ap.add_argument("--loads", help="CSV with design load cases at the pin centre")
    ap.add_argument("--no-my", action="store_true", help="My not carried by the lug / back-up plate")
    ap.add_argument("--no-mx", action="store_true", help="Mx not carried by the lug / back-up plate")
    ap.add_argument("--composite-spacing", action="store_true", help="4-5 D pitch instead of 2-3 D")
    ap.add_argument("--spread", action="store_true",
                    help="spread the rows over the full plate height (pitch rule used as a minimum only)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--direct", type=int, metavar="N",
                    help="material + N fasteners (multiple of 4) fixed: solve radius and corner positions directly")
    ap.add_argument("--x", type=float, help="with --direct: outer column position x in mm (default: as close as possible)")
    ap.add_argument("--map", type=int, metavar="N",
                    help="material + N fasteners: required fastener size for a grid of plate widths and heights")
    ap.add_argument("--curve", type=int, metavar="N",
                    help="material + N fasteners: print the curve of all (diameter, plate size) combinations")
    ap.add_argument("--plate", type=int, metavar="N",
                    help="material + fastener size + N fasteners (multiple of 4) fixed: solve the plate size")
    ap.add_argument("--criterion", choices=list(SHEAR_WEIGHT), default="von_mises",
                    help="yield criterion: von_mises (default) or tresca")
    a = ap.parse_args()
    global CRITERION
    CRITERION = a.criterion
    if not (a.plate or a.curve or a.map) and a.material and (a.size or a.radius):
        raise SystemExit("Give --material OR --size/--radius (both together only with --plate N).")
    if a.map:
        return main_map(a)
    if a.curve:
        return main_curve(a)
    if a.plate:
        return main_plate(a)
    if not (a.material or a.size or a.radius):
        a.material = "Ti-6Al-4V"
    if a.plate:
        return main_plate(a)
    if a.direct:
        return main_direct(a)

    cases = load_cases_from_csv(a.loads) if a.loads else launch_load_cases()
    L = a.L / 1e3
    geo = (a.w / 1e3, a.t1 / 1e3, a.h / 1e3)
    kw = dict(include_My=not a.no_my, include_Mx=not a.no_mx)
    print(f"{len(cases)} load cases, My {'on' if kw['include_My'] else 'off'}, Mx {'on' if kw['include_Mx'] else 'off'}, "
          f"SF = {a.sf}, pitch rule {'4-5' if a.composite_spacing else '2-3'} D{' (minimum only, rows spread over the plate)' if a.spread else ''}, edge >= 1.5 D\n")

    designs = []
    if a.material:
        sigma_y, rho = MATERIALS[a.material]
        mode_text = f"material {a.material} known"
        print(f"MODE: material known ({a.material}, sigma_y = {sigma_y / 1e6:.0f} MPa) -> required radius\n")
        for d in all_layouts(a.composite_spacing, a.spread):
            res = size_for_material(d, sigma_y, a.sf, cases, L, geo, **kw)
            if res is not None:
                designs.append(res)
        designs.sort(key=lambda d: (round(d.area, 9), d.n, d.D, d.sigma_y_req))
        designs = dedupe(designs)
        print(f"{'#':>2}  {'layout':<70}{'r_req [mm]':>11}{'size':>6}{'W x H [mm]':>16}{'MS':>8}")
        for i, d in enumerate(designs[:a.top], 1):
            ms = sigma_y / d.sigma_y_req - 1
            print(f"{i:>2}  {d.label():<70}{d.D_req * 500:11.2f}{d.size:>6}"
                  f"{d.W * 1e3:9.1f} x{d.H * 1e3:5.1f}{ms:8.3f}")
    else:
        sigma_y = None
        if a.size:
            sizes = [a.size]
            mode_text = f"fastener {a.size} chosen"
        else:  # custom radius: register it as a pseudo standard size
            D = 2 * a.radius
            fs.FASTENERS["custom"] = dict(d=D, hole=D, head=2 * D, nut=2 * D, washer=2 * D)
            sizes = ["custom"]
            mode_text = f"radius {a.radius:.2f} mm chosen"
        print(f"MODE: size known ({mode_text}) -> required yield strength and material\n")
        for d in all_layouts(a.composite_spacing, a.spread):
            res = evaluate_size(d, sizes[0], a.sf, cases, L, geo, **kw)
            if res is not None:
                designs.append(res)
        designs.sort(key=lambda d: (round(d.area, 9), d.sigma_y_req, d.n))
        designs = dedupe(designs)
        print(f"{'#':>2}  {'layout':<70}{'W x H [mm]':>16}{'sigma_y,req':>13}  suitable materials (lightest first)")
        for i, d in enumerate(designs[:a.top], 1):
            ok = sorted((m for m, (sy, _) in MATERIALS.items() if sy >= d.sigma_y_req), key=lambda m: MATERIALS[m][1])
            print(f"{i:>2}  {d.label():<70}{d.W * 1e3:9.1f} x{d.H * 1e3:5.1f}{d.sigma_y_req / 1e6:10.0f} MPa  "
                  f"{', '.join(ok) if ok else 'none in the list'}")

    if not designs:
        raise SystemExit("No layout works (needs > M12 or a mechanism). Try --composite-spacing off, or check the loads.")

    best = designs[0] if a.material else next(
        (d for d in designs if any(sy >= d.sigma_y_req for sy, _ in MATERIALS.values())), designs[0])
    print(f"\nSelected (smallest plate{'' if a.material else ' that some material in the list can carry'}): "
          f"{best.label()}")
    print(f"  fastener {best.size}: r = {best.D * 500:.2f} mm (clearance hole r = "
          f"{fs.FASTENERS[best.size]['hole'] / 2:.2f} mm)" +
          (f", continuous r_req = {best.D_req * 500:.2f} mm" if a.material else ""))
    print(f"  plate W x H = {best.W * 1e3:.1f} x {best.H * 1e3:.1f} mm")
    note = pitch_note(best, a.composite_spacing)
    if note:
        print(f"  NOTE: {note}")
    print_mohr(best, sigma_y, a.sf)
    if not a.material:
        ok = sorted((m for m, (sy, _) in MATERIALS.items() if sy >= best.sigma_y_req), key=lambda m: MATERIALS[m][1])
        print(f"  Materials with sigma_y >= {best.sigma_y_req / 1e6:.0f} MPa (lightest first): "
              f"{', '.join(ok) if ok else 'none in the list'}")
    print_coordinates(best)
    write_outputs(best, sigma_y, a.sf, mode_text, geo)
    print(f"\nTables written to {OUT}")


if __name__ == "__main__":
    main()
