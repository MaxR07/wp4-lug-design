"""Design load cases on the lug (section 4.1 of the WP4 report).

Coordinate system as in the report: y normal to the spacecraft wall (along the lug axis),
z along the wall (stowed panel direction), x along the pin / hinge axis.
Moments are taken about the lug pin centre O.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

G0 = 9.80665                 # [m/s^2]
M_ATTACHED = 24.14           # total attached mass: panels + SADM + supports + hinges [kg]
R_G_STOWED = np.array([0.0, -0.014, -0.672035])  # folded CoM w.r.t. pin centre [m]

# ECSS design factor for yield (K_Q * K_P * K_M * FOS_Y * K_fit), section 4.1
K_Q, K_P, K_M, FOS_Y, K_FIT = 1.25, 1.0, 1.2, 1.1, 1.15
F_D = K_Q * K_P * K_M * FOS_Y * K_FIT  # = 1.8975

# Ariane 6 quasi-static load factors, lateral maxima applied simultaneously (A-02)
N_X = (-2.0, 2.0)
N_Y = (-2.0, 2.0)
N_Z = (-6.0, 2.5)


@dataclass(frozen=True)
class LoadCase:
    name: str
    F: np.ndarray  # [Fx, Fy, Fz] design force at the pin centre [N]
    M: np.ndarray  # [Mx, My, Mz] design moment about the pin centre [Nm]


def launch_load_cases(mass=M_ATTACHED, r_g=R_G_STOWED, f_d=F_D, n_x=N_X, n_y=N_Y, n_z=N_Z):
    """All signed combinations of the load factors (8 for the report)."""
    cases = []
    for k, (nz, nx, ny) in enumerate(product(n_z, n_x, n_y), start=1):
        F = f_d * mass * G0 * np.array([nx, ny, nz])
        M = np.cross(np.asarray(r_g, float), F)
        cases.append(LoadCase(f"LC{k}", F, M))
    return cases


# Thermal load cases (report section "Thermal load fail check"). The thermal force per fastener
# (ECSS-E-HB-32-23A eq. 6.3.21) acts along the fastener axis (y). It acts on every fastener, so
# N_FASTENERS * F_dT is added to Fy (the Fy/n term then gives F_dT on each fastener):
#   hot case, launch: LC1 with F_dT = -70.95 N per fastener (wall and lug)
#   cold case, orbit: largest in-orbit loads with F_dT = +146.21 N (lug, the larger of lug 146.21 / wall 105.67)
# Ti-15-3 bolt, t2 = 1.49 mm.
N_FASTENERS = 4
F_DT_HOT = -70.95241543   # [N]
F_DT_COLD = 146.2093      # [N]
ORBIT_F = np.array([-2.054e-5, 0.0, 400.0])   # [N]
ORBIT_M = np.array([22.22, 0.0, 2.896e-5])    # [Nm]


def thermal_load_cases(n_fasteners=N_FASTENERS):
    lc1 = launch_load_cases()[0]
    return [LoadCase("LC9", lc1.F + np.array([0.0, n_fasteners * F_DT_HOT, 0.0]), lc1.M.copy()),
            LoadCase("LC10", ORBIT_F + np.array([0.0, n_fasteners * F_DT_COLD, 0.0]), ORBIT_M.copy())]


def design_load_cases(include_thermal=True):
    """The 8 launch cases, plus the 2 thermal cases (LC9 hot/launch, LC10 cold/orbit)."""
    return launch_load_cases() + (thermal_load_cases() if include_thermal else [])


CSV_HEADER = ["name", "Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"]


def load_cases_from_csv(path):
    """Read design load cases (already including f_d) from a CSV with CSV_HEADER columns."""
    import csv
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [LoadCase(r["name"], np.array([float(r[c]) for c in CSV_HEADER[1:4]]),
                     np.array([float(r[c]) for c in CSV_HEADER[4:]])) for r in rows]


def load_cases_to_csv(cases, path):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(CSV_HEADER)
        for c in cases:
            wr.writerow([c.name, *(f"{v:.3f}" for v in (*c.F, *c.M))])


if __name__ == "__main__":
    print(f"f_d = {F_D:.4f}")
    print(f"{'LC':<5}{'Fx':>9}{'Fy':>9}{'Fz':>9}{'Mx':>9}{'My':>9}{'Mz':>9}")
    for lc in design_load_cases():
        print(f"{lc.name:<5}" + "".join(f"{v:9.1f}" for v in (*lc.F, *lc.M)))
