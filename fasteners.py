"""Fastener pattern analysis for the lug back-up plate (WP4 tasks 4.4 - 4.9).

Coordinates: the back-up plate and the vehicle wall lie in the x-z plane, y is normal to the
wall and points away from it (along the lug). The lug centre (where the loads enter the plate)
is at x = z = 0.

Steps (reader numbering):
  4.5  fastener c.g.:                x_cg = sum(A x)/sum(A),  z_cg = sum(A z)/sum(A)
  4.6  in-plane forces per fastener:  F/n  +  M_cgy * A * r / sum(A r^2)   (perpendicular to r)
  4.7  bearing:                       sigma_br = P_i / (D2 t)    for back-up plate (t2) and wall (t3)
  4.8  out-of-plane force:            Fy/n  +  bending from Mx and Mz about the fastener c.g.
  4.9  pull-through:                  tau = T_i / (pi D_fo t)  vs. shear allowable
"""
from dataclasses import dataclass

import numpy as np

# ------------------------------------------------------------------ standard metric fasteners
# d: nominal diameter, hole: ISO 273 medium clearance hole, head: ISO 4762 socket head diameter,
# nut: ISO 4032 nut width across flats (used as the bearing diameter on the wall side, conservative),
# washer: ISO 7089 washer outer diameter. All in mm.
FASTENERS = {
    "M3":  dict(d=3.0,  hole=3.4,  head=5.5,  nut=5.5,  washer=7.0),
    "M4":  dict(d=4.0,  hole=4.5,  head=7.0,  nut=7.0,  washer=9.0),
    "M5":  dict(d=5.0,  hole=5.5,  head=8.5,  nut=8.0,  washer=10.0),
    "M6":  dict(d=6.0,  hole=6.6,  head=10.0, nut=10.0, washer=12.0),
    "M8":  dict(d=8.0,  hole=9.0,  head=13.0, nut=13.0, washer=16.0),
    "M10": dict(d=10.0, hole=11.0, head=16.0, nut=16.0, washer=20.0),
    "M12": dict(d=12.0, hole=13.5, head=18.0, nut=18.0, washer=24.0),
}


@dataclass(frozen=True)
class PlateMaterial:
    """Allowables for the attached parts (SI units)."""
    name: str
    rho: float        # density [kg/m^3]
    F_br: float       # bearing allowable [Pa]
    F_s: float        # shear allowable for pull-through [Pa]
    composite: bool   # selects the fastener spacing rule (reader 4.4)
    t_min: float      # smallest thickness allowed [m]
    t_step: float     # thickness increment [m] (ply thickness for a laminate)


# Back-up plate = lug base, same material as the lug.
#   F_br: MMPDS-type bearing yield of annealed Ti-6Al-4V at e/D = 1.5 (lowest e/D used); VERIFY SOURCE.
#   F_s : shear yield from von Mises, F_ty / sqrt(3) (reader eq. 4.8), F_ty = 827 MPa.
TI6AL4V_PLATE = PlateMaterial("Ti-6Al-4V", rho=4430, F_br=1234e6, F_s=827e6 / 3 ** 0.5,
                              composite=False, t_min=1.0e-3, t_step=0.1e-3)
AL7075_PLATE = PlateMaterial("7075-T6", rho=2810, F_br=724e6, F_s=469e6 / 3 ** 0.5,
                             composite=False, t_min=1.0e-3, t_step=0.1e-3)

# Vehicle wall = CFRP T800S 40/50/10 shell from WP2, 2.5 mm (20 plies of 0.125 mm).
#   F_br and F_s are PLACEHOLDERS (typical quasi-isotropic carbon/epoxy values, reduced). A composite
#   has no yield point and von Mises does not apply, so these need a proper source before use.
CFRP_WALL = PlateMaterial("CFRP T800S (40/50/10)", rho=1600, F_br=600e6, F_s=90e6,
                          composite=True, t_min=2.5e-3, t_step=0.125e-3)
T_SHELL = 2.5e-3  # nominal shell thickness from WP2; extra wall thickness above this is a local pad-up

RHO_FASTENER = 7900.0  # steel / A286 placeholder, must differ from the plate material (reader 4.10)
# Fastener shank shear (not asked by the reader, but the in-plane loads go through the shank).
# Placeholder: A286 bolt, F_ty ~ 827 MPa -> shear yield F_ty / sqrt(3). Update once 4.10 picks the fastener.
F_SY_FASTENER = 827e6 / 3 ** 0.5


# ------------------------------------------------------------------ loads at the plate
def loads_at_plate(lc, L, include_My=True, include_Mx=True):
    """Move the design loads from the pin centre to the plate/wall interface (a distance L lower).

    M_plate = M_pin + (0, L, 0) x F   ->   Mx += L Fz,  Mz -= L Fx,  My unchanged.
    """
    Fx, Fy, Fz = lc.F
    Mx, My, Mz = lc.M
    Mx_p = (Mx if include_Mx else 0.0) + L * Fz
    Mz_p = Mz - L * Fx
    My_p = My if include_My else 0.0
    return np.array([Fx, Fy, Fz]), np.array([Mx_p, My_p, Mz_p])


# ------------------------------------------------------------------ 4.5 - 4.8
def fastener_cg(x, z, A):
    return np.sum(A * x) / np.sum(A), np.sum(A * z) / np.sum(A)


def fastener_forces(x, z, D2, F, M, x_app=0.0, z_app=0.0):
    """Per-fastener forces for one load case.

    x, z  : fastener centres [m];  D2: fastener diameter [m]
    F, M  : forces / moments at the load introduction point (x_app, 0, z_app) on the plate
    Returns a dict of arrays: in-plane components and resultant P (4.6-4.7) and tension T (4.8).
    """
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = len(x)
    A = np.full(n, np.pi * D2 ** 2 / 4)
    x_cg, z_cg = fastener_cg(x, z, A)
    dx, dz = x - x_cg, z - z_cg
    r = np.hypot(dx, dz)
    Fx, Fy, Fz = F
    Mx, My, Mz = M

    # 4.6: translate forces to the c.g.; extra moment about y if they do not act through it
    ex, ez = x_app - x_cg, z_app - z_cg
    M_cgy = My + (ez * Fx - ex * Fz)
    Mx_cg = Mx - ez * Fy          # same translation for the out-of-plane moments
    Mz_cg = Mz + ex * Fy

    F_x_direct = np.full(n, Fx / n)
    F_z_direct = np.full(n, Fz / n)
    k = M_cgy / np.sum(A * r ** 2)
    F_x_M = k * A * dz            # force from M_cgy, perpendicular to r: (dz, -dx) direction
    F_z_M = -k * A * dx
    F_ip_x = F_x_direct + F_x_M
    F_ip_z = F_z_direct + F_z_M
    P = np.hypot(F_ip_x, F_ip_z)

    # 4.8: tension (+, away from wall) from Fy and bending about the c.g.
    # Lever arm for Mx is dz, for Mz is dx (beam theory on the fastener group).
    T_Fy = np.full(n, Fy / n)
    # A single row (all dz = 0) cannot react Mx, a single column cannot react Mz: infinite load.
    if np.any(np.abs(dz) > 1e-12):
        T_Mx = -Mx_cg * A * dz / np.sum(A * dz ** 2)
    else:
        T_Mx = np.full(n, np.inf if abs(Mx_cg) > 1e-9 else 0.0)
    if np.any(np.abs(dx) > 1e-12):
        T_Mz = Mz_cg * A * dx / np.sum(A * dx ** 2)
    else:
        T_Mz = np.full(n, np.inf if abs(Mz_cg) > 1e-9 else 0.0)
    T = T_Fy + T_Mx + T_Mz

    return dict(x=x, z=z, dx=dx, dz=dz, r=r, x_cg=x_cg, z_cg=z_cg, M_cgy=M_cgy,
                F_x_direct=F_x_direct, F_z_direct=F_z_direct, F_x_M=F_x_M, F_z_M=F_z_M,
                P=P, T_Fy=T_Fy, T_Mx=T_Mx, T_Mz=T_Mz, T=T)


# ------------------------------------------------------------------ 4.7 and 4.9
def bearing_stress(P, D2, t):
    return P / (D2 * t)


def pull_through_stress(T, D_fo, t):
    """Shear on the cylinder of diameter D_fo through the part (reader 4.9, Fig. 4.7).
    Only tension pulls the head/nut through, so compressive loads give zero."""
    return np.maximum(T, 0.0) / (np.pi * D_fo * t)


def required_thickness(P_max, T_max, D2, D_fo, mat):
    """Smallest thickness (rounded up to mat.t_step, at least mat.t_min) passing bearing and pull-through."""
    t_br = P_max / (D2 * mat.F_br)
    t_pt = max(T_max, 0.0) / (np.pi * D_fo * mat.F_s)
    t_req = max(t_br, t_pt)
    t = max(mat.t_min, np.ceil(t_req / mat.t_step - 1e-9) * mat.t_step)
    return t, t_req


def fastener_shear_ms(P_max, D2, F_sy=F_SY_FASTENER):
    """Single shear plane at the plate/wall interface: tau = P / (pi D2^2 / 4)."""
    return float(F_sy / (P_max / (np.pi * D2 ** 2 / 4)) - 1)


def margins(P_max, T_max, D2, D_fo, t, mat):
    with np.errstate(divide="ignore"):
        ms_br = mat.F_br / bearing_stress(P_max, D2, t) - 1
        ms_pt = mat.F_s / pull_through_stress(T_max, D_fo, t) - 1
    return float(ms_br), float(ms_pt)
