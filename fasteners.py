"""Fastener data and fastener forces for the lug back-up plate (WP4 reader 4.5 - 4.8).

Coordinates: the back-up plate and the vehicle wall lie in the x-z plane, y is normal to the
wall and points away from it (along the lug). The lug centre (where the loads enter the plate)
is at x = z = 0.

Steps (reader numbering):
  4.5  fastener c.g.:                x_cg = sum(A x)/sum(A),  z_cg = sum(A z)/sum(A)
  4.6  in-plane forces per fastener:  F/n  +  M_cgy * A * r / sum(A r^2)   (perpendicular to r)
  4.8  out-of-plane force:            Fy/n  +  bending from Mx and Mz about the fastener c.g.
"""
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
