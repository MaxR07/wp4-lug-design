"""Lug strength analysis (WP4 task 4.3), Bruhn section D1.13 with yield as failure condition.

Configuration: single lug with two flanges (clevis). The system tang sits between the
flanges; the pin runs along x. Flange mid-planes are a distance d = h + t1 apart.

Geometry of one flange (all in metres):
    D1  pin hole diameter
    w   flange width (along z)
    t1  flange thickness (along x)
    e   hole centre to flange end = w / 2 (round-ended lug)
    L   flange root (base plate) to pin centre, along y

All functions accept numpy arrays for the geometry so a whole design grid can be checked at once.
"""
import numpy as np

from bruhn_curves import kbry, kt, kty

COS45 = np.cos(np.pi / 4)


# ------------------------------------------------------------------ loads per flange
def flange_loads(lc, h, t1, fx_one_flange=True):
    """In-plane (y, z) loads on flanges A (x = +d/2) and B (x = -d/2), plus the Fx per flange.

    Fy, Fz are shared equally. My (about y) is reacted as opposite z-forces, Mz (about z) as
    opposite y-forces, on the two flanges: F1 = M / d. Mx (about the pin axis) is assumed to be
    carried by the attachment, as the reader instructs for 4.1.
    If Fx (or Fz) is zero, 10 % of P is used instead (reader 4.3, misalignment).
    """
    Fx, Fy, Fz = lc.F
    _, My, Mz = lc.M
    d = h + t1
    P = np.hypot(Fy, Fz)
    Fx = Fx if abs(Fx) > 0 else 0.1 * P
    Fz = Fz if abs(Fz) > 0 else 0.1 * P
    Fy_A, Fy_B = Fy / 2 + Mz / d, Fy / 2 - Mz / d
    Fz_A, Fz_B = Fz / 2 - My / d, Fz / 2 + My / d
    Fx_fl = abs(Fx) if fx_one_flange else abs(Fx) / 2
    return (Fy_A, Fz_A), (Fy_B, Fz_B), Fx_fl


def net_load(lc):
    """Net in-plane load P on the whole lug and its angle to the y axis (reader 4.3)."""
    _, Fy, Fz = lc.F
    return np.hypot(Fy, Fz), np.degrees(np.arctan2(abs(Fz), abs(Fy)))


# ------------------------------------------------------------------ Bruhn allowables (yield)
def axial_allowable(D1, w, t1, mat):
    """Axial yield allowable: min of net-section tension (eq. 6, F_tu -> F_ty) and
    shear-bearing yield (eq. 8 / Fig. D1.14)."""
    A_t = (w - D1) * t1
    A_br = D1 * t1
    P_tension = kt(w / D1) * mat.F_ty * A_t
    P_bearing = kbry(w / (2 * D1), t1 / D1) * mat.F_ty * A_br
    return np.minimum(P_tension, P_bearing), P_tension, P_bearing


def aav_over_abr(D1, w):
    """A_av / A_br for a round-ended lug (Fig. D1.15); t1 cancels."""
    h2 = h3 = 0.5 * (w - D1)
    h1 = h4 = h2 + 0.5 * D1 * (1 - COS45)
    h_av = 6.0 / (3.0 / h1 + 1.0 / h2 + 1.0 / h3 + 1.0 / h4)
    return h_av / D1


def transverse_allowable(D1, w, t1, mat):
    """Transverse yield allowable (eq. 11): P_ty = K_ty * A_br * F_ty."""
    return kty(aav_over_abr(D1, w)) * D1 * t1 * mat.F_ty


def oblique_ms(P_ax, P_tr, P_ax_allow, P_tr_allow):
    """Bruhn eq. 12-13: MS = 1 / (Ra^1.6 + Rtr^1.6)^0.625 - 1."""
    Ra = np.abs(P_ax) / P_ax_allow
    Rtr = np.abs(P_tr) / P_tr_allow
    return 1.0 / (Ra ** 1.6 + Rtr ** 1.6) ** 0.625 - 1.0


# ------------------------------------------------------------------ root bending
def root_stresses(Fy_fl, Fz_fl, Fx_fl, w, t1, L):
    """Stresses at the flange root, flange treated as a cantilever of length L.

    sigma_Fx    : out-of-plane bending from Fx (the check the reader asks for)
    sigma_comb  : Fx bending + in-plane bending from Fz + axial from Fy, all at the worst corner
    """
    sigma_Fx = 6 * Fx_fl * L / (w * t1 ** 2)
    sigma_Fz = 6 * np.abs(Fz_fl) * L / (t1 * w ** 2)
    sigma_ax = np.abs(Fy_fl) / (w * t1)
    return sigma_Fx, sigma_Fx + sigma_Fz + sigma_ax


# ------------------------------------------------------------------ full check
def check(D1, w, t1, mat, cases, h, L, pin_mat=None, fx_one_flange=True):
    """Margins of safety for every failure mode, minimised over all load cases and both flanges.

    Returns a dict of arrays (same shape as the geometry inputs) plus the index of the governing
    load case per mode.
    """
    pin_mat = pin_mat or mat
    D1, w, t1 = np.broadcast_arrays(*(np.asarray(v, float) for v in (D1, w, t1)))
    P_ax_allow, _, _ = axial_allowable(D1, w, t1, mat)
    P_tr_allow = transverse_allowable(D1, w, t1, mat)
    A_pin = np.pi * D1 ** 2 / 4

    modes = ("lug_oblique", "root_bending_Fx", "root_combined", "pin_shear")
    ms = {m: np.full(D1.shape, np.inf) for m in modes}
    gov = {m: np.zeros(D1.shape, int) for m in modes}

    old_err = np.seterr(divide="ignore")  # an all-zero load case gives MS = inf, which is fine
    for k, lc in enumerate(cases):
        flA, flB, Fx_fl = flange_loads(lc, h, t1, fx_one_flange)
        for Fy_fl, Fz_fl in (flA, flB):
            sig_fx, sig_comb = root_stresses(Fy_fl, Fz_fl, Fx_fl, w, t1, L)
            P_fl = np.hypot(Fy_fl, Fz_fl)
            # pin in double shear through flange - tang - flange: each shear plane takes the flange load
            tau_pin = P_fl / A_pin
            this = {
                "lug_oblique": oblique_ms(Fy_fl, Fz_fl, P_ax_allow, P_tr_allow),
                "root_bending_Fx": mat.F_ty / sig_fx - 1,
                "root_combined": mat.F_ty / sig_comb - 1,
                "pin_shear": pin_mat.F_sy / tau_pin - 1,
            }
            for m in modes:
                worse = this[m] < ms[m]
                ms[m] = np.where(worse, this[m], ms[m])
                gov[m] = np.where(worse, k, gov[m])

    np.seterr(**old_err)
    ms["min"] = np.minimum.reduce([ms[m] for m in modes])
    return ms, gov


def mass(D1, w, t1, L, mat, h=0.0, pin_mat=None):
    """Mass of the two flanges (rectangle L x w + semicircular end - hole) plus the pin
    (solid cylinder of length h + 2 t1, head and nut ignored). Base plate excluded (see 4.4).
    Without the pin the optimiser would favour the largest hole, since it removes flange material."""
    pin_mat = pin_mat or mat
    area = L * w + np.pi * w ** 2 / 8 - np.pi * D1 ** 2 / 4
    m_pin = np.pi * D1 ** 2 / 4 * (h + 2 * t1) * pin_mat.rho
    return 2 * area * t1 * mat.rho + m_pin
