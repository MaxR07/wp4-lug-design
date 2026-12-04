"""Digitised lug design curves from Bruhn (1973), section D1 (WP4 reader, Appendix A).

All curves were read by hand from the scanned figures in the WP4 reader, so expect an
uncertainty of roughly +/-0.02 to 0.03 on the factors. Values outside the plotted range are
clamped to the nearest end of the curve (see the functions below).

Figure / curve used                                 Why
- Fig. D1.12, curve 1 (Kt, net-section tension)     4130 steel & 2014/7075-T6 plate <= 0.5 in.
                                                    Ti-6Al-4V is not in Bruhn; curve 1 (high-strength
                                                    steel) is taken as the closest match.
- Fig. D1.14 (Kbry, shear-bearing yield)            "For all materials".
- Fig. D1.15, curve 3 (Kty, transverse yield)       "Kty for all aluminium and steel alloys";
                                                    used for Ti-6Al-4V as well.
"""
import numpy as np

# ---------------------------------------------------------------- Fig. D1.12, curve 1
KT_WD = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 4.75, 5.0])
KT_C1 = np.array([1.00, 0.99, 0.975, 0.95, 0.93, 0.925, 0.90, 0.865, 0.83, 0.77])

# ---------------------------------------------------------------- Fig. D1.14
KBRY_ED = np.array([0.5, 0.71, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
KBRY_TD = np.array([0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40, 0.60])
KBRY = np.array([
    # e/D: 0.5  0.71  1.0   1.5   2.0    2.5    3.0    4.0
    [0.0, 0.50, 0.76, 0.89, 0.954, 0.980, 0.993, 1.000],  # t/D = 0.06
    [0.0, 0.50, 0.81, 1.01, 1.090, 1.120, 1.130, 1.140],  # 0.08
    [0.0, 0.50, 0.84, 1.11, 1.200, 1.230, 1.250, 1.250],  # 0.10
    [0.0, 0.50, 0.86, 1.17, 1.265, 1.300, 1.320, 1.320],  # 0.12
    [0.0, 0.50, 0.87, 1.26, 1.350, 1.400, 1.410, 1.420],  # 0.15
    [0.0, 0.50, 0.89, 1.36, 1.460, 1.500, 1.510, 1.520],  # 0.20
    [0.0, 0.50, 0.90, 1.48, 1.580, 1.615, 1.635, 1.645],  # 0.30
    [0.0, 0.50, 0.90, 1.48, 1.620, 1.660, 1.690, 1.710],  # 0.40
    [0.0, 0.50, 0.90, 1.48, 1.630, 1.695, 1.735, 1.760],  # 0.60 and higher
])

# ---------------------------------------------------------------- Fig. D1.15, curve 3
KTY_AR = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
KTY_C3 = np.array([0.0, 0.23, 0.47, 0.69, 0.88, 1.05, 1.18, 1.31])


def kt(w_over_d):
    """Net-section tension efficiency factor (Fig. D1.12, curve 1). Valid for 1 <= W/D <= 5."""
    return np.interp(w_over_d, KT_WD, KT_C1)


def kbry(e_over_d, t_over_d):
    """Shear-bearing yield factor (Fig. D1.14), bilinear in (e/D, t/D).

    e/D is clamped to [0.5, 4.0]; t/D is clamped to [0.06, 0.6] (t/D > 0.6 uses the 0.6 curve,
    as Bruhn states; t/D < 0.06 is excluded by the design sweep instead).
    """
    e = np.clip(np.asarray(e_over_d, float), KBRY_ED[0], KBRY_ED[-1])
    t = np.clip(np.asarray(t_over_d, float), KBRY_TD[0], KBRY_TD[-1])
    e, t = np.broadcast_arrays(e, t)
    curves = np.stack([np.interp(e, KBRY_ED, row) for row in KBRY])  # (n_curves, ...)
    i = np.clip(np.searchsorted(KBRY_TD, t, side="right") - 1, 0, len(KBRY_TD) - 2)
    t0, t1 = KBRY_TD[i], KBRY_TD[i + 1]
    k0 = np.take_along_axis(curves, i[None], 0)[0]
    k1 = np.take_along_axis(curves, (i + 1)[None], 0)[0]
    return k0 + (k1 - k0) * (t - t0) / (t1 - t0)


def kty(aav_over_abr):
    """Transverse yield efficiency factor (Fig. D1.15, curve 3). Valid for 0 <= Aav/Abr <= 1.4."""
    return np.interp(aav_over_abr, KTY_AR, KTY_C3)
