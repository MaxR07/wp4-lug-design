"""Material data used in the lug design (SI units: Pa, kg/m^3).

Values are MMPDS-type design values for room temperature. The report currently quotes two
different yield strengths for Ti-6Al-4V (828 and 880 MPa); pick one source and cite it,
then update the numbers here so the code and the report agree.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    F_tu: float   # ultimate tensile strength [Pa]
    F_ty: float   # tensile yield strength [Pa]
    E: float      # Young's modulus [Pa]
    rho: float    # density [kg/m^3]
    alpha: float  # thermal expansion coefficient [1/K] (needed later in 4.10/4.11)

    @property
    def F_sy(self):
        """Shear yield strength from von Mises (reader eq. 4.8): tau_y = F_ty / sqrt(3)."""
        return self.F_ty / 3 ** 0.5


TI6AL4V = Material("Ti-6Al-4V (annealed)", F_tu=896e6, F_ty=827e6, E=113.8e9, rho=4430, alpha=8.6e-6)
AL7075_T6 = Material("Al 7075-T6 (plate)", F_tu=538e6, F_ty=469e6, E=71.7e9, rho=2810, alpha=23.4e-6)

MATERIALS = {"Ti-6Al-4V": TI6AL4V, "7075-T6": AL7075_T6}
