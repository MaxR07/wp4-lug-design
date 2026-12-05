import matplotlib.pyplot as plt

P = 5240
D2 = 5.0
F_bry = 579

t_min = P / (D2 * F_bry)
t = [1.0 + 0.02 * i for i in range(101)]
stress = [P / (D2 * ti) for ti in t]

plt.figure(figsize=(8, 5))
plt.plot(t, stress, label=f"Bearing stress (P = {P/1000:.2f} kN)")
plt.axhline(F_bry, color="black", linestyle="--", label=f"Allowable = {F_bry} MPa")
plt.plot(t_min, F_bry, "ro", label=f"Minimum thickness = {t_min:.2f} mm")

plt.annotate(f"t = {t_min:.3f} mm", (t_min, F_bry),
             textcoords="offset points", xytext=(5, 10))
print(f"Minimum thickness = {t_min:.3f} mm")

plt.xlabel("Back-up plate thickness $t_2$ [mm]")
plt.ylabel(r"Bearing stress $\sigma_{br}$ [MPa]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("bearing_thickness_aluminium.png", dpi=300)
plt.show()

from math import pi, sqrt

t2 = 1.64

N = 12860
Dfi = 5
Fty = 869

tau_y = Fty / sqrt(3)
tau = N / (pi * Dfi * t2)
MS = tau_y / tau - 1

print(f"Shear stress:     {tau:.0f} MPa")
print(f"Margin of safety: {MS:.2f}")
print("PASS" if MS >= 0 else "FAIL")
