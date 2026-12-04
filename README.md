# WP4 – solar array lug and back-up plate sizing

This is the Python code behind the attachment design in our AE2111-I WP4 report. It has two parts:

1. **Lug sizing** (report Section 2, Lug sizing): the pin hole **D1**, flange width **w** and flange thickness **t1**, with the Bruhn method from the WP4 reader and yield as the failure condition.
2. **Back-up plate and fastener sizing** (report Section 3.1): the fastener diameter **D2**, the fastener positions and the plate size **W × H**, with a von Mises check on the fastener shank.

Both parts check all 8 launch load cases and report a margin of safety (MS) for each failure mode.

## How to run

You need Python 3.9 or newer with `numpy` and `matplotlib` (`pip install -r requirements.txt`). The interface uses `tkinter`, which comes with Python.

```
python loads.py                                        # print the 8 design load cases (report Section 2, Launch Loads)
python design_lug.py --check 10 47.5 6.5               # check the final lug: D1 w t1 in mm
python design_lug.py                                   # full lug run: grid search for the lightest lug, LaTeX tables
python backplate_sizing.py --material Ti-6Al-4V --direct 4   # back-up plate: 4 fasteners, as used in the report
python lug_gui.py                                      # graphical interface for both parts
```

In the interface, the **Back-up plate sizing** tab gives the same result with the option *Direct: material + n at corners*, material Ti-6Al-4V and n = 4.

## Loads (`loads.py`)

The design loads at the pin centre are F = f_d · m · g0 · n and M = r_G × F, with:
- attached mass m = 24.14 kg and the stowed centre of mass r_G;
- the Ariane 6 load factors n_x = ±2, n_y = ±2 and n_z = −6 or +2.5, which gives 8 combinations;
- the design factor f_d = 1.8975. It already contains the factor of safety and the 1.15 fitting factor, so the code uses SF = 1.0 on top of these loads.

The load cases can also be read from a CSV file (`--loads file.csv`, columns `name,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm`) or edited in the interface's *Load cases* tab.

## Part 1: lug sizing (`lug.py`, `design_lug.py`)

The lug is a clevis: two flanges with the system tang between them. Their mid-planes are d = h + t1 apart.

1. **Loads per flange.** Fy and Fz are split equally over the two flanges. My and Mz are carried as opposite forces on the two flanges, F1 = M / d. Mx is carried by the lug, as the reader instructs.
2. **Bruhn lug check for oblique loads** (reader 4.3), per flange, with F_ty instead of F_tu (design against yield):
   - axial allowable = min(K_t · F_ty · (w − D1) · t1, K_bry · F_ty · D1 · t1);
   - transverse allowable = K_ty · F_ty · D1 · t1, with K_ty from A_av / A_br;
   - interaction: MS = 1 / (R_a^1.6 + R_tr^1.6)^0.625 − 1.
   - The Bruhn curves (`bruhn_curves.py`) were read from the reader's charts, using the high-strength steel curves for Ti-6Al-4V. Outside a curve's plotted range the end value is used.
3. **Bending from Fx:** one flange takes all of Fx as a cantilever of length L, σ = 6 · Fx · L / (w · t1²).
4. **Combined root stress:** bending from Fx, in-plane bending from the flange's z-load and the axial stress from its y-load, added at the most critical corner of the root section.
5. **Pin shear:** double shear, τ = P_flange / (π · D1² / 4), compared with the shear yield stress F_ty / √3 (von Mises).
6. **Search:** `design_lug.py` evaluates every combination of D1, w and t1 in 0.5 mm steps and keeps the lightest design with every MS ≥ 0.

**Result** (Ti-6Al-4V, F_ty = 827 MPa, h = 30 mm, L = 82 mm): D1 = 10 mm, w = 47.5 mm, t1 = 6.5 mm, mass 286 g (two flanges and pin).

| Failure mode | MS (all in LC1) |
|---|---|
| Lug, oblique load (Bruhn) | 2.925 |
| Root bending from Fx | 2.755 |
| **Root combined stress** | **0.005** (governs) |
| Pin shear | 1.094 |

## Part 2: back-up plate and fastener sizing (`backplate_sizing.py`, `fasteners.py`)

Four fasteners are placed at the corners of the back-up plate, and the program solves for the fastener diameter.

1. **Loads at the wall.** The loads are moved from the pin to the plate over the distance L: Mx += L · Fz and Mz −= L · Fx.
2. **Forces per fastener**, for every load case and every fastener (reader 4.5 – 4.8):
   - in-plane (shear) force V_i: Fx / n and Fz / n, plus the torsion My · r_i / Σr²;
   - out-of-plane (normal) force N_i: Fy / n, plus the bending terms Mx · dz_i / Σdz² and Mz · dx_i / Σdx².
   - Only tension loads the fastener, N⁺ = max(N, 0). Compression goes through contact between the plate and the wall.
3. **Stresses** over the fastener cross-section A = π · D2² / 4: σ = N⁺ / A and τ = V / A.
4. **Mohr's circle** (plane stress): centre C = σ / 2, radius R = √((σ/2)² + τ²), so σ₁ = C + R and σ₂ = C − R.
5. **von Mises:** σ_vm = √(σ₁² − σ₁σ₂ + σ₂²) = √(σ² + 3τ²) ≤ σ_y / SF.
6. **Positions.** The fasteners sit at the corners, where the lever arms for the moments are largest:
   - z at the plate edge, z = w/2 − 1.5 · D2. The plate is at least as tall as the lug (H ≥ w), so this costs nothing;
   - x as close to the lug as the clearance allows, x = (h + 2 · t1)/2 + 1.5 · D2, which gives the smallest plate;
   - plate W = 2 · (x + 1.5 · D2), H = w. The edge distance is 1.5 · D2 (reader 4.4).
7. **Solve for D2.** Because all fasteners have the same area, the strength condition can be written in forces:
   π · D2² / 4 · σ_y / SF = max over fasteners and load cases of √((N⁺)² + 3V²).
   The positions depend on D2, so this one equation in D2 is solved by bisection. The result is rounded up to the next standard size (M3 – M12) and checked again at that size.
8. **Hand check:** with all terms added as absolute values, N = (|Fy| + |Mx|/z + |Mz|/x)/4 and V = (√(Fx² + Fz²) + |My|/√(x² + z²))/4, which gives a slightly conservative D2.

**Result** (Ti-6Al-4V, σ_y = 827 MPa, SF = 1.0):

- exact solution D2 = 4.81 mm → **4 × M5** at x = ±29.00 mm, z = ±16.25 mm;
- back-up plate **73.0 × 47.5 mm**;
- critical point: fastener 4 in LC1, N = 12 410 N and V = 5046 N, so σ = 632.0 MPa and τ = 257.0 MPa;
- Mohr's circle: σ₁ = 723.3 MPa, σ₂ = −91.3 MPa;
- von Mises stress 773.1 MPa, **MS = 0.070** (Tresca would give 814.7 MPa).

The program prints a note that the row pitch (6.5 · D2) is above the reader's 2 – 3 · D2. This is deliberate: the rows are placed at the plate edges to give Mx the longest lever arm. The report discusses this choice.

## Output files (`output/`)

| File | Content |
|---|---|
| `lug_loads.csv`, `tab_lug_loads.tex` | The 8 design load cases |
| `tab_lug_design.tex`, `tab_lug_materials.tex` | Lug design and its margins of safety |
| `tab_backplate_sizing.tex` | Back-up plate design and the critical fastener |
| `tab_backplate_coordinates.tex`, `backplate_coordinates.csv` | Fastener positions and their forces in LC1 |
| `fig_backplate_4xM5` | The back-up plate to scale, with the fastener forces |
| `fig_mohr_4xM5` | Mohr's circle of the critical fastener |
| `fig_vonmises_4xM5` | von Mises (and Tresca) yield envelope with the design point |

Each figure is saved as a vector PDF and as a PNG.

## Files

| File | What it does |
|---|---|
| `loads.py` | The 8 launch load cases; reads and writes load-case CSV files |
| `materials.py` | Lug material data (Ti-6Al-4V, Al 7075-T6) |
| `bruhn_curves.py` | Bruhn charts D1.12 (K_t), D1.14 (K_bry) and D1.15 (K_ty) |
| `lug.py` | Lug analysis: loads per flange, Bruhn check, root stresses, pin shear, mass |
| `design_lug.py` | Lug grid search and LaTeX export |
| `fasteners.py` | Standard fastener sizes, loads at the wall and the force on each fastener |
| `backplate_sizing.py` | Back-up plate sizing: von Mises check, direct solve, report tables and figures |
| `lug_gui.py` | Graphical interface for both parts |
