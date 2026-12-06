# Solar array lug and back-up plate sizing

**AE2111-I Spacecraft Design · Work Package 4 · Earth Spectral Orbiter**

> [!NOTE]
> This README was written entirely by an AI assistant (Claude, by Anthropic). The numbers in it come from running the code in this repository.

This repository contains the Python code behind the solar array attachment designed in our WP4 report:

| Part | What it sizes | Report section | Method |
|---|---|---|---|
| **1. Lug** | pin hole D1, flange width w, flange thickness t1 | Section 2, *Lug sizing* | Bruhn lug analysis (WP4 reader), yield as failure condition |
| **2. Back-up plate** | fastener diameter D2, fastener positions, plate W × H | Section 3.1 | Mohr's circle + von Mises at the critical fastener |

Both parts check all **10 load cases** (8 launch cases and 2 thermal cases) and give a margin of safety (MS) for every failure mode.

---

## Contents

- [Quick start](#quick-start)
- [Results](#results)
- [Loads](#loads)
- [Part 1: lug sizing](#part-1-lug-sizing)
- [Part 2: back-up plate and fastener sizing](#part-2-back-up-plate-and-fastener-sizing)
- [Output files](#output-files)
- [Repository structure](#repository-structure)

---

## Quick start

Requires **Python 3.9+** with `numpy` and `matplotlib`. The interface uses `tkinter`, which comes with Python.

```bash
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python loads.py` | Print the 10 design load cases |
| `python design_lug.py --check 10 47.5 6.5` | Check the final lug (D1, w, t1 in mm) |
| `python design_lug.py` | Search for the lightest lug and write the LaTeX tables |
| `python backplate_sizing.py` | Size the back-up plate: Ti-15-3 fasteners, 4 fasteners (the report design) |
| `python backplate_sizing.py --criterion tresca` | The same design, checked with Tresca for comparison |
| `python mass_check.py` | Total mass of plate and fasteners for M5, M6 and M8 (checks that the smallest plate is the lightest) |
| `python bearing_pullthrough.py` | Bearing and pull-through thickness of the back-up plate with margins, for Ti-6Al-4V (4 x M5) and Al 7075-T73 (4 x M4), plus the bearing plots in `output/` |
| `python lug_gui.py` | Graphical interface for both parts |

`backplate_sizing.py` also accepts `--material`, `--n` (number of fasteners, a multiple of 4), `--sf`, the lug geometry (`--w --t1 --h --L`) and `--loads file.csv`. Run it with `--help` for the full list.

---

## Results

### Lug (Ti-6Al-4V, F_ty = 827 MPa, h = 30 mm, L = 82 mm)

**D1 = 10 mm · w = 47.5 mm · t1 = 6.5 mm · mass 286 g** (two flanges and pin)

| Failure mode | MS | Load case |
|---|---:|:---:|
| Lug, oblique load (Bruhn) | 2.922 | LC9 |
| Flange root, bending from Fx | 2.755 | LC1 |
| **Flange root, combined stress** | **0.004** | **LC9** (governs) |
| Pin, double shear | 1.093 | LC9 |

### Back-up plate (Ti-15-3 fasteners, σ_y = 985 MPa, SF = 1.0)

**4 × M5 at x = ±29.00 mm, z = ±16.25 mm · plate 73.0 × 47.5 mm · MS = +0.274**

| Quantity | Value |
|---|---|
| Exact required diameter | D2 = 4.36 mm → next standard size **M5** |
| Critical point | fastener 4, load case LC1 |
| Forces | N = 12 410 N (tension), V = 5046 N (shear) |
| Stresses | σ = 632.0 MPa, τ = 257.0 MPa |
| Principal stresses | σ₁ = 723.3 MPa, σ₂ = −91.3 MPa |
| von Mises stress | **773.1 MPa** (Tresca: 814.7 MPa, MS = +0.209) |

<p align="center">
  <img src="output/fig_backplate_4xM5.png" width="48%" alt="Back-up plate layout with fastener forces">
  <img src="output/fig_vonmises_4xM5.png" width="48%" alt="von Mises and Tresca yield envelopes with the design point">
</p>

---

## Loads

`loads.py` builds the design loads at the pin centre:

$$\mathbf{F} = f_d \, m \, g_0 \, \mathbf{n}, \qquad \mathbf{M} = \mathbf{r}_G \times \mathbf{F}$$

- attached mass m = 24.14 kg, stowed centre of mass r_G;
- Ariane 6 load factors n_x = ±2, n_y = ±2 and n_z = −6 or +2.5, which gives 8 combinations;
- design factor f_d = 1.8975. It already contains the factor of safety and the 1.15 fitting factor, so the code uses **SF = 1.0** on top of these loads.

Two thermal load cases are added (report section *Thermal load fail check*). The thermal force per fastener (ECSS-E-HB-32-23A eq. 6.3.21, Ti-15-3 bolt, t2 = 1.49 mm) acts along y on every fastener, so 4 × F_ΔT is added to F_y:

- LC9, hot case at launch: LC1 with F_ΔT = −70.95 N per fastener (F_y = −1182.2 N);
- LC10, cold case in orbit: the largest in-orbit loads (F_z = 400 N, M_x = 22.22 Nm) with F_ΔT = +146.21 N per fastener (lug, the larger of lug and wall).

LC9 and LC10 do not change the fastener result (LC1 still governs). `bearing_pullthrough.py` also prints the pull-through check of the Ti plate with LC9. With the report convention (largest |N|, compression as pull-out) 1.49 mm gives MS = −0.0004 and 1.50 mm is needed. Taking only tension, the hot thermal force lowers the bolt tension and pull-through is not affected.

Load cases can also be read from a CSV file (`--loads file.csv`, columns `name,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm`) or edited in the interface's *Load cases* tab.

---

## Part 1: lug sizing

*Files: `lug.py`, `design_lug.py`, `bruhn_curves.py`, `materials.py`*

The lug is a **clevis**: two flanges with the system tang between them, with the flange mid-planes d = h + t1 apart.

1. **Loads per flange.** Fy and Fz are split equally over the two flanges. My and Mz are carried as opposite forces on the flanges, F1 = M / d. Mx is carried by the lug, as the reader instructs.
2. **Bruhn lug check for oblique loads** (reader 4.3), per flange, with F_ty instead of F_tu (design against yield):

   $$P_{ax,allow} = \min\left(K_t F_{ty} (w - D_1) t_1,\; K_{bry} F_{ty} D_1 t_1\right), \qquad P_{tr,allow} = K_{ty} F_{ty} D_1 t_1$$

   $$MS = \left(R_a^{1.6} + R_{tr}^{1.6}\right)^{-1/1.6} - 1$$

   The Bruhn charts are digitised in `bruhn_curves.py`. Ti-6Al-4V uses the high-strength steel curves, and outside a curve's plotted range its end value is used.
3. **Bending from Fx.** One flange takes all of Fx as a cantilever of length L: σ = 6 Fx L / (w t1²).
4. **Combined root stress.** Bending from Fx, in-plane bending from the flange's z-load and the axial stress from its y-load, added at the most critical corner of the root section.
5. **Pin shear.** Double shear, τ = P_flange / (π D1² / 4), compared with the shear yield stress F_ty / √3 (von Mises in pure shear).
6. **Search.** `design_lug.py` evaluates every combination of D1, w and t1 in 0.5 mm steps and keeps the lightest design with every MS ≥ 0.

---

## Part 2: back-up plate and fastener sizing

*Files: `backplate_sizing.py`, `fasteners.py`*

Four fasteners sit at the **corners** of the back-up plate, where the lever arms for the moments are largest. The program solves for the fastener diameter.

**1. Loads at the wall.** The loads are moved from the pin to the plate over the distance L:

$$M_{x,w} = M_x + L F_z, \qquad M_{y,w} = M_y, \qquad M_{z,w} = M_z - L F_x$$

**2. Forces per fastener** (reader 4.5 – 4.8), for every fastener and every load case:

$$V_i = \sqrt{F_{x,i}^2 + F_{z,i}^2}, \quad F_{x,i} = \frac{F_x}{n} + \frac{M_{y,w} A_i d_{z,i}}{\sum A_j r_j^2}, \quad F_{z,i} = \frac{F_z}{n} - \frac{M_{y,w} A_i d_{x,i}}{\sum A_j r_j^2}$$

$$N_i = \frac{F_y}{n} - \frac{M_{x,w} A_i d_{z,i}}{\sum A_j d_{z,j}^2} + \frac{M_{z,w} A_i d_{x,i}}{\sum A_j d_{x,j}^2}, \qquad N_i^+ = \max(N_i, 0)$$

Only tension loads the fastener. Compression goes through contact between the plate and the wall.

**3. Stresses, Mohr's circle and von Mises** over the fastener cross-section A = π D2² / 4:

$$\sigma = \frac{N_i^+}{A}, \quad \tau = \frac{V_i}{A}, \qquad \sigma_{1,2} = \frac{\sigma}{2} \pm \sqrt{\left(\frac{\sigma}{2}\right)^2 + \tau^2}$$

$$\sigma_{vm} = \sqrt{\sigma_1^2 - \sigma_1 \sigma_2 + \sigma_2^2} = \sqrt{\sigma^2 + 3\tau^2} \le \frac{\sigma_y}{SF}$$

**4. Positions.** They depend on D2 (edge distance 1.5 D2, reader 4.4):

| | Rule | Why |
|---|---|---|
| Rows | z = w/2 − 1.5 D2 | at the plate edge; the plate is at least as tall as the lug (H ≥ w), so this costs nothing |
| Columns | x = (h + 2 t1)/2 + 1.5 D2 | as close to the lug flanges as the clearance allows, for the smallest plate |
| Plate | W = 2 (x + 1.5 D2), H = w | |

**5. Solve for D2.** All fasteners have the same area, so the area comes out of the square root and the strength condition can be written in forces:

$$\frac{\pi D_2^2}{4} \cdot \frac{\sigma_y}{SF} = \max_{i,\,LC} \sqrt{\left(N_i^+\right)^2 + 3 V_i^2}$$

Because the positions change with D2, this single equation is solved by **bisection**. The result is rounded up to the next standard size (M3 – M12) and checked again at that size.

**6. Hand check.** With all terms added as absolute values, N = (|Fy| + |Mx|/z + |Mz|/x)/4 and V = (√(Fx² + Fz²) + |My|/√(x² + z²))/4. This gives a slightly conservative D2 = 4.51 mm, against 4.36 mm exact.

**7. Mass check** (`mass_check.py`). The solve gives the smallest plate area, assuming that this is also the lightest. A larger D2, however, makes the plate thinner and the fasteners heavier. The plate thickness is the larger of bearing, t2 = max P_i / (D2 F_bry) (reader 4.7), and pull-through, t2 = max |N_i| / (π D_fi τ_y) (reader 4.9: shear at the inner edge of the head, D_fi = clearance hole, τ_y = F_ty/√3, compression included per A-20). The script computes the plate mass and the mass of the bolts (ISO 4762) and nuts (DIN 934 table for width across flats and height) for the chosen size and the next two sizes:

| Size | t2 [mm] | Plate [g] | Fasteners [g] | Total [g] |
|---|---:|---:|---:|---:|
| **M5** | 1.48 | 22.1 | 13.5 | **35.6** |
| M6 | 1.35 | 21.6 | 24.0 | 45.6 |
| M8 | 1.23 | 22.1 | 52.0 | 74.1 |

(Ti-6Al-4V plate with F_bry = 1179 MPa and F_ty = 869.5 MPa, Ti-15-3 bolts, steel nuts.) Pull-through governs for every size. The plate mass stays nearly constant, as the thinner plate is offset by its larger area, while the fasteners get heavier, so M5 is the lightest. Use `--bearing`, `--fty`, `--material`, `--sigma-y`, `--rho` and `--nut-rho` for other materials.

> **Row pitch.** The program notes that the row pitch (6.5 D2) is above the reader's 2 – 3 D2 guideline. This is deliberate: the rows are placed at the plate edges to give Mx the longest lever arm, without making the plate larger. The report discusses this choice.

In the interface, the **Back-up plate sizing** tab runs the same solve. Click *Size back-up plate* to see the Mohr's circle, the von Mises envelope, the forces on every fastener and a to-scale drawing of the plate. Below the fastener forces, a *Mass check* table shows the plate thickness and the total mass for the chosen size and the next two sizes. The bearing allowable of the plate can be set in the *Bearing allow.* field.

---

## Output files

All files in `output/` are written by the scripts. Figures are saved as vector PDF (for LaTeX) and PNG.

| File | Content |
|---|---|
| `lug_loads.csv`, `tab_lug_loads.tex` | The 10 design load cases |
| `tab_lug_design.tex`, `tab_lug_materials.tex` | Lug design and its margins of safety |
| `tab_backplate_sizing.tex` | Back-up plate design and the critical fastener |
| `tab_backplate_coordinates.tex`, `backplate_coordinates.csv` | Fastener positions and forces in LC1 |
| `tab_mass_check.tex` | Plate and fastener mass per fastener size |
| `fig_backplate_4xM5` | The back-up plate to scale, with the fastener forces |
| `fig_mohr_4xM5` | Mohr's circle of the critical fastener |
| `fig_vonmises_4xM5` | von Mises and Tresca yield envelopes with the design point |

---

## Repository structure

```
├── loads.py              # the 8 launch and 2 thermal load cases; CSV import and export
├── materials.py          # lug material data (Ti-6Al-4V, Al 7075-T73, Al 7075-T6)
├── bruhn_curves.py       # digitised Bruhn charts D1.12 (K_t), D1.14 (K_bry), D1.15 (K_ty)
├── lug.py                # lug analysis: loads per flange, Bruhn check, root stresses, pin shear, mass
├── design_lug.py         # lug grid search and LaTeX export
├── fasteners.py          # standard fastener sizes, loads at the wall, force on each fastener
├── backplate_sizing.py   # back-up plate sizing: Mohr's circle, von Mises, direct solve, tables and figures
├── mass_check.py         # total mass of plate and fasteners per size (verifies the minimum-area choice)
├── bearing_pullthrough.py # bearing and pull-through check of the back-up plate, Ti and Al (written by a group member, inputs set in the file)
├── lug_gui.py            # graphical interface for both parts
├── requirements.txt
└── output/               # tables, CSV files and figures used in the report
```
