# WP4 task 4.3 – lug sizing code

This code sizes the lug that attaches the solar array (pin hole **D1**, flange width **w**, flange thickness **t1**). It uses the Bruhn D1.13 method from the WP4 reader (Appendix A), with **yield** as the failure condition. It checks all 8 launch load cases from section 4.1 and reports a margin of safety (MS) for each failure mode.

## How to run

You need Python 3.9 or newer with `numpy` and `matplotlib` (`pip install -r requirements.txt`). The interface uses `tkinter`, which comes with Python.

```
python lug_gui.py        # graphical interface (recommended)
python design_lug.py     # full run in the terminal: optimum, sensitivity to h, material comparison, LaTeX tables
python design_lug.py --check 10 47.5 6.5          # check one geometry: D1 w t1 in mm
python design_lug.py --check 10 47.5 6.5 --h 40 --material 7075-T6
python loads.py          # print the 8 design load cases (should match the table in section 4.1)
python design_lug.py --loads my_loads.csv         # use your own load cases (see "Changing the loads")
```

### Changing the loads
The loads can be changed in the GUI's **Load cases** tab:
- **Generator:** enter the attached mass, the design factor f_d, the centre of mass (y_G, z_G) and the load factors (comma-separated, e.g. `-2, 2`), then click *Generate load cases*. Every combination of the listed factors becomes one case.
- **Table:** double-click any cell to type a value (press Enter to apply). You can add and delete cases.
  - The values are **design** loads at the pin centre, so they must already include f_d.
  - If Fx or Fz is 0, the code uses 10 % of P instead (reader 4.3, to cover misalignment).
- **Reset to section 4.1** restores the report's 8 launch cases.
- **Import / Export CSV** saves the case list or loads one back.
  - Columns: `name,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm`.
  - The same file works on the command line with `design_lug.py --loads`.

The results tab always shows the worst MS over **all** cases in the table.

### The interface
- **Left:** material, D1, w, t1, h (gap between the two flanges) and L (distance from the flange root to the pin). Use the slider or type a value.
- **Checkboxes:**
  - *Lug carries My, Mz*: switch off to see the design if the hold-down mechanisms (HDRMs) take these moments instead.
  - *One flange takes all of Fx*: the conservative option; switch off to split Fx equally over both flanges.
- **Right:** the MS for each failure mode and the load case that governs it.
  - Green means OK, amber means MS < 0.1 (close to the limit), red means it fails.
  - Below the margins you see the mass, the geometry ratios and the Bruhn factors.
  - The drawing is to scale.
- **Find lightest design:** searches a grid of geometries (D1 and w in 0.5 mm steps, t1 in 0.5 mm steps) and fills in the lightest one where every MS ≥ 0.
- **Export LaTeX tables:** writes `output/tab_lug_design.tex`, `output/tab_lug_loads.tex` and `output/lug_loads.csv` for the current design.

## Back-up plate sizing with Mohr's circle + von Mises: `backplate_sizing.py` (method chosen by the group)

```
python backplate_sizing.py --material Ti-6Al-4V      # material known  -> required radius + coordinates
python backplate_sizing.py --size M5                 # size known      -> required yield strength -> material
python backplate_sizing.py --radius 3                # same, for any radius in mm
python backplate_sizing.py --material "Steel 12.9" --no-my --sf 1.0 --loads my_loads.csv
python backplate_sizing.py --size M5 --spread         # rows spread over the full plate height
python backplate_sizing.py --material Ti-6Al-4V --direct 4          # direct solve: radius + x, z in one step
python backplate_sizing.py --material "Al 7075-T6" --direct 4 --x 40  # same, outer column fixed at x = 40 mm
python backplate_sizing.py --material "Al 7075-T6" --size M6 --plate 4  # material + size + n -> plate size
python backplate_sizing.py --material Ti-6Al-4V --curve 4               # curve of all (D, plate size) combinations
python backplate_sizing.py --material Ti-6Al-4V --map 4                 # required size for a grid of widths x heights
```

**Method**
1. **Forces per fastener**, for every load case and every fastener:
   - Shear V_i (in-plane): Fx/n and Fz/n, plus the torsion My·r_i/Σr² (reader 4.6).
   - Normal force N_i (tension): Fy/n, plus bending Mx·dz_i/Σdz² and Mz·dx_i/Σdx² (reader 4.8).
   - The loads are first moved from the pin to the wall: Mx += L·Fz and Mz −= L·Fx.
2. **Stresses** over the fastener cross-section A = π·r²: τ = V/A and σ = N/A. Only tension counts; compression goes through plate–wall contact.
3. **Mohr's circle** (plane stress):
   - centre C = σ/2, radius R = √((σ/2)² + τ²);
   - σ₁ = C + R, σ₂ = C − R, τ_max = R.
4. **von Mises** (default; the same criterion as reader eq. 4.8): σ_vm = √(σ₁² − σ₁σ₂ + σ₂²) = √(σ² + 3τ²) ≤ σ_y/SF, so **σ_y,req = SF·√(N² + 3V²)/(π·r²)**. The worst fastener and load case governs.
   - **Tresca** is still available for comparison with `--criterion tresca` (or the GUI's *Criterion* box): σ₁ − σ₂ = 2R, i.e. √(N² + 4V²). Tresca is about 5 % more conservative here.
   - In general σ_y,req = SF·√(N² + k·V²)/(π·r²), with k = 3 for von Mises and k = 4 for Tresca.
   - **Size known:** this gives the required σ_y. The program lists every material in the list that is strong enough, lightest first.
   - **Material known:** it solves for **r_req = √(SF·Q/(π·σ_y))**, where Q = max √(N² + k·V²).
5. **Coordinates.** The forces depend on where the fasteners are, and the minimum spacing depends on the radius. So the program:
   - tries each layout: columns on both sides of the lug, 1–2 columns × 1–6 rows per side, pitch 2/2.5/3·D (or 4–5·D with `--composite-spacing`), edge distance 1.5 or 2·D;
   - iterates radius ↔ coordinates until they agree;
   - rounds up to a standard M-size;
   - keeps the layout with the **smallest plate**.

   The first column clears the lug flange by about a washer radius (≈ D) + 1 mm. A single row cannot carry Mx, so it is rejected.

**Output:** a ranking of layouts, the selected fastener size (radius and clearance-hole radius), plate W × H, the full Mohr's circle numbers for the critical fastener, the MS, and the x and z coordinates of every fastener with its V and N. Coordinates are in the plate plane: x across the lug, z along it, origin at the lug centre. The tables are written to `output/tab_backplate_sizing.tex`, `tab_backplate_coordinates.tex` and `backplate_coordinates.csv`.

**Current result (Ti-6Al-4V, all 8 load cases, My and Mx on, von Mises):**
- 6 × M5, 3 on each side;
- coordinates x = ±29 mm, z = −15 / 0 / +15 mm;
- plate 73 × 47.5 mm, MS = 0.101 (Tresca would give 0.068);
- the critical point is fastener 6 in LC1: σ = 678 MPa, τ = 187 MPa, so von Mises = √(678² + 3·187²) = 751 MPa.

**Notes**
- **SF defaults to 1.0** because the design loads already contain f_d = 1.8975 (which includes FOS_Y).
- **The stresses are in the fastener cross-section**, so the "material" here is the **fastener** material. Reader 4.10 says the fastener material must differ from the back-up plate material. If the plate is Ti-6Al-4V, choose a steel/A286/Inconel fastener, or change the plate material.
- **The material list values are typical yield strengths;** replace them with sourced values. Edit `MATERIALS` at the top of the file to add your own.
- **Why the required strength varies so much between layouts (e.g. 123 – 2103 MPa for M5):** most of N comes from Mx (787 Nm at the wall), shared as N = Mx·z/Σz². Rows close together give a short lever arm and a large N.
  - Example: 4 × M5 at the minimum pitch of 2·D sit at z = ±5 mm, so N = 787 000 × 5 / 100 = 39 kN and 2103 MPa is needed.
- **`--spread` / GUI checkbox "Spread rows":**
  - The 2–3·D pitch becomes a **minimum only**, and the rows are spread evenly over the full plate height while keeping the 1.5·D edge distance.
  - The plate is already as tall as the lug (47.5 mm), so this gives Mx a longer lever arm **without a larger plate**.
  - Example: 4 × M5 then sit at z = ±16.25 mm, N ≈ 12.4 kN, and only 773 MPa is needed (von Mises).
  - The catch: the row pitch can exceed the reader's "2–3 D" guideline. The program prints a NOTE when it does, and the group has to justify it in the report.
- **Direct solve (`--direct N`, GUI option "Direct: material + n at corners"):** no layout search and no iteration. You fix the **material** and the **number of fasteners** (4, 8, 12, …), and the program solves for the radius and the positions.
  - **Why the corners:** the forces from a moment are M·d/Σd², which is smallest when every fastener is as far from the centre as possible.
  - **Unknowns and conditions:** r, x and z, with the strength (von Mises) equation as the only equation. Two geometric conditions close the system:
    - **z** at the plate edge, z = w/2 − 1.5·D. This is free, because the plate is as tall as the lug anyway.
    - **x** as close to the lug as the clearance allows, x = (h + 2·t1)/2 + 1.5·D, which gives the smallest plate. Use `--x` (or the GUI field) to fix a wider position instead.
  - **What is solved:** one equation, π·D²/4 · σ_y/SF = max √(N² + 3V²), for D. The result is rounded up to a standard size and checked again at that size.
  - **Hand check for 4 fasteners** (conservative, all terms added as absolute values), shown next to the result:
    - N = (|Fy| + |Mx|/z + |Mz|/x)/4
    - V = (√(Fx² + Fz²) + |My|/√(x² + z²))/4
    - r_req = √(SF·√(N² + 3V²)/(π·σ_y))  (use 4 instead of 3 for Tresca)
  - **Result, Ti-6Al-4V with 4 fasteners (von Mises):** D = 4.81 mm → **M5 at (±29.0, ±16.25) mm**, plate 73 × 47.5 mm, MS = 0.070. The hand check gives r_req = 2.46 mm against 2.40 mm exact. With Tresca: D = 4.96 mm, MS = 0.015.
- **Plate solve (`--plate N` with `--material` and `--size`, GUI option "Plate: material + size + n"):** the inverse of the direct solve. You fix the **material**, the **fastener size** and **n** (fasteners at the corners), and the program finds the plate size.
  - **Capacity:** one fastener can carry √(N² + 3V²) ≤ C = σ_y·π·D²/4 / SF.
  - **Required distance:** the moment forces drop with the distance from the neutral axis (the fastener c.g.). So for a column position x, the program solves the distance z_req of the rows from the neutral axis at which the worst fastener just reaches C.
  - **Plate size:**
    - W = 2·(x_outer + 1.5·D)
    - H = max(lug width, 2·(z_req + 1.5·D))
    - x starts as close to the lug as possible and is moved outwards; the smallest plate area is kept.
  - **If the lug width already gives a tall enough plate,** the rows go to its edge for extra margin at no cost, and the output says the height is set by the lug.
  - **Hand check for 4 fasteners:** N_allow = √(C² − 3V²) and z_req = |Mx| / (4·N_allow − |Fy| − |Mz|/x).
  - **Results:**
    - **Ti-6Al-4V, 4 × M5:** z_req = 14.8 mm (hand check 15.5 mm), so 2·(14.8 + 7.5) = 44.7 mm < 47.5 mm and the lug sets the plate at **73 × 47.5 mm**, MS = 0.070.
    - **Al 7075-T6, 4 × M6:** z_req = 19.2 mm (hand check 20.8 mm), so the plate becomes **79 × 56.5 mm**, MS = 0.000. Use the extra SF if you want margin on top of f_d.
- **The D – plate size curve (`--curve N`):** one strength condition with two unknowns (D and the plate) gives a curve of valid combinations, not a single point.
  - **Setup:** n fasteners at the corners, two rows at ±z from the neutral axis, c = n/4 columns per side at x_j = x₁ + (j−1)·2D, with x₁ = (h + 2t1)/2 + 1.5D and x_o the outer column.
  - **Forces on the corner fastener** (envelope loads, i.e. the worst of each term over all load cases):
    - N = |Fy|/n + |Mx|/(n·z) + |Mz|·x_o/(4Σx_j²)
    - V = √(Fx² + Fz²)/n + |My|·√(x_o² + z²)/(4Σx_j² + n·z²)
  - **Curve:** N(D, z)² + 3·V(D, z)² = (σ_y·π·D²/(4·SF))² (use 4 instead of 3 for Tresca).
  - **Plate:** W = 2·(x_o + 1.5D) and H = max(w, 2·(z + 1.5D)).
  - **Envelope loads for our case:** |Fy| = 898 N, √(Fx² + Fz²) = 2841 N, |Mx| = 787 Nm, |My| = 604 Nm, |Mz| = 61 Nm.
  - **Output:** the program solves z for D = 3 … 12 mm, prints D, z, W, H and area, marks the smallest plate, and compares the standard sizes with the exact per-load-case solve. The curve is slightly conservative because of the envelope (M5: z = 15.6 mm vs 14.8 mm exact). It is saved as `output/curve_D_plate_<n>fasteners.csv`.
  - **Figure:** the same run also saves `output/curve_D_plate_<n>fasteners.png` and `.pdf` (the PDF is vector, so use it in LaTeX with `\includegraphics`).
    - Panel (a): plate width W and height H against D, with the lug width as the minimum height.
    - Panel (b): plate area against D, with the smallest plate marked.
    - Lines are the closed-form curve; dots are the standard sizes from the exact per-load-case solve. At small D the dots lie below the line because the curve uses the load envelope.
  - **Shape of the curve:**
    - Small D needs a large z, so a tall plate.
    - Large D makes the plate wider (edge distance and clearance grow with D).
    - The smallest plate is where H just equals the lug width: z = w/2 − 1.5D. For Ti-6Al-4V with 4 fasteners that is **D ≈ 5 mm → 73 × 47.5 mm**, the same as the direct solve.
    - Above D ≈ 7 mm the strength no longer limits z. The rows are then only held apart by the minimum pitch (z = D).
- **Plate map (`--map N`):** the curve keeps the width at its minimum. The map tries every plate from W = 50 – 160 mm and H = lug width – 160 mm, in 1 mm steps (about 12 500 plates).
  - **For every plate:**
    - the fasteners go to its corners, x = ±(W/2 − 1.5D) and z = ±(H/2 − 1.5D);
    - the program solves the smallest D with max √(N² + 3V²) ≤ σ_y·π·D²/(4·SF), using all load cases (the same formulas as the per-fastener code, computed for the whole grid at once);
    - it checks which standard sizes are strong enough **and** still clear the lug flanges.
  - **Table:** for every size, the smallest-area plate, the narrowest plate and the lowest plate on which it works.
  - **Figure** (`output/plate_map_<n>fasteners.png/.pdf`): a map coloured by the smallest standard size that works on each plate, with the smallest plate per size marked. The full grid is in `plate_map_<n>fasteners.csv`.
  - **Result, Ti-6Al-4V with 4 fasteners:**

    | Size | Smallest plate (W × H, mm) |
    |---|---|
    | M3 | 61 × 124.5 |
    | M4 | 67 × 68.5 |
    | **M5** | **73 × 47.5 (smallest overall)** |
    | M6 | 79 × 47.5 |
    | M8 | 91 × 47.5 |

    Wherever an M6 or larger fits, an M5 is already strong enough, so the map only shows M3 – M5.
  - **Cross-check with the per-fastener code:** M5 on 73 × 47.5 mm gives MS = 0.070, and M4 on 67 × 68.5 mm gives MS = 0.010.
  - **In the GUI:** choose the fifth option, *Map: material + n → size for every plate W × H*, and click *Size back-up plate*. It takes about 2 seconds.
    - The list shows one row per fastener size: its smallest plate, the area, the MS, and the narrowest and lowest plates on which it works.
    - Clicking a row shows that plate in detail (Mohr's circle, fastener forces, drawing).
    - The map figure opens in a separate window. The PNG, PDF and CSV are saved in `output/`.
- **Report figures:** every result that is written out also gets two figures in `output/`, as a vector PDF for LaTeX and a PNG. That covers *Export tables* in the GUI and the `--material`, `--size`, `--direct` and `--plate` runs.
  - **`fig_backplate_<n>x<size>`:** the back-up plate to scale, showing:
    - the lug flanges (hatched) and the fasteners, red = tension (T), blue = compression (C);
    - the in-plane force V on each fastener as a scaled arrow;
    - labels with N and V per fastener, the critical fastener outlined;
    - dimensions W, H, 2x, 2z, e and h + 2t1, the c.g., and the axes.
  - **`fig_mohr_<n>x<size>`:** the Mohr's circle of the critical fastener, with A(σ, τ), B(0, −τ), the centre, σ₁, σ₂ and τ_max, and below it N, V, σ, τ, the von Mises stress and the MS.
  - **`fig_vonmises_<n>x<size>`:** the von Mises yield surface for the critical fastener, with Tresca dashed for comparison.
    - (a) The principal-stress plane: the ellipse σ₁² − σ₁σ₂ + σ₂² = (σ_y/SF)², with the stress point (σ₁, σ₂) from the Mohr's circle.
    - (b) The normal–shear stress plane: σ² + 3τ² = (σ_y/SF)², with the bolt's (σ, τ) point. The dashed line from the origin through the point meets the ellipse at k × the load (k = 1.070 here), so MS = k − 1. The margin can be read straight off the figure.
  - All three use the governing load case. Insert them with `\includegraphics[width=\linewidth]{fig_backplate_4xM5.pdf}`.
- **Not included in this method:** bearing and pull-through of the plate and wall (4.7, 4.9). `fastener_pattern.py` below still does those checks if you need them.

**In the GUI:** the **Back-up plate sizing** tab runs this method.
- **Settings:** choose *Material known → required radius* (pick the material) or *Size known → required strength / material* (pick the size). The third option is the direct solve (material + n at the corners). You can also set the *Criterion* (von Mises or Tresca), an extra SF, whether the plate carries Mx, the composite pitch rule and spread rows.
- **Layouts:** click *Size back-up plate* to list the layouts with the smallest plate first. Click a row to see:
  - the Mohr's circle numbers for the critical fastener (σ, τ, centre, radius, σ₁, σ₂, the von Mises (or Tresca) stress, MS or required σ_y);
  - every fastener's x, z, V, N and equivalent stress σ_eq;
  - a to-scale plate drawing (arrows = shear, red/blue = tension/compression, thick outline = critical fastener);
  - a drawing of the Mohr's circle, with the Tresca limit as a dashed circle when Tresca is selected and the material is known.
- **Load case:** you can view any load case.
- **Export tables:** writes the LaTeX tables for the selected layout.
- **Stress panel (right):** the buttons above it switch between three views.
  - **Mohr's circle.**
  - **von Mises (σ–τ):** the yield ellipse σ² + 3τ² = (σ_y/SF)² with the fastener's (σ, τ). The dashed line from the origin through the point meets the ellipse at k × the load, so MS = k − 1 can be read off.
  - **von Mises (σ1–σ2):** the yield ellipse in the principal-stress plane, with the Tresca hexagon.
  - Tresca is drawn dashed for comparison in both von Mises views. In *Size known* mode the point lies exactly on the surface, because that's how the required σ_y is defined.

## Fastener pattern and back-up plate (4.4 – 4.9), earlier method: `fastener_pattern.py`

The fastener positions and the plate size (width, height) are not fixed in advance, so this script tries every pattern in a family and keeps the lightest one that passes all checks.

```
python fastener_pattern.py                          # default: all 8 load cases, My and Mx on, metal pitch rule
python fastener_pattern.py --min-size M5 --max-fasteners 8   # practical limits
python fastener_pattern.py --composite-spacing      # 4-5 D2 pitch (CFRP rule) instead of 2-3 D2
python fastener_pattern.py --no-my --no-mx          # if My / Mx are not carried through the lug
python fastener_pattern.py --w 47.5 --t1 6.5 --h 30 --L 82 --loads my_loads.csv
```

**In the GUI:** the **Fasteners (4.4-4.9)** tab runs the same search. It uses the lug geometry from the left panel and the cases in the Load cases tab.
- **Settings:** smallest size, maximum number of fasteners, the composite pitch rule, and whether the plate carries Mx. My follows the "Lug carries My, Mz" checkbox.
- **Results list:** click *Search patterns* (under a second) to list the 30 lightest patterns. Click a row to see its margins, thicknesses, the force on every fastener and a to-scale drawing of the plate. In the drawing, arrows show the in-plane forces and the colour shows tension (red) or compression (blue).
- **Load case:** pick any load case to view; the default is the one that governs bearing.
- **Export tables:** writes the LaTeX tables for the selected pattern.
- **Stale results:** if you change the inputs, the tab tells you to search again.

**Patterns searched.** Fasteners sit in columns on both sides of the lug flanges, symmetric about the lug (as in reader Fig. 4.4). The options tried are:
- fastener size: M3 to M12;
- 1 or 2 columns per side;
- 1 to 6 fasteners per column;
- pitch: 2, 2.5 or 3·D2 (or 4 to 5·D2 with `--composite-spacing`);
- edge distance: 1.5 or 2·D2;
- extra distance of the columns from the lug: 0 to 40 mm.

The plate size follows from these. The first column clears the flange by the washer radius plus 1 mm.

**Per pattern and per load case:**
1. **Move the loads from the pin to the plate/wall interface** (L lower): Mx += L·Fz and Mz −= L·Fx; My does not change.
2. **4.5 Fastener c.g.:** x_cg = ΣA·x/ΣA and z_cg = ΣA·z/ΣA.
3. **4.6 In-plane forces:** each fastener takes Fx/n and Fz/n, plus M_cgy·A·r_i/ΣA·r² perpendicular to r_i. Here M_cgy = My + the moment from any offset between the loads and the c.g.
   - **Our My of 604 Nm is the dominant term here.** The spreadsheet had M_cg_y = 0; that is only correct if My is not carried by the lug.
4. **4.7 Bearing:** σ_br = P_i/(D2·t), checked for the back-up plate (t2, Ti-6Al-4V) and the wall (t3, CFRP).
5. **4.8 Out-of-plane force:** T_i = Fy/n − Mx·dz_i/Σdz² + Mz·dx_i/Σdx². Positive means tension, pulling away from the wall.
   - We use the distance perpendicular to the bending axis (dz for Mx, dx for Mz), as in beam theory.
   - A pattern with only one row cannot carry Mx, so it is rejected.
6. **4.9 Pull-through:** τ = T_i/(π·D_fo·t), where D_fo is the bolt head diameter on the back-up plate and the nut width across flats on the wall.
7. **Fastener shank shear** (our own addition): τ = P_i/(π·D2²/4).

**Choosing the thicknesses.** For every pattern, t2 and t3 are set to the thinnest value that passes bearing and pull-through:
- t2: rounded up to 0.1 mm, minimum 1 mm;
- t3: rounded up to whole 0.125 mm plies, minimum 2.5 mm (the WP2 shell).

**Mass** = back-up plate + fasteners + local wall pad-up above 2.5 mm. The script prints:
- the 10 lightest patterns;
- the lightest pattern for each fastener size;
- a table of every fastener for the selected pattern (like the spreadsheet).

It also writes `output/tab_fastener_configs.tex`, `tab_fastener_forces.tex`, `tab_fastener_ms.tex` and `fastener_forces.csv`.

**Current result (defaults):**
- The lightest overall is 24 × M3 (27 g), which is impractical.
- With `--min-size M5 --max-fasteners 8` it is **8 × M5**: one column of 4 on each side, plate 73 × 60 mm, t2 = 1.0 mm, t3 = 3.6 mm, 43 g.
- In both cases **wall pull-through governs** (MS ≈ 0.02), driven by Mx = 787 Nm at the wall.

**Placeholders to replace before using the numbers:**
- **CFRP wall allowables:** 600 MPa bearing and 90 MPa pull-through shear. These are typical values, not from a source; a composite has no yield, and von Mises does not apply.
- **Ti-6Al-4V bearing allowable:** 1234 MPa, taken at e/D = 1.5. Verify it in MMPDS.
- **Fastener material:** A286 steel, shear yield 477 MPa, density 7900. This must be updated in 4.10.
- **Spacing rule:** the fasteners also pass through the CFRP wall, so the group must decide whether the composite rule (`--composite-spacing`) should apply.
- **t2 = 1 mm** is set by the minimum thickness only. The rigid-plate assumption (A-10) and the bending of the lug base under the flange root moments are not checked. A practical lug base will be thicker.

## Files

| File | What it does |
|---|---|
| `loads.py` | Builds the 8 launch load cases: mass 24.14 kg, Ariane 6 load factors, stowed centre of mass, f_d = 1.8975. Also reads and writes load-case CSV files. Change the defaults here if section 4.1 changes. |
| `materials.py` | Material data (Ti-6Al-4V, Al 7075-T6). Add a new material here for 4.13. |
| `bruhn_curves.py` | Bruhn figures D1.12 (K_t), D1.14 (K_bry) and D1.15 (K_ty), read by hand from the reader. |
| `lug.py` | The analysis itself: loads per flange, the Bruhn equations, root bending, pin shear and mass. |
| `design_lug.py` | Grid search, sensitivity study, material comparison and LaTeX export. Design inputs (h, L, grid) are at the top. |
| `lug_gui.py` | The graphical interface. |
| `fasteners.py` | Fastener analysis for 4.5 – 4.9: standard M3 – M12 sizes, plate and wall allowables, c.g., in-plane and out-of-plane fastener forces, bearing, pull-through. |
| `backplate_sizing.py` | **Back-up plate sizing used by the group:** Mohr's circle + von Mises (Tresca optional) at the worst fastener; finds the material (size known) or the radius (material known) and the fastener coordinates. |
| `fastener_pattern.py` | Searches the fastener patterns and back-up plate sizes and picks the lightest one that passes. |

## Method, step by step

1. **Loads.** Section 4.1 gives F = f_d·m·g0·n and M = r_G × F about the pin centre. The code computes all 8 combinations of n_x = ±2, n_y = ±2 and n_z = −6 or +2.5.
2. **Net load P** in the y–z plane: P = √(Fy² + Fz²), with its angle to the y axis. The worst case is P = 2841 N at 71.6° (LC1–LC4).
3. **Loads per flange.** The lug is a clevis: two flanges with the system tang between them, and the flange mid-planes are d = h + t1 apart.
   - Fy and Fz are split equally over the two flanges.
   - My (about y) is carried as opposite z-forces on the two flanges, **F1 = My / d**.
   - Mz (about z) is carried the same way as opposite y-forces.
   - Mx is assumed to be carried, as the reader instructs.
4. **Bruhn lug check for oblique loads** (the reader's 4.3), per flange:
   - Axial allowable (along y) = min(K_t·F_ty·(w−D1)·t1, K_bry·F_ty·D1·t1), with e = w/2.
   - Transverse allowable (along z) = K_ty·F_ty·D1·t1, where K_ty depends on A_av/A_br.
   - Interaction: MS = 1/(R_a^1.6 + R_tr^1.6)^0.625 − 1.
5. **Bending from Fx** (asked for in the reader): each flange is a cantilever of length L, so σ = 6·Fx·L/(w·t1²).
6. **Combined root stress** (our own addition): bending from Fx + in-plane bending from the flange's z-load + axial stress from its y-load, added at the worst corner of the root section. **This check sizes the lug** (see below).
7. **Pin shear** (our own addition): double shear, τ = P_flange/(π·D1²/4), compared with the shear yield stress F_ty/√3.
8. **Mass** = two flanges (rectangle L×w + semicircular end − hole) + pin. The base plate is not included; that is part of 4.4.

## Current result (Ti-6Al-4V, h = 30 mm, L = 82 mm)

D1 = 10 mm, w = 47.5 mm, t1 = 6.5 mm, mass ≈ 286 g.

| Failure mode | MS |
|---|---|
| Lug, oblique load (Bruhn) | 2.93 |
| Root bending from Fx | 2.76 |
| **Root combined stress** | **0.005** (governs) |
| Pin shear | 1.09 |

**Important for the report:** the Bruhn lug check is not what sizes the lug. Carrying My as a force couple between the flanges puts about 17.7 kN on one flange, and because the flange is 82 mm long, the stress at its root decides the size.
- If the lug did **not** have to carry My (for example, the HDRMs take it, which would mean changing assumption A-03), the lug drops to about 95 g.
- With My on the lug, the mass depends strongly on h: about 413 g at h = 10 mm and about 206 g at h = 80 mm.

## Assumptions to add to the assumption table

- The lug is a clevis with two flanges; Fy and Fz are split equally over the flanges.
- My and Mz are carried as a force couple between the flanges (F1 = M/d); Mx is assumed carried (reader).
- Bruhn's ultimate equations are used with F_ty instead of F_tu (design against yield).
- Axial loads towards the wall are treated like pull-out loads (conservative).
- The flange has a round end, so e = w/2.
- One flange carries all of Fx (conservative). The cantilever length is L = p = 82 mm (conservative: it ignores the base plate thickness).
- No extra factor is applied, because f_d = 1.8975 already contains the 1.15 fitting factor.
- Ti-6Al-4V is not in Bruhn's charts, so the curves for high-strength steel are used (K_t curve 1, K_ty curve 3).
- The Bruhn curves were read by hand from the scan, with an uncertainty of about ±0.02–0.03.
- Outside the plotted range of a curve, the end value is used. For K_ty (A_av/A_br > 1.4) this is conservative, because the curve is still rising.

## Still to decide or fix

1. **h (gap between the flanges):** 30 mm is a placeholder. It depends on how thick the system tang is.
2. **Ti-6Al-4V yield strength:** the report gives both 828 and 880 MPa; the code uses 827 MPa (MMPDS, annealed). Pick one source and update `materials.py`.
3. **Who carries My:** keep it on the lug, or let the HDRMs take launch loads (assumption A-03)?
4. The **lug design section in Overleaf** still uses 448 N per axis and mixes two lug methods. It should use the loads from the table (P = 2841 N) and the Bruhn method only.
5. Not modelled yet: pin bending, and bearing between the pin and the tang.
6. The reader requires the source code to be included in the report **as text**, in an appendix.
