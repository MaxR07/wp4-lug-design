"""Small GUI for the WP4 4.3 lug sizing.  Run:  python lug_gui.py

Change D1, w, t1, h, L or the material and the margins update immediately.
"Find lightest design" runs the same grid search as design_lug.py with the current settings.
"""
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

import design_lug as dl
import backplate_sizing as bt
import fasteners as fs
import lug
from bruhn_curves import kbry, kt, kty
from loads import (CSV_HEADER, F_D, M_ATTACHED, R_G_STOWED, LoadCase, launch_load_cases,
                   load_cases_from_csv, load_cases_to_csv)
from materials import MATERIALS

MODES = [("lug_oblique", "Lug, oblique load (Bruhn D1.13)"),
         ("root_bending_Fx", "Flange root, bending from Fx"),
         ("root_combined", "Flange root, combined stress"),
         ("pin_shear", "Pin, double shear")]
GREEN, AMBER, RED = "#2e7d32", "#b26a00", "#c62828"


def ms_colour(ms):
    return RED if ms < 0 else AMBER if ms < 0.1 else GREEN


class LugGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("WP4 lug sizing (4.3)")
        self.minsize(980, 600)
        self.base_cases = launch_load_cases()

        self.vars = {k: tk.DoubleVar(value=v) for k, v in
                     (("D1", 10.0), ("w", 47.5), ("t1", 6.5), ("h", dl.H_GAP * 1e3), ("L", dl.L_ARM * 1e3))}
        self.material = tk.StringVar(value="Ti-6Al-4V")
        self.moments_on_lug = tk.BooleanVar(value=True)
        self.fx_one_flange = tk.BooleanVar(value=True)

        self._build_inputs()
        self._build_outputs()
        for v in (*self.vars.values(), self.material, self.moments_on_lug, self.fx_one_flange):
            v.trace_add("write", lambda *_: self.update_results())
        self.update_results()

    # ------------------------------------------------------------------ layout
    def _build_inputs(self):
        frm = ttk.LabelFrame(self, text="Inputs", padding=10)
        frm.pack(side="left", fill="y", padx=10, pady=10)

        ttk.Label(frm, text="Material").grid(row=0, column=0, sticky="w")
        ttk.Combobox(frm, textvariable=self.material, values=list(MATERIALS), state="readonly",
                     width=14).grid(row=0, column=1, columnspan=2, sticky="we", pady=2)

        specs = [("D1", "Pin hole D1 [mm]", 3, 30, 0.5), ("w", "Flange width w [mm]", 5, 150, 0.5),
                 ("t1", "Flange thickness t1 [mm]", 1, 40, 0.5), ("h", "Flange gap h [mm]", 5, 120, 1),
                 ("L", "Root to pin L [mm]", 20, 200, 1)]
        for r, (key, label, lo, hi, step) in enumerate(specs, start=1):
            ttk.Label(frm, text=label).grid(row=2 * r - 1, column=0, columnspan=3, sticky="w", pady=(8, 0))
            ttk.Scale(frm, from_=lo, to=hi, variable=self.vars[key], length=170,
                      command=lambda val, k=key, s=step: self._snap(k, s)).grid(row=2 * r, column=0, columnspan=2)
            ttk.Spinbox(frm, from_=lo, to=hi, increment=step, textvariable=self.vars[key],
                        width=7).grid(row=2 * r, column=2, padx=(6, 0))

        ttk.Separator(frm).grid(row=12, column=0, columnspan=3, sticky="we", pady=10)
        ttk.Checkbutton(frm, text="Lug carries My, Mz (flange couple)",
                        variable=self.moments_on_lug).grid(row=13, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(frm, text="One flange takes all of Fx",
                        variable=self.fx_one_flange).grid(row=14, column=0, columnspan=3, sticky="w")

        ttk.Separator(frm).grid(row=15, column=0, columnspan=3, sticky="we", pady=10)
        ttk.Button(frm, text="Find lightest design", command=self.optimise).grid(
            row=16, column=0, columnspan=3, sticky="we", pady=2)
        ttk.Button(frm, text="Export LaTeX tables", command=self.export).grid(
            row=17, column=0, columnspan=3, sticky="we", pady=2)
        self.status = ttk.Label(frm, text="", foreground="#555", wraplength=220)
        self.status.grid(row=18, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _build_outputs(self):
        nb = ttk.Notebook(self)
        nb.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)
        right = ttk.Frame(nb, padding=8)
        nb.add(right, text="Results")
        loads_tab = ttk.Frame(nb, padding=8)
        nb.add(loads_tab, text="Load cases")
        self._build_loads_tab(loads_tab)
        fast_tab = ttk.Frame(nb, padding=8)
        nb.add(fast_tab, text="Back-up plate sizing")
        self._build_fastener_tab(fast_tab)

        box = ttk.LabelFrame(right, text="Margins of safety", padding=8)
        box.pack(fill="x")
        self.ms_box = box
        self.ms_labels = {}
        for r, (key, name) in enumerate(MODES):
            ttk.Label(box, text=name, width=34).grid(row=r, column=0, sticky="w")
            val = tk.Label(box, text="", font=("Segoe UI", 11, "bold"), width=8, anchor="e")
            val.grid(row=r, column=1)
            lc = ttk.Label(box, text="", width=10)
            lc.grid(row=r, column=2, padx=(10, 0))
            self.ms_labels[key] = (val, lc)

        self.info = ttk.Label(right, text="", font=("Consolas", 10), justify="left")
        self.info.pack(fill="x", pady=8)

        self.canvas = tk.Canvas(right, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw())

    # ------------------------------------------------------------------ fasteners tab (Mohr's circle + von Mises / Tresca)
    CRIT_KEYS = {"von Mises": "von_mises", "Tresca": "tresca"}

    def _build_fastener_tab(self, tab):
        ctl = ttk.Frame(tab)
        ctl.pack(fill="x")
        self.fs_mode = tk.StringVar(value="material")
        self.fs_material = tk.StringVar(value="Ti-6Al-4V")
        self.fs_size = tk.StringVar(value="M5")
        self.fs_sf = tk.DoubleVar(value=1.0)
        self.fs_composite = tk.BooleanVar(value=False)
        self.fs_mx = tk.BooleanVar(value=True)
        self.fs_spread = tk.BooleanVar(value=False)
        ttk.Radiobutton(ctl, text="Material known  ->  required radius", variable=self.fs_mode,
                        value="material").grid(row=0, column=0, sticky="w")
        ttk.Combobox(ctl, textvariable=self.fs_material, values=list(bt.MATERIALS), state="readonly",
                     width=16).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Radiobutton(ctl, text="Size known  ->  required strength / material", variable=self.fs_mode,
                        value="size").grid(row=1, column=0, sticky="w")
        ttk.Combobox(ctl, textvariable=self.fs_size, values=bt.SIZES, state="readonly",
                     width=6).grid(row=1, column=1, sticky="w", padx=4)
        self.fs_n = tk.StringVar(value="4")
        self.fs_x = tk.StringVar(value="")
        ttk.Radiobutton(ctl, text="Direct: material + n at corners  ->  radius, x, z", variable=self.fs_mode,
                        value="direct").grid(row=2, column=0, sticky="w")
        ttk.Radiobutton(ctl, text="Plate: material + size + n at corners  ->  plate size", variable=self.fs_mode,
                        value="plate").grid(row=3, column=0, sticky="w")
        ttk.Label(ctl, text="uses the material, the size and n chosen above", foreground="#555").grid(
            row=3, column=1, columnspan=4, sticky="w", padx=4)
        ttk.Radiobutton(ctl, text="Map: material + n  ->  size for every plate W x H", variable=self.fs_mode,
                        value="map").grid(row=4, column=0, sticky="w")
        ttk.Label(ctl, text="grid W = 50-160 mm, H = lug width-160 mm, 1 mm steps; opens the map figure",
                  foreground="#555").grid(row=4, column=1, columnspan=4, sticky="w", padx=4)
        nrow = ttk.Frame(ctl)
        nrow.grid(row=2, column=1, columnspan=4, sticky="w", padx=4)
        ttk.Label(nrow, text="n").pack(side="left")
        ttk.Combobox(nrow, textvariable=self.fs_n, values=["4", "8", "12", "16"], state="readonly",
                     width=4).pack(side="left", padx=(4, 12))
        ttk.Label(nrow, text="outer x [mm] (empty = closest to lug)").pack(side="left")
        ttk.Entry(nrow, textvariable=self.fs_x, width=7).pack(side="left", padx=4)
        self.fs_crit = tk.StringVar(value="von Mises")
        self.fs_crit_used = "von_mises"
        ttk.Label(nrow, text="Criterion").pack(side="left", padx=(24, 4))
        ttk.Combobox(nrow, textvariable=self.fs_crit, values=list(self.CRIT_KEYS), state="readonly",
                     width=10).pack(side="left")
        ttk.Label(ctl, text="Extra SF").grid(row=0, column=2, sticky="e", padx=(24, 4))
        ttk.Spinbox(ctl, from_=1.0, to=3.0, increment=0.05, textvariable=self.fs_sf, width=6).grid(row=0, column=3)
        ttk.Checkbutton(ctl, text="Plate carries Mx", variable=self.fs_mx).grid(row=0, column=4, sticky="w", padx=12)
        ttk.Checkbutton(ctl, text="Composite (4-5 D)", variable=self.fs_composite).grid(
            row=1, column=2, columnspan=2, sticky="w", padx=(24, 0))
        ttk.Checkbutton(ctl, text="Spread rows (pitch = min.)",
                        variable=self.fs_spread).grid(row=1, column=4, sticky="w", padx=12)
        ttk.Button(ctl, text="Size back-up plate", command=self.search_fasteners).grid(row=0, column=5, padx=(12, 4))
        ttk.Button(ctl, text="Export tables", command=self.export_fasteners).grid(row=1, column=5, padx=(12, 4))
        self.fs_status = ttk.Label(tab, foreground="#555", text=(
            "Mohr's circle at the worst fastener: sigma_y,req = SF * sqrt(N^2 + k V^2) / (pi r^2), k = 3 von Mises, 4 Tresca. "
            "Uses the lug geometry on the left and the load cases tab; My follows 'Lug carries My, Mz'."))
        self.fs_status.pack(anchor="w", pady=(4, 4))

        cols = ("rank", "layout", "size", "plate", "res", "ms")
        self.fs_tree = ttk.Treeview(tab, columns=cols, show="headings", height=6, selectmode="browse")
        for c, wd in zip(cols, (30, 430, 50, 100, 90, 260)):
            self.fs_tree.column(c, width=wd, anchor="w" if c in ("layout", "ms") else "e", stretch=c in ("layout", "ms"))
        self.fs_tree.pack(fill="x")
        self.fs_tree.bind("<<TreeviewSelect>>", lambda e: self._show_pattern())
        self._set_fs_headings()

        bottom = ttk.Frame(tab)
        bottom.pack(fill="both", expand=True, pady=(8, 0))
        left = ttk.Frame(bottom)
        left.pack(side="left", fill="y")
        box = ttk.LabelFrame(left, text="Mohr's circle and equivalent stress, critical fastener", padding=6)
        box.pack(fill="x")
        self.fs_ms_label = tk.Label(box, text="", font=("Segoe UI", 11, "bold"), anchor="w")
        self.fs_ms_label.pack(fill="x")
        self.fs_info = ttk.Label(box, text="", justify="left", font=("Consolas", 9))
        self.fs_info.pack(fill="x")
        lcrow = ttk.Frame(left)
        lcrow.pack(fill="x", pady=(6, 2))
        ttk.Label(lcrow, text="Show load case").pack(side="left")
        self.fs_lc = tk.StringVar()
        self.fs_lc_box = ttk.Combobox(lcrow, textvariable=self.fs_lc, state="readonly", width=8)
        self.fs_lc_box.pack(side="left", padx=4)
        self.fs_lc_box.bind("<<ComboboxSelected>>", lambda e: self._show_pattern(keep_lc=True))
        fcols = ("i", "x", "z", "V", "N", "sT")
        self.fs_ftree = ttk.Treeview(left, columns=fcols, show="headings", height=8)
        for c, hd, wd in zip(fcols, ("#", "x [mm]", "z [mm]", "V [N]", "N [N]", "σ_eq [MPa]"),
                             (30, 62, 62, 66, 70, 86)):
            self.fs_ftree.heading(c, text=hd)
            self.fs_ftree.column(c, width=wd, anchor="e")
        self.fs_ftree.pack(fill="both", expand=True)

        stress_box = ttk.Frame(bottom)
        stress_box.pack(side="right", fill="y", padx=(8, 0))
        self.fs_stress_view = tk.StringVar(value="mohr")
        sel = ttk.Frame(stress_box)
        sel.pack(fill="x", pady=(0, 4))
        for text, val in (("Mohr's circle", "mohr"), ("von Mises (σ–τ)", "vm_st"), ("von Mises (σ1–σ2)", "vm_12")):
            ttk.Radiobutton(sel, text=text, variable=self.fs_stress_view, value=val,
                            command=self._draw_mohr).pack(side="left", padx=(0, 8))
        self.fs_mohr = tk.Canvas(stress_box, bg="white", width=380, highlightthickness=1, highlightbackground="#ccc")
        self.fs_mohr.pack(fill="both", expand=True)
        self.fs_mohr.bind("<Configure>", lambda e: self._draw_mohr())
        self.fs_canvas = tk.Canvas(bottom, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.fs_canvas.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.fs_canvas.bind("<Configure>", lambda e: self._draw_plate())
        self.fs_results, self.fs_cfg, self.fs_view = [], None, None

    def _set_fs_headings(self, mode="material"):
        heads = (("#", "Option", "Size", "Smallest plate [mm]", "Area [cm2]", "MS  |  narrowest  |  lowest plate [mm]")
                 if mode == "map" else
                 ("#", "Layout", "Size", "W x H [mm]", "z_req [mm]", "MS") if mode == "plate" else
                 ("#", "Layout", "Size", "W x H [mm]", "r_req [mm]", "MS") if mode != "size" else
                 ("#", "Layout", "Size", "W x H [mm]", "sigma_y,req", "Materials strong enough (lightest first)"))
        for c, hd in zip(("rank", "layout", "size", "plate", "res", "ms"), heads):
            self.fs_tree.heading(c, text=hd)

    def _fs_kwargs(self):
        return dict(include_My=True, include_Mx=self.fs_mx.get())

    def _fs_sf(self):
        try:
            return max(1.0, float(self.fs_sf.get()))
        except (tk.TclError, ValueError):
            return 1.0

    @staticmethod
    def _materials_for(sigma_req):
        return sorted((m for m, (sy, _) in bt.MATERIALS.items() if sy >= sigma_req), key=lambda m: bt.MATERIALS[m][1])

    def search_fasteners(self):
        g = self._get()
        if g is None:
            return
        cases, L, geo, kw, sf = self._cases(), g["L"], (g["w"], g["t1"], g["h"]), self._fs_kwargs(), self._fs_sf()
        mode = self.fs_mode.get()
        bt.CRITERION = self.fs_crit_used = self.CRIT_KEYS[self.fs_crit.get()]
        self.config(cursor="watch")
        self.update_idletasks()
        designs = []
        try:
            if mode == "map":
                n = int(self.fs_n.get())
                self.fs_map = bt.run_map(n, self.fs_material.get(), sf, cases, L, geo, self.fs_composite.get(), **kw)
                sigma_y = self.fs_map["sigma_y"]
                for t in self.fs_map["table"]:
                    if t["ok"]:
                        dd = bt.map_design(n, t["size"], *t["area"], sigma_y, sf, cases, L, geo,
                                           self.fs_composite.get(), **kw)
                        dd.map_row = t
                        designs.append(dd)
            elif mode == "plate":
                sigma_y = bt.MATERIALS[self.fs_material.get()][0]
                d = bt.solve_plate(int(self.fs_n.get()), self.fs_size.get(), sigma_y, sf, cases, L, geo,
                                   self.fs_composite.get(), **kw)
                designs = [d] if d is not None else []
            elif mode == "direct":
                sigma_y = bt.MATERIALS[self.fs_material.get()][0]
                try:
                    x_outer = float(self.fs_x.get()) / 1e3 if self.fs_x.get().strip() else None
                except ValueError:
                    x_outer = None
                d = bt.solve_direct(int(self.fs_n.get()), sigma_y, sf, cases, L, geo, self.fs_composite.get(),
                                    x_outer, **kw)
                designs = [d] if d is not None else []
            elif mode == "material":
                sigma_y = bt.MATERIALS[self.fs_material.get()][0]
                for d in bt.all_layouts(self.fs_composite.get(), self.fs_spread.get()):
                    res = bt.size_for_material(d, sigma_y, sf, cases, L, geo, **kw)
                    if res is not None:
                        designs.append(res)
                designs.sort(key=lambda d: (round(d.area, 9), d.n, d.D, d.sigma_y_req))
                designs = bt.dedupe(designs)
            else:
                sigma_y = None
                for d in bt.all_layouts(self.fs_composite.get(), self.fs_spread.get()):
                    res = bt.evaluate_size(d, self.fs_size.get(), sf, cases, L, geo, **kw)
                    if res is not None:
                        designs.append(res)
                designs.sort(key=lambda d: (round(d.area, 9), d.sigma_y_req, d.n))
                designs = bt.dedupe(designs)
        finally:
            self.config(cursor="")
        self.fs_sigma_y, self.fs_mode_used, self.fs_sf_used = sigma_y, mode, sf
        self.fs_results = designs[:30]
        self._set_fs_headings(mode)
        self.fs_tree.delete(*self.fs_tree.get_children())
        if not designs:
            self.fs_status.config(text="No layout works (needs more than M12, or Mx with a single row).", foreground=RED)
            return
        pick = 0
        for i, d in enumerate(self.fs_results):
            plate = f"{d.W * 1e3:.1f} x {d.H * 1e3:.1f}"
            if mode == "map":
                t = d.map_row
                fmt = lambda p: f"{p[0] * 1e3:.0f} x {p[1] * 1e3:.1f}"
                res = f"{d.W * d.H * 1e4:.1f}"
                last = f"{sigma_y / d.sigma_y_req - 1:+.3f}   |   {fmt(t['narrow'])}   |   {fmt(t['low'])}"
                if d.W * d.H < self.fs_results[pick].W * self.fs_results[pick].H:
                    pick = i
            elif mode != "size":
                res = f"{d.z_req * 1e3:.2f}" if mode == "plate" else f"{d.D_req * 500:.2f}"
                last = f"{sigma_y / d.sigma_y_req - 1:+.3f}"
            else:
                ok = self._materials_for(d.sigma_y_req)
                res, last = f"{d.sigma_y_req / 1e6:.0f} MPa", ", ".join(ok) if ok else "none in the list"
                if ok and not self._materials_for(self.fs_results[pick].sigma_y_req):
                    pick = i
            self.fs_tree.insert("", "end", iid=str(i), values=(i + 1, d.label(), d.size, plate, res, last))
        self.fs_status.config(foreground="#555", text=(
            f"Map: {self.fs_map['Wg'].size} plates tried; one row per size (its smallest plate). "
            f"Figure and CSV saved in output/." if mode == "map" else
            "Plate solve: required distance z of the rows from the neutral axis, then plate = 2 (z + 1.5 D)."
            if mode == "plate" else
            "Direct solve: one equation, one unknown (D); fasteners at the corners." if mode == "direct" else
            f"{len(designs)} layouts work; the 30 with the smallest plate are listed. Click one for details."))
        self.fs_tree.selection_set(str(pick))
        self.fs_tree.see(str(pick))
        if mode == "map":
            self._show_map_window()

    def _show_map_window(self):
        """Show the saved map figure in its own window (re-used on every run)."""
        png = self.fs_map["files"][0]
        if getattr(self, "fs_map_win", None) is not None and self.fs_map_win.winfo_exists():
            self.fs_map_win.destroy()
        win = tk.Toplevel(self)
        win.title(f"Plate map - {png}")
        img = tk.PhotoImage(file=str(png))
        factor = max(1, int(np.ceil(max(img.width() / (self.winfo_screenwidth() * 0.6),
                                        img.height() / (self.winfo_screenheight() * 0.75)))))
        img = img.subsample(factor)
        lab = ttk.Label(win, image=img)
        lab.image = img                       # keep a reference, or Tk drops the image
        lab.pack()
        ttk.Label(win, text=f"Saved as {png} (and .pdf, .csv)", foreground="#555").pack(pady=4)
        self.fs_map_win = win

    def _show_pattern(self, keep_lc=False):
        sel = self.fs_tree.selection()
        if not sel:
            return
        d = self.fs_results[int(sel[0])]
        self.fs_cfg = d
        g, cases = self._get(), self._cases()
        names = [c.name for c in cases]
        self.fs_lc_box.config(values=names)
        if not keep_lc or self.fs_lc.get() not in names:
            self.fs_lc.set(d.crit["lc"])
        lc = cases[names.index(self.fs_lc.get())]
        F, M = fs.loads_at_plate(lc, g["L"], **self._fs_kwargs())
        r = fs.fastener_forces(d.x, d.z, d.D, F, M)
        r["F_ip_x"], r["F_ip_z"] = r["F_x_direct"] + r["F_x_M"], r["F_z_direct"] + r["F_z_M"]
        A = np.pi * d.D ** 2 / 4
        V, N = r["P"], np.maximum(r["T"], 0.0)
        bt.CRITERION = self.fs_crit_used
        s_T = np.sqrt(N ** 2 + bt.k_shear() * V ** 2) / A
        i = int(np.argmax(s_T))
        mohr = bt.Mohr(N[i] / A, V[i] / A)
        self.fs_view = dict(lc=lc, r=r, i=i, mohr=mohr)

        sf, sy = self.fs_sf_used, self.fs_sigma_y
        worst = mohr.equivalent * sf
        if sy:
            ms = sy / worst - 1
            self.fs_ms_label.config(text=f"MS = {ms:+.3f}   ({self.fs_material.get()}, sigma_y = {sy / 1e6:.0f} MPa)",
                                    fg=ms_colour(ms))
            tail = f"r_req (continuous) = {d.D_req * 500:.2f} mm -> {d.size}"
            if getattr(d, "map_point", False):
                tail = f"smallest {d.size} plate in the W x H map (1 mm grid)"
            if getattr(d, "plate_solved", False):
                tail = (f"z_req = {d.z_req * 1e3:.2f} mm from the neutral axis at x = +-{d.x_in * 1e3:.2f} mm"
                        + (" (plate height set by the lug)" if d.H > 2 * (d.z_req + 1.5 * d.D) + 1e-9 else ""))
                if d.n_cols == 1 and (hz := bt.hand_z(d, cases, g["L"], sy, sf, **self._fs_kwargs())):
                    tail += f"\nhand check: z_req = {hz['z_req'] * 1e3:.2f} mm"
            if getattr(d, "direct", False) and d.n_cols == 1:
                hc = bt.hand_estimate(d, cases, g["L"], sy, sf, **self._fs_kwargs())
                tail += f"\nhand check: r_req = {hc['r_req'] * 1e3:.2f} mm"
        else:
            ok = self._materials_for(worst)
            self.fs_ms_label.config(text=f"Required sigma_y = {worst / 1e6:.0f} MPa",
                                    fg=GREEN if ok else RED)
            tail = "Materials: " + (", ".join(ok) if ok else "none in the list")
        self.fs_info.config(text=(
            f"{d.n} x {d.size}: r = {d.D * 500:.2f} mm, hole r = {fs.FASTENERS[d.size]['hole'] / 2:.2f} mm\n"
            f"plate W x H = {d.W * 1e3:.1f} x {d.H * 1e3:.1f} mm\n"
            f"critical: fastener {i + 1} in {lc.name} (worst overall: {d.crit['i'] + 1} in {d.crit['lc']})\n"
            f"V = {V[i]:.0f} N, N = {N[i]:.0f} N, A = {A * 1e6:.2f} mm^2\n"
            f"sigma = {mohr.sigma / 1e6:.1f} MPa, tau = {mohr.tau / 1e6:.1f} MPa\n"
            f"centre = {mohr.centre / 1e6:.1f}, radius = {mohr.radius / 1e6:.1f} MPa\n"
            f"sigma_1 = {mohr.sigma_1 / 1e6:.1f}, sigma_2 = {mohr.sigma_2 / 1e6:.1f} MPa\n"
            + (f"von Mises = sqrt(s1^2 - s1 s2 + s2^2) = {mohr.von_mises / 1e6:.1f} MPa (x SF {sf:g})\n"
             if bt.CRITERION == "von_mises" else
             f"Tresca = sigma_1 - sigma_2 = {mohr.tresca / 1e6:.1f} MPa (x SF {sf:g})\n") + tail +
            (f"\nNOTE: {note}" if (note := bt.pitch_note(d, self.fs_composite.get())) else "")))
        self.fs_ftree.delete(*self.fs_ftree.get_children())
        for k in range(d.n):
            self.fs_ftree.insert("", "end", values=(k + 1, f"{r['x'][k] * 1e3:.2f}", f"{r['z'][k] * 1e3:.2f}",
                                                     f"{V[k]:.0f}", f"{r['T'][k]:.0f}", f"{s_T[k] / 1e6:.0f}"))
        self._draw_plate()
        self._draw_mohr()

    def _draw_plate(self):
        c = self.fs_canvas
        c.delete("all")
        d, g = self.fs_cfg, self._get()
        if d is None or g is None or self.fs_view is None:
            c.create_text(10, 10, anchor="nw", fill="#777", text="Press 'Size back-up plate' to see the layout.")
            return
        lc, r, crit = self.fs_view["lc"], self.fs_view["r"], self.fs_view["i"]
        Wc, Hc = c.winfo_width(), c.winfo_height()
        s = min((Wc - 60) / (d.W * 1e3), (Hc - 90) / (d.H * 1e3))
        cx, cy = Wc / 2, Hc / 2 + 5

        def pt(xm, zm):  # model metres -> canvas (z up)
            return cx + xm * 1e3 * s, cy - zm * 1e3 * s

        x0, y0 = pt(-d.W / 2, d.H / 2)
        x1, y1 = pt(d.W / 2, -d.H / 2)
        c.create_rectangle(x0, y0, x1, y1, fill="#eceff1", outline="black")
        for xa in (-(g["h"] / 2 + g["t1"]), g["h"] / 2):  # the two lug flanges
            a, b = pt(xa, g["w"] / 2)
            e, f = pt(xa + g["t1"], -g["w"] / 2)
            c.create_rectangle(a, b, e, f, fill="#c8e6c9", outline="#2e7d32")
        T_abs = max(1.0, float(np.max(np.abs(r["T"]))))
        P_max = max(1.0, float(np.max(r["P"])))
        arrow_len = 0.2 * min(d.W, d.H) * 1e3 * s
        for k in range(d.n):
            px, py = pt(r["x"][k], r["z"][k])
            rad = d.D / 2 * 1e3 * s
            t = r["T"][k] / T_abs
            col = (f"#ff{int(255 * (1 - t)):02x}{int(255 * (1 - t)):02x}" if t >= 0
                   else f"#{int(255 * (1 + t)):02x}{int(255 * (1 + t)):02x}ff")
            c.create_oval(px - rad, py - rad, px + rad, py + rad, fill=col,
                          outline="black", width=3 if k == crit else 1)
            Lk = arrow_len * r["P"][k] / P_max
            ux, uz = r["F_ip_x"][k] / max(r["P"][k], 1e-9), r["F_ip_z"][k] / max(r["P"][k], 1e-9)
            c.create_line(px, py, px + ux * Lk, py - uz * Lk, arrow="last", fill="#333", width=1.5)
            c.create_text(px + rad + 2, py + rad + 2, text=str(k + 1), anchor="nw", font=("Segoe UI", 7), fill="#555")
        gx, gy = pt(r["x_cg"], r["z_cg"])
        c.create_line(gx - 6, gy, gx + 6, gy)
        c.create_line(gx, gy - 6, gx, gy + 6)
        c.create_text(10, 8, anchor="nw", font=("Segoe UI", 10, "bold"),
                      text=f"Back-up plate (x-z), load case {lc.name}")
        c.create_text(10, 28, anchor="nw", font=("Segoe UI", 8), fill="#555",
                      text=f"x right, z up  |  plate {d.W * 1e3:.1f} x {d.H * 1e3:.1f} mm")
        c.create_text(10, Hc - 8, anchor="sw", fill="#555", font=("Segoe UI", 8),
                      text="arrow = V  ·  red/blue = tension/compression N  ·  thick = critical  ·  + = c.g.")

    def _draw_vonmises(self, kind):
        """von Mises yield surface on the stress canvas (Tresca dashed for comparison).
        vm_st: sigma-tau plane, sigma^2 + 3 tau^2 = S^2;  vm_12: principal plane, s1^2 - s1 s2 + s2^2 = S^2.
        S = sigma_y / SF (material known) or the required sigma_y (size known: the point lies on the surface)."""
        c = self.fs_mohr
        Wc, Hc = c.winfo_width(), c.winfo_height()
        title = "von Mises yield surface (σ–τ)" if kind == "vm_st" else "von Mises yield surface (σ1–σ2)"
        c.create_text(10, 8, anchor="nw", font=("Segoe UI", 10, "bold"), text=title)
        if self.fs_view is None:
            return
        m, sf, sy = self.fs_view["mohr"], self.fs_sf_used, self.fs_sigma_y
        vm = m.von_mises
        S = sy / sf if sy else vm                      # allowable equivalent stress
        k = S / vm
        BLUE, ORANGE = "#2a78d6", "#eb6834"
        th = np.linspace(0, 2 * np.pi, 361)
        if kind == "vm_st":
            p, q = m.sigma, m.tau
            xlo, xhi, ylo, yhi = -0.08 * S, 1.3 * S, -0.08 * S, 0.68 * S
            vmx, vmy = S * np.cos(th), S / np.sqrt(3) * np.sin(th)
            trx, try_ = S * np.cos(th), S / 2 * np.sin(th)
            xlab, ylab, plab = "σ = N/A", "τ = V/A", "(σ, τ)"
        else:
            p, q = m.sigma_1, m.sigma_2
            xlo, xhi, ylo, yhi = -1.2 * S, 1.2 * S, -1.2 * S, 1.2 * S
            rad = S / np.sqrt(np.cos(th) ** 2 - np.cos(th) * np.sin(th) + np.sin(th) ** 2)
            vmx, vmy = rad * np.cos(th), rad * np.sin(th)
            trx = np.array([S, S, 0, -S, -S, 0, S])
            try_ = np.array([0, S, S, 0, -S, -S, 0])
            xlab, ylab, plab = "σ1", "σ2", "(σ1, σ2)"
        top, bottom_pad, side = 34, 46, 16
        s = min((Wc - 2 * side) / (xhi - xlo), (Hc - top - bottom_pad) / (yhi - ylo))
        ox = side + (Wc - 2 * side - s * (xhi - xlo)) / 2 - xlo * s
        oy = top + (Hc - top - bottom_pad - s * (yhi - ylo)) / 2 + yhi * s

        def pt(a, b):
            return ox + a * s, oy - b * s

        c.create_line(*pt(xlo, 0), *pt(xhi, 0), arrow="last", fill="#777")
        c.create_line(*pt(0, ylo), *pt(0, yhi), arrow="last", fill="#777")
        c.create_text(*pt(xhi, 0), text=xlab, anchor="se", fill="#555", font=("Segoe UI", 8))
        c.create_text(pt(0, yhi)[0] + 4, pt(0, yhi)[1], text=ylab, anchor="nw", fill="#555", font=("Segoe UI", 8))
        def clipped(xs, ys, **opt):  # draw only the parts of the curve inside the plot window
            inside = (xs >= xlo) & (xs <= xhi) & (ys >= ylo) & (ys <= yhi)
            run = []
            for a, b, ok in zip(xs, ys, inside):
                if ok:
                    run += list(pt(a, b))
                elif len(run) >= 4:
                    c.create_line(*run, **opt)
                    run = []
                else:
                    run = []
            if len(run) >= 4:
                c.create_line(*run, **opt)

        if kind == "vm_12":  # hexagon: densify the edges so clipping works the same way
            t = np.linspace(0, 1, 40)[:, None]
            seg = [(trx[i] + (trx[i + 1] - trx[i]) * t, try_[i] + (try_[i + 1] - try_[i]) * t) for i in range(6)]
            trx = np.concatenate([a.ravel() for a, _ in seg])
            try_ = np.concatenate([b.ravel() for _, b in seg])
        clipped(trx, try_, fill=ORANGE, dash=(5, 3), width=1.5)
        clipped(vmx, vmy, fill=BLUE, width=2)
        c.create_line(*pt(0, 0), *pt(k * p, k * q), fill="#90a4ae", dash=(3, 3))
        bx, by = pt(k * p, k * q)
        c.create_oval(bx - 4, by - 4, bx + 4, by + 4, fill=BLUE, outline="white")
        px, py = pt(p, q)
        c.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#0b0b0b", outline="white")
        c.create_text(px - 8, py + 6, anchor="ne", font=("Segoe UI", 8),
                      text=f"{plab} = ({p / 1e6:.0f}, {q / 1e6:.0f})")
        right_room = bx + 110 < Wc
        c.create_text(bx + 6 if right_room else bx - 6, by - 6, anchor="sw" if right_room else "se",
                      font=("Segoe UI", 8), fill="#555", text=f"limit: {k:.3f} × load")
        c.create_text(Wc - 10, 30, anchor="ne", font=("Segoe UI", 8), fill=BLUE, text="— von Mises")
        c.create_text(Wc - 10, 44, anchor="ne", font=("Segoe UI", 8), fill=ORANGE, text="- - Tresca")
        tail = (f"MS = {S / 1e6:.0f}/{vm / 1e6:.0f} − 1 = {k - 1:+.3f}" if sy else
                f"required σy = SF × σ_vm = {sf * vm / 1e6:.0f} MPa (on the surface)")
        c.create_text(10, Hc - 22, anchor="sw", fill="#333", font=("Segoe UI", 8),
                      text=f"σ_vm = {vm / 1e6:.1f} MPa, σy/SF = {S / 1e6:.0f} MPa")
        c.create_text(10, Hc - 8, anchor="sw", fill="#333", font=("Segoe UI", 8), text=tail)

    def _draw_mohr(self):
        c = self.fs_mohr
        c.delete("all")
        kind = self.fs_stress_view.get() if hasattr(self, "fs_stress_view") else "mohr"
        if kind != "mohr":
            return self._draw_vonmises(kind)
        Wc, Hc = c.winfo_width(), c.winfo_height()
        c.create_text(10, 8, anchor="nw", font=("Segoe UI", 10, "bold"), text="Mohr's circle")
        if self.fs_view is None:
            return
        m, sf, sy = self.fs_view["mohr"], self.fs_sf_used, self.fs_sigma_y
        R_allow = sy / (2 * sf) if sy and bt.CRITERION == "tresca" else None
        span_hi = max(m.sigma_1, m.centre + (R_allow or 0)) * 1.1
        span_lo = min(m.sigma_2, m.centre - (R_allow or 0), 0) * 1.1 - 0.05 * span_hi
        s = (Wc - 70) / (span_hi - span_lo)
        s = min(s, (Hc - 90) / (2.2 * max(m.radius, R_allow or 0)))
        ox = 30 - span_lo * s
        oy = Hc / 2 + 5

        def pt(sig, tau):
            return ox + sig * s, oy - tau * s

        c.create_line(10, oy, Wc - 10, oy, arrow="last", fill="#777")
        c.create_text(Wc - 12, oy - 4, anchor="se", text="σ", fill="#555", font=("Segoe UI", 8))
        c.create_line(ox, Hc - 30, ox, 30, arrow="last", fill="#777")
        c.create_text(ox + 4, 32, anchor="nw", text="τ", fill="#555", font=("Segoe UI", 8))
        cx, cy = pt(m.centre, 0)
        if R_allow:
            rr = R_allow * s
            c.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline=GREEN, dash=(4, 3))
            c.create_text(10, Hc - 24, anchor="sw", fill=GREEN, font=("Segoe UI", 8),
                          text=f"dashed: Tresca limit, R = σy / (2 SF) = {R_allow / 1e6:.0f} MPa")
        rr = m.radius * s
        c.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline="#1565c0", width=2)
        for sig, tau, txt, anc in ((m.sigma, m.tau, "(σ, τ)", "sw"), (0.0, -m.tau, "(0, −τ)", "nw")):
            px, py = pt(sig, tau)
            c.create_line(px, py, *pt(0.0 if sig else m.sigma, -tau), fill="#90a4ae", dash=(2, 2))
            c.create_oval(px - 3, py - 3, px + 3, py + 3, fill="#1565c0", outline="")
            c.create_text(px + 4, py - 2, anchor=anc, text=txt, font=("Segoe UI", 8))
        for val, name in ((m.sigma_1, "σ1"), (m.sigma_2, "σ2")):
            px, py = pt(val, 0)
            c.create_oval(px - 3, py - 3, px + 3, py + 3, fill="#c62828", outline="")
            c.create_text(px, py + 6, anchor="n", text=f"{name}\n{val / 1e6:.0f}", font=("Segoe UI", 8),
                          fill="#c62828", justify="center")
        px, py = pt(m.centre, m.radius)
        c.create_text(px, py - 3, anchor="s", text=f"τmax = {m.tau_max / 1e6:.0f} MPa", font=("Segoe UI", 8))
        c.create_text(10, Hc - 8, anchor="sw", fill="#555", font=("Segoe UI", 8),
                      text=(f"von Mises: √(σ1² − σ1σ2 + σ2²) = {m.von_mises / 1e6:.0f} MPa "
                            f"(× SF = {m.von_mises * sf / 1e6:.0f})" if bt.CRITERION == "von_mises" else
                            f"Tresca: σ1 − σ2 = {m.tresca / 1e6:.0f} MPa (× SF = {m.tresca * sf / 1e6:.0f})"))

    def export_fasteners(self):
        if self.fs_cfg is None:
            messagebox.showinfo("Export", "Size the back-up plate and select a layout first.")
            return
        mode_text = (f"material {self.fs_material.get()}, {self.fs_cfg.n} x {self.fs_cfg.size}, smallest plate from map"
                     if self.fs_mode_used == "map" else
                     f"material {self.fs_material.get()}, {self.fs_cfg.n} x {self.fs_cfg.size}, plate solved"
                     if self.fs_mode_used == "plate" else
                     f"material {self.fs_material.get()}, {self.fs_cfg.n} fasteners, direct solve"
                     if self.fs_mode_used == "direct" else
                     f"material {self.fs_material.get()} known" if self.fs_mode_used == "material"
                     else f"fastener {self.fs_cfg.size} chosen")
        g = self._get()
        bt.write_outputs(self.fs_cfg, self.fs_sigma_y, self.fs_sf_used, mode_text, (g["w"], g["t1"], g["h"]))
        tag = f"{self.fs_cfg.n}x{self.fs_cfg.size}"
        messagebox.showinfo("Exported", "Wrote tab_backplate_sizing.tex, tab_backplate_coordinates.tex, "
                                        f"backplate_coordinates.csv and the report figures fig_backplate_{tag}, "
                                        f"fig_mohr_{tag} and fig_vonmises_{tag} (.pdf and .png) to\n{bt.OUT}")

    # ------------------------------------------------------------------ load cases tab
    def _build_loads_tab(self, tab):
        gen = ttk.LabelFrame(tab, text="Generate from quasi-static launch loads (section 4.1)", padding=8)
        gen.pack(fill="x")
        self.gen_vars = {}
        specs = [("mass", "Attached mass [kg]", str(M_ATTACHED)), ("f_d", "Design factor f_d [-]", f"{F_D:.4f}"),
                 ("y_G", "CoM y_G [m]", str(R_G_STOWED[1])), ("z_G", "CoM z_G [m]", str(R_G_STOWED[2])),
                 ("n_x", "n_x values [g]", "-2, 2"), ("n_y", "n_y values [g]", "-2, 2"),
                 ("n_z", "n_z values [g]", "-6, 2.5")]
        for i, (key, label, default) in enumerate(specs):
            r, col = divmod(i, 2)
            ttk.Label(gen, text=label).grid(row=r, column=2 * col, sticky="w", padx=(0 if col == 0 else 20, 6), pady=2)
            self.gen_vars[key] = tk.StringVar(value=default)
            ttk.Entry(gen, textvariable=self.gen_vars[key], width=14).grid(row=r, column=2 * col + 1, sticky="w")
        ttk.Button(gen, text="Generate load cases", command=self.generate_cases).grid(
            row=3, column=2, columnspan=2, sticky="e", pady=(6, 0))
        ttk.Label(gen, text="F = f_d·m·g0·[n_x, n_y, n_z],  M = r_G × F about the pin centre;  "
                            "every combination of the listed load factors becomes one case.",
                  foreground="#555").grid(row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))

        ttk.Label(tab, text="Design loads at the pin centre, already including f_d. Double-click a cell to edit; "
                            "the results update when you press Enter.", foreground="#555").pack(anchor="w", pady=(10, 2))
        cols = ("name", "Fx", "Fy", "Fz", "Mx", "My", "Mz")
        heads = ("Case", "Fx [N]", "Fy [N]", "Fz [N]", "Mx [Nm]", "My [Nm]", "Mz [Nm]")
        self.tree = ttk.Treeview(tab, columns=cols, show="headings", height=12, selectmode="extended")
        for c, hd in zip(cols, heads):
            self.tree.heading(c, text=hd)
            self.tree.column(c, width=90, anchor="e" if c != "name" else "w")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", self._edit_cell)

        btns = ttk.Frame(tab)
        btns.pack(fill="x", pady=(6, 0))
        for text, cmd in (("Add case", self.add_case), ("Delete selected", self.delete_cases),
                          ("Reset to section 4.1", self.reset_cases), ("Import CSV…", self.import_csv),
                          ("Export CSV…", self.export_csv)):
            ttk.Button(btns, text=text, command=cmd).pack(side="left", padx=(0, 6))
        self._fill_tree()

    def _fill_tree(self):
        self.tree.delete(*self.tree.get_children())
        for c in self.base_cases:
            self.tree.insert("", "end", values=(c.name, *(f"{v:.1f}" for v in (*c.F, *c.M))))

    def _cases_from_tree(self):
        cases = []
        for iid in self.tree.get_children():
            v = self.tree.item(iid, "values")
            nums = [float(x) for x in v[1:]]
            cases.append(LoadCase(str(v[0]), np.array(nums[:3]), np.array(nums[3:])))
        return cases

    def _set_cases(self, cases, refill=True):
        if not cases:
            messagebox.showwarning("Load cases", "At least one load case is needed.")
            return
        self.base_cases = cases
        if refill:
            self._fill_tree()
        self.update_results()

    def _edit_cell(self, event):
        iid, col = self.tree.identify_row(event.y), self.tree.identify_column(event.x)
        if not iid or not col:
            return
        ci = int(col[1:]) - 1
        x, y, w, h = self.tree.bbox(iid, col)
        entry = ttk.Entry(self.tree)
        entry.insert(0, self.tree.item(iid, "values")[ci])
        entry.select_range(0, "end")
        entry.place(x=x, y=y, width=w, height=h)
        entry.focus_set()

        def commit(_=None):
            text = entry.get().strip()
            entry.destroy()
            vals = list(self.tree.item(iid, "values"))
            if ci > 0:
                try:
                    text = f"{float(text):.1f}"
                except ValueError:
                    messagebox.showerror("Invalid number", f"'{text}' is not a number.")
                    return
            vals[ci] = text
            self.tree.item(iid, values=vals)
            self._set_cases(self._cases_from_tree(), refill=False)

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)
        entry.bind("<Escape>", lambda _: entry.destroy())

    def add_case(self):
        n = len(self.tree.get_children()) + 1
        self.tree.insert("", "end", values=(f"LC{n}", *(["0.0"] * 6)))
        self._set_cases(self._cases_from_tree(), refill=False)

    def delete_cases(self):
        sel = self.tree.selection()
        if sel and len(sel) < len(self.tree.get_children()):
            self.tree.delete(*sel)
            self._set_cases(self._cases_from_tree(), refill=False)

    def reset_cases(self):
        for key, val in (("mass", str(M_ATTACHED)), ("f_d", f"{F_D:.4f}"), ("y_G", str(R_G_STOWED[1])),
                         ("z_G", str(R_G_STOWED[2])), ("n_x", "-2, 2"), ("n_y", "-2, 2"), ("n_z", "-6, 2.5")):
            self.gen_vars[key].set(val)
        self._set_cases(launch_load_cases())

    def generate_cases(self):
        try:
            g = {k: self.gen_vars[k].get() for k in self.gen_vars}
            factors = {k: [float(x) for x in g[k].replace(";", ",").split(",") if x.strip()]
                       for k in ("n_x", "n_y", "n_z")}
            cases = launch_load_cases(mass=float(g["mass"]), f_d=float(g["f_d"]),
                                      r_g=[0.0, float(g["y_G"]), float(g["z_G"])], **factors)
        except ValueError as e:
            messagebox.showerror("Invalid input", f"Could not read the generator inputs:\n{e}")
            return
        self._set_cases(cases)

    def import_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")], initialdir=dl.OUT.parent)
        if not path:
            return
        try:
            cases = load_cases_from_csv(path)
        except (KeyError, ValueError, OSError) as e:
            messagebox.showerror("Import failed", f"Expected columns {', '.join(CSV_HEADER)}\n\n{e}")
            return
        self._set_cases(cases)

    def export_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialdir=dl.OUT.parent, initialfile="load_cases.csv")
        if path:
            load_cases_to_csv(self.base_cases, path)

    # ------------------------------------------------------------------ helpers
    def _snap(self, key, step):
        v = self.vars[key].get()
        snapped = round(v / step) * step
        if abs(snapped - v) > 1e-9:
            self.vars[key].set(round(snapped, 3))

    def _get(self):
        try:
            g = {k: v.get() / 1e3 for k, v in self.vars.items()}
        except (tk.TclError, ValueError):
            return None
        if min(g.values()) <= 0 or g["w"] <= g["D1"]:
            return None
        return g

    def _cases(self):
        return self.base_cases if self.moments_on_lug.get() else dl.no_moment_cases(self.base_cases)

    # ------------------------------------------------------------------ actions
    def update_results(self):
        g = self._get()
        if g is None:
            self.status.config(text="Invalid input (need w > D1 > 0).")
            return
        mat = MATERIALS[self.material.get()]
        cases = self._cases()
        ms, gov = lug.check(g["D1"], g["w"], g["t1"], mat, cases, g["h"], g["L"],
                            fx_one_flange=self.fx_one_flange.get())
        self.result = {k: float(v) for k, v in ms.items()}, {k: int(v) for k, v in gov.items()}
        self.ms_box.config(text=f"Margins of safety (yield, worst of {len(cases)} load cases)")
        for key, _ in MODES:
            val, lc = self.ms_labels[key]
            m = self.result[0][key]
            val.config(text=f"{m:+.3f}", fg=ms_colour(m))
            lc.config(text=cases[self.result[1][key]].name)

        D1, w, t1 = g["D1"], g["w"], g["t1"]
        ar = float(lug.aav_over_abr(D1, w))
        mass = float(lug.mass(D1, w, t1, g["L"], mat, h=g["h"]))
        notes = []
        if not dl.WD_RANGE[0] <= w / D1 <= dl.WD_RANGE[1]:
            notes.append("W/D outside Fig. D1.12 range (1.5-5): Kt clamped")
        if ar > 1.4:
            notes.append("Aav/Abr > 1.4: Kty clamped to curve end")
        if t1 / D1 < dl.TD_MIN:
            notes.append("t/D < 0.06: below lowest Kbry curve")
        self.info.config(text=(
            f"Mass (2 flanges + pin): {mass * 1e3:7.1f} g     e = w/2 = {w / 2 * 1e3:.1f} mm\n"
            f"W/D = {w / D1:.2f}   e/D = {w / 2 / D1:.2f}   t/D = {t1 / D1:.3f}   Aav/Abr = {ar:.3f}\n"
            f"Kt = {float(kt(w / D1)):.3f}   Kbry = {float(kbry(w / 2 / D1, t1 / D1)):.3f}   "
            f"Kty = {float(kty(ar)):.3f}\n" + ("\n".join("! " + n for n in notes) if notes else "")))
        self.status.config(text="")
        if getattr(self, "fs_results", None):
            self.fs_status.config(text="Inputs changed: press 'Size back-up plate' again to update.",
                                  foreground=AMBER)
        self.draw()

    def optimise(self):
        g = self._get()
        if g is None:
            return
        self.status.config(text="Searching grid ...")
        self.config(cursor="watch")
        self.update_idletasks()
        res = dl.optimise(MATERIALS[self.material.get()], self._cases(), h=g["h"], L=g["L"],
                          fx_one_flange=self.fx_one_flange.get())
        self.config(cursor="")
        if res is None:
            self.status.config(text="No feasible design on the search grid.")
            return
        D1, w, t1 = (round(v * 1e3, 2) for v in res[:3])
        self.vars["D1"].set(D1)
        self.vars["w"].set(w)
        self.vars["t1"].set(t1)
        self.status.config(text=f"Lightest: D1 {D1}, w {w}, t1 {t1} mm, {res[3] * 1e3:.1f} g")

    def export(self):
        g = self._get()
        if g is None:
            return
        mat = MATERIALS[self.material.get()]
        cases = self._cases()
        load_rows = []
        for lc in cases:
            P, ang = lug.net_load(lc)
            (fyA, fzA), (fyB, fzB), _ = lug.flange_loads(lc, g["h"], g["t1"], self.fx_one_flange.get())
            load_rows.append((lc.name, P, ang, fyA, fzA, fyB, fzB, max(np.hypot(fyA, fzA), np.hypot(fyB, fzB))))
        ms, gov = self.result
        m = float(lug.mass(g["D1"], g["w"], g["t1"], g["L"], mat, h=g["h"]))
        dl.OUT.mkdir(exist_ok=True)
        dl.write_outputs(load_rows, (g["D1"], g["w"], g["t1"], m, ms, gov), cases, [], h=g["h"])
        messagebox.showinfo("Exported", f"Wrote tab_lug_design.tex, tab_lug_loads.tex and lug_loads.csv to\n{dl.OUT}")

    # ------------------------------------------------------------------ drawing
    def draw(self):
        c = self.canvas
        c.delete("all")
        g = self._get()
        if g is None or not hasattr(self, "result"):
            return
        W, H = c.winfo_width(), c.winfo_height()
        if W < 50 or H < 50:
            return
        D1, w, t1, h, L = (g[k] * 1e3 for k in ("D1", "w", "t1", "h", "L"))
        fill = {GREEN: "#c8e6c9", AMBER: "#ffe0b2", RED: "#ffcdd2"}[ms_colour(self.result[0]["min"])]

        # side view (y-z): root at left, pin at distance L, round end radius w/2
        span_side = L + w / 2 + 10
        span_front = h + 2 * t1 + 30
        s = min((W - 80) / (span_side + span_front), (H - 70) / (w + 20))
        x0, yc = 40, H / 2 + 10
        c.create_text(x0, 18, text="Side view (y-z)", anchor="w", font=("Segoe UI", 10, "bold"))
        c.create_rectangle(x0 - 12, yc - w * s / 2 - 15, x0, yc + w * s / 2 + 15, fill="#ddd", outline="#999")
        pts = [(x0, yc - w * s / 2), (x0 + L * s, yc - w * s / 2)]
        for a in range(-90, 91, 6):
            r = w / 2 * s
            pts.append((x0 + L * s + r * math.cos(math.radians(a)), yc + r * math.sin(math.radians(a))))
        pts += [(x0 + L * s, yc + w * s / 2), (x0, yc + w * s / 2)]
        c.create_polygon(pts, fill=fill, outline="black")
        px = x0 + L * s
        c.create_oval(px - D1 * s / 2, yc - D1 * s / 2, px + D1 * s / 2, yc + D1 * s / 2, fill="white")
        self._dim(x0, yc + w * s / 2 + 22, px, yc + w * s / 2 + 22, f"L = {L:.1f}")
        self._dim(px + w * s / 2 + 14, yc - w * s / 2, px + w * s / 2 + 14, yc + w * s / 2, f"w = {w:.1f}", vertical=True)
        c.create_text(px, yc - D1 * s / 2 - 8, text=f"D1 = {D1:.1f}", font=("Segoe UI", 9))

        # front view (x-z): two flanges, gap h, pin
        fx0 = x0 + span_side * s + 50
        c.create_text(fx0, 18, text="Section through pin (x-z)", anchor="w", font=("Segoe UI", 10, "bold"))
        for xs in (fx0, fx0 + (t1 + h) * s):
            c.create_rectangle(xs, yc - w * s / 2, xs + t1 * s, yc + w * s / 2, fill=fill, outline="black")
        c.create_rectangle(fx0 + t1 * s + 2, yc - w * s / 2 + 6, fx0 + (t1 + h) * s - 2, yc + w * s / 2 - 6,
                           fill="#cfe0f5", outline="#7a9cc6")
        c.create_text(fx0 + (t1 + h / 2) * s, yc + w * s / 2 - 14, text="tang", fill="#4a6a96", font=("Segoe UI", 8))
        c.create_rectangle(fx0 - 4, yc - D1 * s / 2, fx0 + (2 * t1 + h) * s + 4, yc + D1 * s / 2, fill="#555")
        self._dim(fx0 + t1 * s, yc - w * s / 2 - 14, fx0 + (t1 + h) * s, yc - w * s / 2 - 14, f"h = {h:.1f}")
        self._dim(fx0, yc + w * s / 2 + 22, fx0 + t1 * s, yc + w * s / 2 + 22, f"t1 = {t1:.1f}")
        c.create_text(W - 10, H - 10, anchor="se", fill="#777", font=("Segoe UI", 8),
                      text="to scale, mm  |  colour = lowest MS (green ok, amber < 0.1, red failing)")

    def _dim(self, xa, ya, xb, yb, text, vertical=False):
        c = self.canvas
        c.create_line(xa, ya, xb, yb, arrow="both", arrowshape=(6, 7, 3))
        if vertical:
            c.create_text(xa + 6, (ya + yb) / 2, text=text, anchor="w", font=("Segoe UI", 9))
        else:
            c.create_text((xa + xb) / 2, ya + 10, text=text, font=("Segoe UI", 9))


if __name__ == "__main__":
    try:  # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    LugGUI().mainloop()
