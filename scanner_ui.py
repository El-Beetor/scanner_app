#!/usr/bin/env python3
"""
scanner_ui.py

Drag-and-drop GUI for stitch_remove_scanline.py.
Drop scan 1 and scan 2, choose DPI, click Run.
"""

import os
import sys
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
from tkinterdnd2 import DND_FILES, TkinterDnD

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch_remove_scanline as pipeline

# ── Colours ──────────────────────────────────────────────────────────────────
BG          = "#1C1C1E"
PANEL       = "#2C2C2E"
BORDER      = "#3A3A3C"
ACCENT      = "#0A84FF"
TEXT        = "#F2F2F7"
SUBTEXT     = "#8E8E93"
DROP_BG     = "#232325"
PRESSED     = "#48484A"
THUMB_W     = 280
THUMB_H     = 370
STEP_LIMIT  = 100       # px; a forced step beyond this is surely a typo


def parse_step(text):
    """The Step box: "Auto" (or empty) measures each scan's step -> None; a
    whole number of pixels (+7, -3, 0) forces it for both scans -> int.
    Raises ValueError for anything else."""
    t = text.strip()
    if t.lower() in ("", "auto"):
        return None
    try:
        value = int(t.replace("px", "").strip())
    except ValueError:
        raise ValueError(f"\u201c{t}\u201d is not a whole number of pixels") from None
    if abs(value) > STEP_LIMIT:
        raise ValueError(f"{value:+d}px is far beyond any sensor step (up to about \u00b112px)")
    return value


# ── Flat button ───────────────────────────────────────────────────────────────
class FlatButton(tk.Label):
    """A button drawn as a label. macOS draws tk.Button natively and ignores its
    background colour but not its text colour, which left white text on a pale
    button (Run) or no visible text at all (…). Click, hover and press colours,
    a disabled look, and Tab + Space/Return like a normal button."""

    def __init__(self, parent, text, command, bg, fg, hover, press, font,
                 padx=10, pady=4):
        super().__init__(parent, text=text, bg=bg, fg=fg, font=font, padx=padx, pady=pady,
                         cursor="hand2", takefocus=1, disabledforeground=SUBTEXT,
                         highlightthickness=2, highlightbackground=parent["bg"],
                         highlightcolor=TEXT)      # keyboard focus ring (Tab)
        self._colours = {"normal": bg, "hover": hover, "press": press, "disabled": BORDER}
        self._command = command
        self._pressed = False
        self._inside = False
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<space>", lambda e: self.invoke())
        self.bind("<Return>", lambda e: self.invoke())

    def _enabled(self):
        return str(self.cget("state")) != "disabled"

    def _paint(self):
        if not self._enabled():
            look = "disabled"
        elif self._pressed and self._inside:
            look = "press"
        else:
            look = "hover" if self._inside else "normal"
        super().configure(bg=self._colours[look])

    def configure(self, cnf=None, **kw):
        result = super().configure(cnf, **kw)
        if "state" in kw or (isinstance(cnf, dict) and "state" in cnf):
            self._pressed = False
            self._paint()
        return result

    config = configure

    def _hover(self, inside):
        self._inside = inside
        self._paint()

    def _press(self, event):
        if self._enabled():
            self._pressed = True
            self._paint()

    def _release(self, event):
        was_pressed, self._pressed = self._pressed, False
        self._inside = 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()
        self._paint()
        if was_pressed and self._inside:
            self.invoke()

    def invoke(self):
        if self._enabled():
            self._command()


# ── Drop zone ─────────────────────────────────────────────────────────────────
class DropZone(tk.Frame):
    def __init__(self, parent, label, on_file, **kw):
        super().__init__(parent, bg=PANEL, **kw)
        self.on_file = on_file
        self.path    = None
        self._photo  = None

        self.canvas = tk.Canvas(self, width=THUMB_W, height=THUMB_H,
                                bg=DROP_BG, highlightthickness=2,
                                highlightbackground=BORDER, cursor="hand2")
        self.canvas.pack(padx=14, pady=(14, 6))

        tk.Label(self, text=label, bg=PANEL, fg=TEXT,
                 font=("Helvetica", 13, "bold")).pack()

        self.sub = tk.Label(self, text="Drop image here", bg=PANEL, fg=SUBTEXT,
                            font=("Helvetica", 11))
        self.sub.pack(pady=(2, 0))

        FlatButton(self, "Browse…", self._browse, bg=PANEL, fg=ACCENT, hover=BORDER,
                   press=PRESSED, font=("Helvetica", 11)).pack(pady=(4, 14))

        self._placeholder()

        self.canvas.drop_target_register(DND_FILES)
        self.canvas.dnd_bind("<<Drop>>",      self._on_drop)
        self.canvas.dnd_bind("<<DragEnter>>", lambda e: self.canvas.config(highlightbackground=ACCENT))
        self.canvas.dnd_bind("<<DragLeave>>", lambda e: self.canvas.config(highlightbackground=BORDER))

    def _placeholder(self):
        self.canvas.delete("all")
        w, h = THUMB_W, THUMB_H
        self.canvas.create_rectangle(10, 10, w-10, h-10,
                                     outline=BORDER, dash=(6, 4), width=2)
        self.canvas.create_text(w//2, h//2 - 16, text="⬇", fill=BORDER,
                                font=("Helvetica", 36))
        self.canvas.create_text(w//2, h//2 + 28, text="drop here or browse",
                                fill=SUBTEXT, font=("Helvetica", 11))

    def _parse(self, raw):
        p = raw.strip()
        return p[1:-1] if p.startswith("{") and p.endswith("}") else p

    def _on_drop(self, event):
        self.canvas.config(highlightbackground=BORDER)
        self.set_file(self._parse(event.data))

    def _browse(self):
        p = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff"), ("All", "*.*")])
        if p:
            self.set_file(p)

    def set_file(self, path):
        self.path = path
        self.sub.config(text=os.path.basename(path), fg=TEXT)
        self._thumbnail(path)
        self.on_file(path)

    def _thumbnail(self, path):
        try:
            img = Image.open(path)
            img.thumbnail((THUMB_W - 20, THUMB_H - 20), Image.LANCZOS)
            self._photo = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(THUMB_W // 2, THUMB_H // 2,
                                     anchor="center", image=self._photo)
        except Exception as e:
            self.canvas.delete("all")
            self.canvas.create_text(THUMB_W // 2, THUMB_H // 2,
                                    text=str(e), fill="red",
                                    font=("Helvetica", 10), width=THUMB_W - 20)


# ── "Already exists" dialog ──────────────────────────────────────────────────
def ask_replace(parent, path):
    """Finder-style choice for an output file that already exists. Returns
    "keep" (save the new stitch next to it as name_2.png), "replace", or None."""
    name = os.path.basename(path)
    alt = os.path.basename(pipeline.next_free_path(path))
    win = tk.Toplevel(parent)
    win.title("File already exists")
    win.configure(bg=BG)
    win.resizable(False, False)
    win.transient(parent)
    tk.Label(win, text=f"\u201c{name}\u201d already exists.", bg=BG, fg=TEXT,
             font=("Helvetica", 13, "bold")).pack(padx=24, pady=(20, 6), anchor="w")
    tk.Label(win, text=f"Keep Both saves the new stitch as \u201c{alt}\u201d.\n"
                       "Replace overwrites the existing file.",
             bg=BG, fg=SUBTEXT, font=("Helvetica", 11), justify="left").pack(padx=24, anchor="w")
    choice = {"value": None}

    def done(value):
        choice["value"] = value
        win.destroy()

    row = tk.Frame(win, bg=BG)
    row.pack(padx=24, pady=(16, 20), anchor="e")
    ttk.Button(row, text="Cancel", command=lambda: done(None)).pack(side="left", padx=(0, 8))
    ttk.Button(row, text="Replace", command=lambda: done("replace")).pack(side="left", padx=(0, 8))
    keep = ttk.Button(row, text="Keep Both", default="active", command=lambda: done("keep"))
    keep.pack(side="left")
    win.bind("<Return>", lambda e: done("keep"))
    win.bind("<Escape>", lambda e: done(None))
    win.protocol("WM_DELETE_WINDOW", lambda: done(None))
    win.update_idletasks()
    x = parent.winfo_rootx() + (parent.winfo_width() - win.winfo_width()) // 2
    y = parent.winfo_rooty() + (parent.winfo_height() - win.winfo_height()) // 3
    win.geometry(f"+{max(0, x)}+{max(0, y)}")
    win.grab_set()
    keep.focus_set()
    parent.wait_window(win)
    return choice["value"]


# ── Main app ──────────────────────────────────────────────────────────────────
class App(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("Scanner Line Fix")
        self.configure(bg=BG)
        self._replace_ok = None          # an existing file the save panel already confirmed
        self._step_used = None           # Step box text a run has used (a forced step)
        self.resizable(False, False)
        self._build()
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w,  h  = self.winfo_width(),       self.winfo_height()
        self.geometry(f"+{(sw-w)//2}+{(sh-h)//2}")

    def _build(self):
        # Header
        tk.Label(self, text="Scanner Line Fix", bg=BG, fg=TEXT,
                 font=("Helvetica", 20, "bold")).pack(pady=(22, 4))
        tk.Label(self, text="Remove the blue scan-line artifact by stitching two shifted scans",
                 bg=BG, fg=SUBTEXT, font=("Helvetica", 11)).pack(pady=(0, 18))

        # Drop zones
        row = tk.Frame(self, bg=BG)
        row.pack(padx=24)
        self.z1 = DropZone(row, "Scan 1  —  base", self._on_img1)
        self.z1.pack(side="left", padx=(0, 12))
        self.z2 = DropZone(row, "Scan 2  —  shifted", self._on_img2)
        self.z2.pack(side="left")

        # Options
        opts = tk.Frame(self, bg=BG)
        opts.pack(padx=24, pady=16, fill="x")

        tk.Label(opts, text="DPI:", bg=BG, fg=TEXT,
                 font=("Helvetica", 12)).grid(row=0, column=0, sticky="w")

        cfg = pipeline.load_config()
        dpi_choices = [k.replace("dpi_", "") for k in cfg if k.startswith("dpi_")] or ["600"]
        self.dpi_choices = dpi_choices
        self.dpi_var = tk.StringVar(value=dpi_choices[0])
        self.dpi_box = ttk.Combobox(opts, textvariable=self.dpi_var, values=dpi_choices,
                                    width=7, state="readonly")
        self.dpi_box.grid(row=0, column=1, padx=(6, 18), sticky="w")

        # Vertical sensor step: measured per scan (Auto), or forced for both scans
        tk.Label(opts, text="Step:", bg=BG, fg=TEXT,
                 font=("Helvetica", 12)).grid(row=0, column=2, sticky="w")
        self.step_var = tk.StringVar(value="Auto")
        ttk.Combobox(opts, textvariable=self.step_var, values=["Auto"],
                     width=6).grid(row=0, column=3, padx=(6, 18), sticky="w")

        tk.Label(opts, text="Output:", bg=BG, fg=TEXT,
                 font=("Helvetica", 12)).grid(row=0, column=4, sticky="w")
        self.out_var = tk.StringVar(value="stitched_result.png")
        tk.Entry(opts, textvariable=self.out_var, bg=PANEL, fg=TEXT,
                 insertbackground=TEXT, font=("Helvetica", 12),
                 relief="flat", width=22).grid(row=0, column=5, padx=(6, 4))
        FlatButton(opts, "…", self._pick_out, bg=PANEL, fg=TEXT, hover=BORDER,
                   press=PRESSED, font=("Helvetica", 12), padx=8, pady=1).grid(row=0, column=6)

        # Run button
        self.run_btn = FlatButton(self, "Run", self._run, bg=ACCENT, fg="white",
                                  hover="#0071E3", press="#0060C0",
                                  font=("Helvetica", 15, "bold"), padx=60, pady=11)
        self.run_btn.pack(pady=(0, 18))

        # Status + progress
        foot = tk.Frame(self, bg=BG)
        foot.pack(padx=24, pady=(0, 22), fill="x")
        self.status_var = tk.StringVar(value="Ready — drop two scans and click Run")
        tk.Label(foot, textvariable=self.status_var, bg=BG, fg=SUBTEXT,
                 font=("Helvetica", 11), anchor="w").pack(fill="x")
        self.bar = ttk.Progressbar(foot, mode="indeterminate")
        self.bar.pack(fill="x", pady=(6, 0))

    def _on_img1(self, path):
        base = os.path.splitext(os.path.basename(path))[0]
        default_out = os.path.join(os.path.dirname(path), f"{base}_stitched.png")
        self.out_var.set(pipeline.next_free_path(default_out))   # never an existing file
        self._select_dpi_for(path)
        self._check_pair_dpi()
        self._reset_step()

    def _on_img2(self, path):
        self._check_pair_dpi()
        self._reset_step()

    def _reset_step(self):
        """The step differs from scan to scan, so a forced step is for one pair:
        once a run has used it, a new scan sets the box back to Auto. A value
        typed since then (or before any run) is kept."""
        if self._step_used is not None and self.step_var.get() == self._step_used:
            self.step_var.set("Auto")
        self._step_used = None

    def _check_pair_dpi(self):
        """Warn when the two dropped scans disagree on DPI, whichever was dropped last."""
        if not (self.z1.path and self.z2.path):
            return
        d1 = pipeline.read_header_dpi(self.z1.path)
        d2 = pipeline.read_header_dpi(self.z2.path)
        if d1 and d2 and d1 != d2:
            self._set_status(f"⚠ Scan 1 is {d1}dpi but Scan 2 is {d2}dpi — rescan at the same DPI")

    def _select_dpi_for(self, path):
        """Select the DPI profile matching the file's header; list it (with a warning)
        if there is no calibration for it yet."""
        dpi = pipeline.read_header_dpi(path)
        if not dpi:
            self._set_status("Could not read DPI from file — check the DPI dropdown")
            return
        dpi = str(dpi)
        if dpi not in self.dpi_choices:
            self.dpi_choices.append(dpi)
            self.dpi_box["values"] = self.dpi_choices
            self._set_status(f"Scan is {dpi}dpi — no calibration for it yet "
                             f"(run: stitch_remove_scanline.py scan.jpg --calibrate --dpi {dpi})")
        else:
            self._set_status(f"Scan is {dpi}dpi — profile selected")
        self.dpi_var.set(dpi)

    def _pick_out(self):
        p = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All", "*.*")])
        if p:
            self.out_var.set(p)
            # The macOS save panel has already asked whether to replace an existing file.
            self._replace_ok = os.path.abspath(p) if os.path.exists(p) else None

    def _run(self):
        if not self.z1.path or not self.z2.path:
            messagebox.showwarning("Missing images",
                                   "Drop both Scan 1 and Scan 2 before running.")
            return
        try:
            step = parse_step(self.step_var.get())
        except ValueError as e:
            messagebox.showerror("Step", f"{e}.\n\nUse Auto to measure each scan's step, or a "
                                         "whole number of pixels (e.g. +7) to force it for both scans.")
            return
        try:
            output = pipeline.resolve_output_path(self.out_var.get(), self.z1.path,
                                                  log=lambda msg: None)
        except pipeline.PipelineError as e:
            messagebox.showerror("Can't save there", str(e))
            return
        overwrite = False
        if os.path.exists(output):
            if os.path.abspath(output) == self._replace_ok:
                overwrite = True                   # confirmed once, for the file that was there
                self._replace_ok = None
            else:
                choice = ask_replace(self, output)
                if choice is None:
                    return
                if choice == "replace":
                    overwrite = True
                else:
                    output = pipeline.next_free_path(output)
        self.out_var.set(output)
        self._step_used = None if step is None else self.step_var.get()
        self.run_btn.config(state="disabled")
        self.bar.start(10)
        threading.Thread(target=self._pipeline,
                         args=(self.z1.path, self.z2.path, output,
                               self.dpi_var.get(), overwrite, step),
                         daemon=True).start()

    # ── Pipeline (runs in background thread) ─────────────────────────────────
    def _pipeline(self, img1_path, img2_path, output, dpi_str, overwrite, step=None):
        try:
            info = pipeline.run_pipeline(img1_path, img2_path, output, dpi=dpi_str,
                                         vertical_offset=step, overwrite=overwrite,
                                         log=self._log)
            steps = (f"step: scan 1 {info['vertical_offset']:+d}px, "
                     f"scan 2 {info['vertical_offset_scan2']:+d}px")
            seam = info.get("seam_check")
            if seam:
                steps += f"  —  seam within {seam['worst']:.1f}px"
            name = os.path.basename(info["output"])
            if info["warnings"]:
                self._set_status(f"Done with warnings  ⚠  {name}  —  {steps}",
                                 done=True, path=info["output"], warnings=info["warnings"])
            else:
                self._set_status(f"Done  ✓  {name}  —  {steps}", done=True, path=info["output"])
        except Exception as exc:
            self._set_status(f"Error: {exc}", error=True)

    def _log(self, msg):
        self._set_status(msg.strip())

    def _set_status(self, msg, done=False, error=False, path=None, warnings=None):
        def _update():
            self.status_var.set(msg)
            if done or error:
                self.bar.stop()
                self.bar["value"] = 0
                self.run_btn.config(state="normal")
            if done and path:
                self.out_var.set(path)              # the file actually written (may have gained .png)
                if warnings:
                    # Each pipeline line replaces the status text, so warnings would
                    # otherwise be gone by the time the run finishes.
                    messagebox.showwarning(
                        "Finished with warnings",
                        "\n\n".join(f"• {w}" for w in warnings) + f"\n\nSaved to:\n{path}")
                if messagebox.askyesno("Done!", f"Saved to:\n{path}\n\nReveal in Finder?"):
                    subprocess.run(["open", "-R", path])
        self.after(0, _update)


if __name__ == "__main__":
    App().mainloop()
