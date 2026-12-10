# scanner_app — remove a fixed-column scanner artifact

Some flatbed scanners leave a thin, strongly coloured vertical line at a fixed
pixel column of every scan (here: a blue line from an Epson unit, ~25px wide at
600dpi, ~43px at 1200dpi). This tool removes it losslessly by combining two
scans of the same page.

## How to scan

1. Scan the page as usual (**scan 1**).
2. Slide the page sideways by a small amount — more than the line width plus the
   40px blend margin, a quarter inch is plenty — without rotating it, and scan
   again (**scan 2**). Same DPI, same scan area.
3. Stitch. Scan 1 is the base; the columns under its artifact are replaced by
   the same content from scan 2, where the line fell somewhere else.

Keep the page square to the bed. The old flip-the-page-180° method still works
with `--rotate-deg 180`, but the sideways shift keeps lighting and geometry
identical between the two scans and aligns far better.

Save as TIFF (24-bit colour) if your scanner software offers it: a JPEG has
already discarded fine detail and half the colour resolution before the stitch
sees it, and a lossless output can't bring that back. JPEG, TIFF and PNG scans
are all accepted; 48-bit TIFFs are read as 8 bits per channel.

## Install

```bash
pip install -r requirements.txt
```

With Homebrew Python on macOS, Tk is a separate package: `brew install python-tk@3.14`
(match your Python version). Only the GUI needs it.

## Calibrate once per DPI

The artifact column is a hardware constant for a given DPI, so it is detected
once and saved, never re-detected during normal use (blue artwork could fool
the detector). Use a scan of a mostly blank page:

```bash
python3 stitch_remove_scanline.py blank.jpg --calibrate --dpi 600
```

This stores the line columns, the scan's pixel width, and a default vertical
offset (see below) in `scanner_config.json` next to the script, under
`dpi_600`. Repeat for each DPI you scan at. The config is part of the repo on
purpose — it *is* the scanner's calibration.

## Use

Command line:

```bash
python3 stitch_remove_scanline.py scan1.jpg scan2.jpg -o result.png
```

GUI (drag-and-drop):

```bash
python3 scanner_ui.py
```

Drop the two scans, check the DPI it picked up from the file (JFIF or EXIF in a
JPEG, the resolution tag in a TIFF or PNG), click Run. The
output name defaults to `<scan1>_stitched.png` next to scan 1 (`_2`, `_3`, ...
if that is taken). **Step** is the vertical sensor step: leave it on Auto to
measure it for each scan, or type a whole number of pixels (e.g. `+7`) to force
it for both scans, like `--vertical-offset`. After a run with a forced step,
dropping a new scan sets it back to Auto.

An existing file is never replaced silently: the app asks **Keep Both** (save
the new stitch as `name_2.png`) or **Replace**; the command line keeps the old
file and saves as `name_2.png` unless you pass `--overwrite`.

Output is PNG by default — lossless, so the stitch adds no compression
artifacts on top of the scanner's JPEG. The scan's DPI is stored in the file
(PNG, TIFF or JPEG), so Photoshop, Preview and print dialogs show the page's
real size instead of assuming 72dpi.

| Flag | Default | Description |
|---|---|---|
| `-o, --output` | `stitched_result.png` | Output file: `.png` (lossless), `.tif` or `.jpg`. A name without an extension gets `.png`; a folder gets `<scan1>_stitched.png` inside it. Checked before the stitch runs |
| `--dpi N` | from file header | Which calibration profile to use. An explicit value wins over a wrong header (edited files often say 72dpi); the scan's pixel width must match the profile either way |
| `--rotate-deg {0,180}` | `0` | `180` for the legacy flip-the-page method |
| `--feather N` | `40` | Blend ramp width in px on each side of the patch |
| `--vertical-offset N` | measured | Force the vertical sensor-step correction for both scans instead of measuring it (`0` = none); the horizontal step is still measured, and the seam check still reports the result |
| `--calibrate` | | Detect the line on `scan1` and save the profile for this DPI, then exit |
| `--force` | | With `--calibrate`: accept a detected line far from the saved one |
| `--debug` | | Save `debug_01…05_{full,seam}.jpg` next to the output, one per pipeline step |
| `--overwrite` | | Replace the output file if it exists (default: keep it, save as `name_2.png`) |

## What it does

1. **Sensor step.** The scanner's left and right sensor halves are out of
   register at the artifact column: everything to the right sits a few rows
   lower (or higher), and about a pixel further right (or left). Neither is a
   constant — vertically +4 to +8px at 600dpi and -10 to +12px at 1200dpi so
   far, horizontally +0.6 to +1.4px at 600dpi and -4.8 to +2.7px at 1200dpi,
   varying from scan to scan — so every scan is measured and corrected by
   moving the right side by whole rows and columns (no resampling). The first
   vertical estimate comes from each scan alone (or the profile default), the
   first horizontal one is 0. The real measurement comes after alignment,
   where the two scans overlap: next to each artifact line, the same paper is
   seen through one scan's left half and the other's right half, so comparing
   column bands across a line gives that scan's step directly — pencil grain
   is enough detail, and page tilt cancels out. If the whole-pixel steps
   change, both scans are corrected and aligned again (at most three passes).
   Only when neither scan has detail near the line is the profile default
   used, with a warning. (A step to the left widens the patched band by that
   many columns.)
2. **Alignment.** Scan 2 is warped onto scan 1 with an ORB + RANSAC homography,
   then moved by a sub-pixel amount (up/down and left/right) so the patch sits
   evenly across both blend zones (the whole-page fit can be ~0.3px off at
   the seam; scan 1 keeps whole-pixel corrections only, so its two halves can
   still differ by up to half a pixel each way, which the patch splits).
   The known column of scan 2's own artifact is pushed through that homography
   to make sure it landed clear of the patch; on top of scan 1's line it is an
   error (the patch would copy the artifact back in), inside the blend margin a
   warning.
3. **Tone match.** The patch's per-channel mean/contrast is matched to the
   columns either side of the line.
4. **Feather blend.** The patch replaces the artifact columns with a linear
   alpha ramp over `--feather` px on each side.
5. **Seam check.** How far the patch sits from scan 1 in each blend zone
   (both directions combined) is measured on the finished stitch and
   reported (typically under 0.3px at 600dpi); over 1px (at 600dpi) is a
   warning that the seam may look soft.

The pipeline is deterministic, so a saved output is a valid regression
baseline (`cmp`).

## Limitations

- Needs two scans of the same page; nothing is invented or inpainted.
- The artifact must be a vertical band of strongly blue pixels for
  calibration to find it (`detect_blue_line`); a different colour is a few
  lines to change.
- Rotations of 90°/270° are not supported: scan 2's artifact would become a
  horizontal band no column patch can avoid.
- A page that is blank right next to the line can't be measured; the
  profile default step is used then (and there is little to misalign).
- A bound book's page flexes when moved: the seam check may then show a
  residual that varies down the page.
- On some days a scan measures 0.15-0.3px lower as scan 2 than as scan 1,
  as if the sensor halves differed by slightly more than a shift (a tiny
  scale or angle). The seam is not affected: scan 1's step and the patch
  position are measured beside scan 1's line.
- Memory: about 2.8 GB peak for a 1200dpi letter-size pair (143 MP), 0.7 GB at 600dpi.

## License

MIT — see [LICENSE](LICENSE).
