#!/usr/bin/env python3
"""
stitch_remove_scanline.py

Removes a fixed-column scanner sensor artifact (a thin vertical blue line) by
stitching two scans of the same page taken with a small horizontal shift, so
the columns lost to the artifact in scan 1 are clean in scan 2.

Pipeline (see run_pipeline):
  1. Correct each scan for the vertical step between the scanner's left and
     right sensor halves, by shifting everything right of the artifact column
     by whole rows. The step is not a constant (+4..+8px at 600dpi, -10..+12px
     at 1200dpi so far), so it is measured for every scan: first from the scan
     alone, then — after step 2 — where the two scans overlap
     (measure_seam), re-correcting and re-aligning until the whole-pixel
     steps settle.
  2. Align scan 2 onto scan 1 (ORB features + RANSAC homography), then nudge
     scan 2 by a sub-pixel amount so the patch sits evenly across both blend
     zones (seam_shift).
  3. Match the patch's brightness/contrast to the surrounding columns.
  4. Feather-blend the patch over the artifact columns, and report how far the
     patch sits from scan 1 in each blend zone (the seam check).

The artifact column is a hardware constant for a given DPI: calibrate once per
DPI (--calibrate) and it is stored in scanner_config.json next to this script.
The profile also stores a default vertical offset, used only when neither scan
has enough detail near the line to measure.

Usage:
    # One-time per DPI: detect the line (use a scan of a mostly blank page)
    python3 stitch_remove_scanline.py blank.jpg --calibrate --dpi 600
    # optionally set the fallback vertical offset by hand
    python3 stitch_remove_scanline.py blank.jpg --calibrate --dpi 600 --vertical-offset 5

    # Normal use (DPI is read from the file header — JPEG, TIFF or PNG — or pass --dpi)
    python3 stitch_remove_scanline.py scan1.jpg scan2.jpg -o result.png

    Optional flags:
      --dpi N                       DPI profile to use (default: read from the file
                                    header; an explicit value wins over a wrong header)
      --rotate-deg {0,180}          180 for the legacy flip-the-page method (default 0)
      --feather N                   blend-feather width in px (default 40)
      --vertical-offset N           force this vertical offset (px) for both scans
                                    instead of measuring it (0 = no correction);
                                    the seam check still reports the result
      --calibrate                   detect line + save config for this DPI, then exit
      --force                       with --calibrate: accept a detected line far from
                                    the saved one (scanner or scan area changed)
      --debug                       save per-step debug images next to the output
      --overwrite                   replace the output file if it exists (default:
                                    keep it and save as name_2.png, name_3.png, ...)
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
import zlib
import cv2
import numpy as np

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scanner_config.json")


class PipelineError(RuntimeError):
    """Raised for any user-facing failure (bad input, missing calibration, ...)."""


# ── I/O and config ────────────────────────────────────────────────────────────

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise PipelineError(f"could not read image: {path}")
    return img


def read_header_dpi(path):
    """The DPI stored in the file's header as an int, or None if there is none.

    JPEG: the JFIF density (what Epson Scan 2 writes), else the EXIF resolution.
    TIFF and PNG: their resolution tags. Only the header is parsed, never the
    pixels. Pillow's format classes are used directly because Image.open()
    refuses files over ~179 megapixels (a 1600dpi letter scan) before reading
    anything."""
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
        if magic[:3] == b"\xff\xd8\xff":
            from PIL.JpegImagePlugin import JpegImageFile as Format
        elif magic[:4] in (b"II*\x00", b"MM\x00*"):
            from PIL.TiffImagePlugin import TiffImageFile as Format
        elif magic == b"\x89PNG\r\n\x1a\n":
            from PIL.PngImagePlugin import PngImageFile as Format
        else:
            return None
        with Format(path) as im:
            dpi = im.info.get("dpi")
        if dpi and dpi[0] >= 10:          # a TIFF without the tag reports 1dpi
            return int(round(float(dpi[0])))
    except Exception:
        pass
    return None


def load_config(path=CONFIG_PATH):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_config(cfg, path=CONFIG_PATH, log=print):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
    log(f"  Saved to {path}")


def dpi_key(dpi):
    return f"dpi_{dpi}"


def resolve_dpi(dpi, image_path, log=print):
    """Return the DPI profile name to use: the explicit value, else the file's header."""
    if dpi:
        return str(dpi)
    found = read_header_dpi(image_path)
    if found:
        log(f"  DPI from file header: {found}")
        return str(found)
    raise PipelineError(
        f"could not read the DPI from {os.path.basename(image_path)}'s header; pass --dpi N")


def check_dpi_matches(image_path, img, dpi, profile, log=print, strict_width=True):
    """Make sure `img` really is a `dpi` scan before its columns are trusted.

    The pixel width is the hard check: a 1200dpi scan run through the 600dpi
    line position would patch the wrong columns and leave the real line intact.
    The header DPI is only a hint — edited or re-saved files often carry 72dpi —
    so a mismatch is logged, and is fatal only when there is no width to check.
    calibrate() passes strict_width=False since it is what establishes the width."""
    name = os.path.basename(image_path)
    hdr = read_header_dpi(image_path)
    expected = profile.get("image_width")
    if hdr and str(hdr) != str(dpi):
        if strict_width and not expected:
            raise PipelineError(
                f"{name} header says {hdr}dpi but the {dpi}dpi profile was selected, and the "
                f"profile has no image_width to check instead — re-run --calibrate --dpi {dpi}")
        log(f"  note: {name} header says {hdr}dpi; going by the {dpi}dpi profile's pixel width")
    if strict_width and expected and img.shape[1] != expected:
        raise PipelineError(
            f"{name} is {img.shape[1]}px wide but the {dpi}dpi profile expects "
            f"{expected}px — wrong DPI selected?")


def resolve_output_path(output, image1, log=print):
    """Turn the requested output into a path OpenCV can write, or fail now instead
    of after the whole stitch has run. OpenCV picks the file format from the
    extension and raises when there is none or it has no writer for it.

    ~ is expanded and surrounding spaces dropped; a folder gets
    '<scan 1 name>_stitched.png' inside it; a name without an extension gets .png."""
    out = os.path.expanduser(str(output).strip())
    if not out:
        raise PipelineError("no output file given")
    if os.path.isdir(out) or out.endswith(os.sep):
        name = os.path.splitext(os.path.basename(image1))[0] + "_stitched.png"
        out = os.path.join(out, name)
        log(f"  output is a folder — saving as {name} inside it")
    elif os.path.splitext(out)[1] in ("", "."):
        out = out.rstrip(".") + ".png"
        log(f"  output had no file extension — saving as {os.path.basename(out)}")
    if not cv2.haveImageWriter(out):
        raise PipelineError(
            f"can't save {os.path.splitext(out)[1]} files — end the output name in .png "
            "(lossless, recommended), .tif or .jpg")
    folder = os.path.dirname(os.path.abspath(out))
    if not os.path.isdir(folder):
        raise PipelineError(f"the output folder does not exist: {folder}")
    return out


def next_free_path(path):
    """`path` if nothing is there yet, else the first free 'name_2.ext',
    'name_3.ext', ... — continuing an existing '_N' series instead of nesting it."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    m = re.fullmatch(r"(.*)_(\d{1,3})", root)
    base, n = (m.group(1), int(m.group(2))) if m else (root, 1)
    while True:
        n += 1
        candidate = f"{base}_{n}{ext}"
        if not os.path.exists(candidate):
            return candidate


def _png_phys_chunk(dpi):
    """A PNG pHYs chunk recording `dpi` (PNG stores pixels per metre)."""
    ppm = int(round(dpi / 0.0254))
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    return struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _png_copy_with_dpi(src, dst, dpi):
    """Copy PNG `src` to `dst`, adding a pHYs chunk before the image data unless
    the encoder wrote one. Streamed: a 1200dpi PNG is ~170MB."""
    with open(src, "rb") as f, open(dst, "wb") as g:
        head = f.read(8 + 25)                        # signature + IHDR
        if head[12:16] != b"IHDR":
            raise OSError(f"unexpected PNG layout in {src}")
        g.write(head)
        have_phys = False
        while True:                                  # ancillary chunks before IDAT
            hdr = f.read(8)
            n, kind = struct.unpack(">I4s", hdr)
            if kind == b"IDAT":
                break
            have_phys |= kind == b"pHYs"
            g.write(hdr + f.read(n + 4))
        if not have_phys:
            g.write(_png_phys_chunk(dpi))
        g.write(hdr)
        shutil.copyfileobj(f, g, 1 << 20)


def _jpeg_set_dpi(path, dpi):
    """Set the JFIF density of the JPEG at `path` in place."""
    with open(path, "r+b") as f:
        head = f.read(18)
        if head[6:11] == b"JFIF\x00" and dpi <= 0xFFFF:
            f.seek(13)
            f.write(bytes([1]) + struct.pack(">HH", dpi, dpi))   # dots per inch


def write_image(path, img, dpi=None):
    """Save img to path (format from the extension) with its DPI recorded, so
    other apps show the real print size instead of assuming 72dpi — OpenCV
    stores no resolution in PNG or JPEG.

    OpenCV streams the file to a temporary name (encoding in memory would cost
    another ~0.5GB at 1200dpi); the DPI is then added and the file renamed into
    place, so a failed save never leaves a half-written file where an existing
    one was."""
    root, ext = os.path.splitext(path)
    kind = ext.lower()
    params = []
    if dpi and kind in (".tif", ".tiff"):
        params = [cv2.IMWRITE_TIFF_RESUNIT, 2,
                  cv2.IMWRITE_TIFF_XDPI, int(dpi), cv2.IMWRITE_TIFF_YDPI, int(dpi)]
    tmp = f"{root}.partial-{os.getpid()}{ext}"       # imwrite picks the format by extension
    tmp2 = f"{root}.partial-{os.getpid()}-dpi{ext}"
    try:
        try:
            ok = cv2.imwrite(tmp, img, params)
        except cv2.error as e:                      # never show a raw OpenCV trace
            raise PipelineError(f"could not save {path}: {getattr(e, 'err', None) or e}") from e
        if not ok:
            raise OSError("the encoder could not write the file")
        if dpi and kind == ".png":
            _png_copy_with_dpi(tmp, tmp2, int(dpi))
            os.replace(tmp2, path)
        else:
            if dpi and kind in (".jpg", ".jpeg"):
                _jpeg_set_dpi(tmp, int(dpi))
            os.replace(tmp, path)
    except OSError as e:
        raise PipelineError(f"could not write {path} ({getattr(e, 'strerror', None) or e}) — is "
                            "the disk full, or the folder read-only?") from e
    finally:
        for t in (tmp, tmp2):
            if os.path.exists(t):
                try:
                    os.remove(t)
                except OSError:
                    pass


LINE_MIN_OVERLAP = 0.5   # a re-detected line must overlap the saved one by at least this fraction


# ── Detection and calibration measurements ────────────────────────────────────

def detect_blue_line(img, min_strength=500, max_width=500):
    """
    Looks for a thin vertical blue artifact line. max_width guards against
    picking up large blue regions (e.g. scanner head visible at top of frame).
    Returns (x_start, x_end) inclusive, or None.
    """
    h, w = img.shape[:2]
    scan_region = img[int(h * 0.10):, :]

    b, g, r = cv2.split(scan_region.astype(np.int16))
    blueness = np.clip(b - np.maximum(r, g), 0, None)
    col_score = blueness.sum(axis=0).astype(np.float64)

    kernel = np.ones(5) / 5.0
    smoothed = np.convolve(col_score, kernel, mode="same")

    peak_col = int(np.argmax(smoothed))
    peak_val = smoothed[peak_col]
    background = np.median(smoothed)

    if peak_val < min_strength or peak_val < background * 8:
        return None

    threshold = background + (peak_val - background) * 0.12
    x_start = peak_col
    while x_start > 0 and smoothed[x_start - 1] > threshold:
        x_start -= 1
    x_end = peak_col
    while x_end < len(smoothed) - 1 and smoothed[x_end + 1] > threshold:
        x_end += 1

    if (x_end - x_start + 1) > max_width:
        return None

    return (x_start, x_end)


OFFSET_CONFIDENCE = 0.05   # measure_vertical_offset() confidence needed to trust a measurement


def _profile_shift(a, b, max_shift):
    """Rows by which 1-D gradient profile b sits lower than a (sub-pixel), plus the
    normalised-correlation peak and the best score away from that peak."""
    n = len(a)
    scores = np.empty(2 * max_shift + 1)
    for k, s in enumerate(range(-max_shift, max_shift + 1)):
        aa, bb = (a[:n - s], b[s:]) if s >= 0 else (a[-s:], b[:n + s])
        aa = aa - aa.mean()
        bb = bb - bb.mean()
        scores[k] = (aa * bb).sum() / (np.sqrt((aa * aa).sum() * (bb * bb).sum()) + 1e-9)
    i = int(np.argmax(scores))
    s = float(i - max_shift)
    if 0 < i < len(scores) - 1:                       # parabolic sub-pixel refinement
        y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            s += float(np.clip((y0 - y2) / (2 * den), -0.5, 0.5))
    runner = scores[np.abs(np.arange(len(scores)) - i) > 2].max()
    return s, float(scores[i]), float(runner)


def measure_vertical_offset(img, x_start, x_end, max_shift=40):
    """
    Measure, for THIS scan, how many rows the content right of the artifact line
    sits lower than the content left of it (the scanner's inter-sensor step).
    It is not a constant: at 1200dpi it varies from scan to scan.

    Each side is collapsed to a 1-D "horizontal-edge" profile (column-averaged
    intensity, differentiated along y) and the two are cross-correlated over
    ±max_shift rows. Page skew would masquerade as a step, so the same shift is
    measured between two strips on the *same* side (skew only) and subtracted.

    Returns (offset_px, confidence). confidence is the weakest correlation-peak
    margin of the three measurements; >= OFFSET_CONFIDENCE is trustworthy. Below
    it the scan has too little horizontal detail near the line — or too much that
    repeats (ruled paper, or a coarse halftone with a period under ~80 rows gives
    several equal peaks) — and the profile default is used instead.
    """
    h, w = img.shape[:2]
    lw = x_end - x_start + 1
    gap, strip = lw, 2 * lw                  # skip the colour fringe, then average 2 line-widths
    D = lw + 2 * gap + strip                 # centre-to-centre distance of the across-line pair
    x0 = x_start - gap - strip - D
    x1 = x_end + 1 + gap + D + strip
    if x0 < 0 or x1 > w:
        return 0, 0.0
    band = cv2.cvtColor(img[int(h * 0.10):, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)

    def prof(x):                                     # x in image coordinates
        return np.diff(band[:, x - x0: x - x0 + strip].mean(axis=1))

    l_in, r_in = prof(x_start - gap - strip), prof(x_end + 1 + gap)
    l_out, r_out = prof(x_start - gap - strip - D), prof(x_end + 1 + gap + D)
    across = _profile_shift(l_in, r_in, max_shift)   # step + skew
    left = _profile_shift(l_out, l_in, max_shift)    # skew only
    right = _profile_shift(r_in, r_out, max_shift)   # skew only

    step = across[0] - (left[0] + right[0]) / 2
    conf = min(peak - runner for _, peak, runner in (across, left, right))
    if any(abs(s) >= max_shift for s, _, _ in (across, left, right)):
        conf = 0.0                                   # hit the search boundary: not a real peak
    return int(round(step)), conf


def resolve_vertical_offset(img, forced, profile, x_start, x_end, label, log=print):
    """Offset to correct `img` with: the forced value if given, else this scan's
    measurement if confident, else the profile's saved default."""
    if forced is not None:
        log(f"  {label}: vertical offset forced to {forced:+d}px")
        return forced
    measured, conf = measure_vertical_offset(img, x_start, x_end)
    if conf >= OFFSET_CONFIDENCE:
        log(f"  {label}: measured vertical offset {measured:+d}px (confidence {conf:.2f})")
        return measured
    default = profile.get("vertical_offset", 0)
    log(f"  WARNING: {label}: could not measure the vertical offset reliably (confidence "
        f"{conf:.2f}; too little or too repetitive horizontal detail near the line) — "
        f"using the profile default {default:+d}px")
    return default


# ── Step measurement where the two scans overlap, and the seam check ────────────
# Near the seam, scan 1 and the aligned scan 2 show the same paper, in places
# through different sensor halves. Comparing column bands that differ in one
# scan's half gives that scan's step directly: pencil grain is enough, page
# tilt cancels (both scans see the same page), and the same numbers say how
# well the patch sits in the blend zones. Sizes are for 600dpi and scale with DPI.

SEAM_WINDOW_ROWS = 600     # rows per measurement window (one inch)
SEAM_LINE_MARGIN = 8       # columns skipped beside an artifact line (colour fringe, JPEG ringing)
SEAM_BAND_WIDTH = 40       # columns per measuring band
SEAM_SEARCH = 16           # largest step error searched for, in rows
SEAM_MIN_TEXTURE = 1.0     # band-passed grain a window needs (blank paper measures ~0.2)
SEAM_MIN_PEAK = 0.4        # normalised correlation a window needs ...
SEAM_MIN_MARGIN = 0.05     # ... and its lead over the runner-up shift
SEAM_MAX_SPREAD = 0.5      # windows must agree this closely (median absolute deviation)
SEAM_MIN_WINDOWS = 3       # windows needed for a measurement
SEAM_WARN = 1.0            # blend-zone mismatch worth a warning
STEP_PASSES = 3            # most correct-align-measure passes per stitch


def _seam_bandpass(gray, k):
    """Vertical detail at pencil-grain scale. Anything constant down a column
    (an artifact line and its fringe) and slow shading drop out."""
    g = gray.astype(np.float32)
    fine = cv2.GaussianBlur(g, (0, 0), sigmaX=k, sigmaY=k)
    cv2.GaussianBlur(g, (0, 0), dst=g, sigmaX=k, sigmaY=4 * k)     # coarse, in place
    return np.subtract(fine, g, out=fine)


def _strip_shift(a, b, search):
    """Rows by which strip b sits lower than strip a (sub-pixel), the normalised
    correlation there and its lead over the best shift >2 rows away; None if
    the best shift is at the edge of the search. b has `search` extra rows
    above and below a."""
    h = a.shape[0]
    a = a - a.mean(axis=0)
    na = np.sqrt((a * a).sum())
    scores = np.empty(2 * search + 1)
    for i in range(2 * search + 1):
        bb = b[i:i + h]
        bb = bb - bb.mean(axis=0)
        scores[i] = (a * bb).sum() / (na * np.sqrt((bb * bb).sum()) + 1e-9)
    i = int(np.argmax(scores))
    if i in (0, 2 * search):
        return None
    y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
    den = y0 - 2 * y1 + y2
    d = i - search + (float(np.clip((y0 - y2) / (2 * den), -0.5, 0.5)) if den else 0.0)
    runner = scores[np.abs(np.arange(2 * search + 1) - i) > 2].max()
    return d, float(y1), float(y1 - runner)


def _robust(values, scale):
    """Median of per-window values, or None if too few windows or they disagree."""
    if len(values) < SEAM_MIN_WINDOWS:
        return None
    v = np.asarray(values)
    med = float(np.median(v))
    spread = float(np.median(np.abs(v - med)))
    if spread > SEAM_MAX_SPREAD * scale:
        return None
    return {"value": med, "n": len(v), "spread": spread}


def measure_seam(base, warped, line1, line2, H, scale=1.0):
    """
    Measure, one inch of rows at a time, how many rows aligned scan 2 (`warped`)
    sits below scan 1 (`base`) in three column bands: the two blend zones either
    side of scan 1's line, and a band beyond scan 2's own line (`line2`, in scan
    2's frame, mapped through H) on the far side.

    Adjacent bands are separated by one artifact line, so they see the page
    through the same sensor halves except for that one scan's: their difference
    is that scan's remaining step, while the alignment's own error (common to
    both) cancels. Crossing scan 1's line left to right, the difference is
    -e1; crossing scan 2's, +e2 — also after a 180-degree flip, where the
    stepped side and the step's sign both reverse.

    Returns {"e1", "e2", "zone_left", "zone_right"}, each {"value", "n",
    "spread"} or None when too few windows had detail. e1/e2 are what is still
    left after the correction already applied: true step = applied + e. The
    zones are how far scan 2 sits below scan 1 in each blend zone, as stitched.
    """
    h, w = base.shape[:2]
    a0, a1 = line1
    m = int(round(SEAM_LINE_MARGIN * scale))
    bw = int(round(SEAM_BAND_WIDTH * scale))
    search = int(round(SEAM_SEARCH * scale))
    rows = int(round(SEAM_WINDOW_ROWS * scale))
    min_band = max(4, int(round(8 * scale)))

    # Scan 2's line, sampled down its length and mapped into scan 1's frame
    ys = np.arange(0, h, 20, dtype=np.float64)
    pts = np.array([[x, y] for x in (line2[0] - 0.5, line2[1] + 0.5) for y in ys])
    mapped = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H)[:, 0, :]
    c0 = max(0, min(a0, int(np.floor(mapped[:, 0].min()))) - bw - 2 * m - 4)
    c1 = min(w, max(a1, int(np.ceil(mapped[:, 0].max()))) + bw + 2 * m + 5)
    g1 = _seam_bandpass(cv2.cvtColor(base[:, c0:c1], cv2.COLOR_BGR2GRAY), scale)
    g2 = _seam_bandpass(cv2.cvtColor(warped[:, c0:c1], cv2.COLOR_BGR2GRAY), scale)

    def band_dy(x0, x1, y0):
        if x1 - x0 < min_band or x0 < c0 or x1 > c1:
            return None
        sa = g1[y0:y0 + rows, x0 - c0:x1 - c0]
        sb = g2[y0 - search:y0 + rows + search, x0 - c0:x1 - c0]
        if min(sa.std(), sb[search:search + rows].std()) < SEAM_MIN_TEXTURE:
            return None
        r = _strip_shift(sa, sb, search)
        if r is None or r[1] < SEAM_MIN_PEAK or r[2] < SEAM_MIN_MARGIN:
            return None
        return r[0]

    e1s, e2s, zls, zrs = [], [], [], []
    for y0 in range(search, h - search - rows + 1, rows // 2):
        near = (mapped[:, 1] >= y0 - 20) & (mapped[:, 1] <= y0 + rows + 20)
        if not near.any():
            continue
        b0, b1 = int(np.floor(mapped[near, 0].min())), int(np.ceil(mapped[near, 0].max()))
        if b1 < a0:                    # scan 2's line left of scan 1's: far | zl | zr
            far = band_dy(b0 - m - bw, b0 - m, y0)
            zl = band_dy(max(b1 + 1 + m, a0 - bw), a0 - m, y0)
            zr = band_dy(a1 + 1 + m, a1 + 1 + bw, y0)
            if far is not None and zl is not None:
                e2s.append(zl - far)
        elif b0 > a1:                  # right of it: zl | zr | far
            zl = band_dy(a0 - bw, a0 - m, y0)
            zr = band_dy(a1 + 1 + m, min(b0 - m, a1 + 1 + bw), y0)
            far = band_dy(b1 + 1 + m, b1 + 1 + m + bw, y0)
            if zr is not None and far is not None:
                e2s.append(far - zr)
        else:                          # lines overlap here: nothing to compare
            continue
        if zl is not None and zr is not None:
            e1s.append(zl - zr)
        if zl is not None:
            zls.append(zl)
        if zr is not None:
            zrs.append(zr)

    return {"e1": _robust(e1s, scale), "e2": _robust(e2s, scale),
            "zone_left": _robust(zls, scale), "zone_right": _robust(zrs, scale)}


def seam_shift(meas, scale=1.0):
    """Rows to move aligned scan 2 up (negative: down) so its remaining offset is
    split evenly between the two blend zones. The patch is one rigid piece of
    scan 2, while scan 1's halves can still differ by its sub-pixel step
    residual, so the patch can meet both halves only halfway. Returns 0 when
    nothing was measured, or when the offset is too large to be an alignment
    nudge (then the seam check reports it)."""
    zones = [meas[z]["value"] for z in ("zone_left", "zone_right") if meas[z]]
    if not zones:
        return 0.0
    shift = (min(zones) + max(zones)) / 2
    return shift if 0.05 <= abs(shift) <= 3 * scale else 0.0


def _seam_worst(meas):
    zones = [abs(meas[z]["value"]) for z in ("zone_left", "zone_right") if meas[z]]
    return max(zones) if zones else None


def initial_step(img, profile, x_start, x_end, label, log=print):
    """First estimate of one scan's step, before the two scans are compared:
    its own measurement if confident, else the profile default. Returns
    (offset, source) where source is "single-scan" or "profile default"."""
    measured, conf = measure_vertical_offset(img, x_start, x_end)
    if conf >= OFFSET_CONFIDENCE:
        log(f"  {label}: {measured:+d}px from this scan alone (confidence {conf:.2f})")
        return measured, "single-scan"
    default = profile.get("vertical_offset", 0)
    log(f"  {label}: too little detail to measure from this scan alone (confidence "
        f"{conf:.2f}) — starting from the profile default {default:+d}px")
    return default, "profile default"


def _dpi_scale(dpi):
    """Pixel sizes in this file are for 600dpi; this scales them to `dpi`."""
    try:
        return max(0.25, float(dpi) / 600.0)
    except (TypeError, ValueError):
        return 1.0


# ── Pipeline stages ───────────────────────────────────────────────────────────

def apply_vertical_offset(img, x_split, offset):
    """
    Corrects the scanner's inter-sensor vertical offset by shifting everything
    to the right of x_split up (offset > 0) or down (offset < 0) by |offset| px.
    """
    if offset == 0:
        return img

    h = img.shape[0]
    result = img.copy()                      # reads come from img, so no aliasing
    if offset > 0:                           # right side sits too low: move it up
        result[:h - offset, x_split:] = img[offset:, x_split:]
        result[h - offset:, x_split:] = img[-1:, x_split:]
    else:                                    # right side sits too high: move it down
        o = -offset
        result[o:, x_split:] = img[:h - o, x_split:]
        result[:o, x_split:] = img[:1, x_split:]
    return result


def align_to_base(base_img, moving_img, min_matches=15, log=print):
    """Warp moving_img onto base_img's frame (ORB + RANSAC homography, with a
    phase-correlation translation fallback). Returns (warped, H) where H is the
    3x3 matrix mapping moving_img coordinates to base_img coordinates."""
    h, w = base_img.shape[:2]
    gray_base = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
    gray_moving = cv2.cvtColor(moving_img, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=8000)
    kp1, des1 = orb.detectAndCompute(gray_base, None)
    kp2, des2 = orb.detectAndCompute(gray_moving, None)

    if des1 is not None and des2 is not None and len(kp1) > min_matches and len(kp2) > min_matches:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
        good = matches[: max(min_matches, int(len(matches) * 0.25))]

        if len(good) >= min_matches:
            pts_base = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_moving = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(pts_moving, pts_base, cv2.RANSAC, 5.0)

            if H is not None:
                inliers = int(mask.sum()) if mask is not None else 0
                log(f"  homography alignment: {inliers}/{len(good)} inlier matches")
                return cv2.warpPerspective(moving_img, H, (w, h)), H

    log("  WARNING: feature-based alignment failed, falling back to translation-only")
    shift, response = cv2.phaseCorrelate(
        gray_base.astype(np.float32), gray_moving.astype(np.float32)
    )
    log(f"  translation fallback: shift={shift}, confidence={response:.2f}")
    # phaseCorrelate reports how far `moving` is displaced from `base`; the warp
    # that brings it back is the negative shift.
    M = np.array([[1, 0, -shift[0]], [0, 1, -shift[1]]], dtype=np.float32)
    H = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    return cv2.warpAffine(moving_img, M, (w, h)), H


def warped_line_columns(H, x_start, x_end, height):
    """Column range scan 2's artifact line occupies after warping by H, sampled
    down the full height since H may carry a slight rotation."""
    ys = np.linspace(0, height - 1, 25)
    pts = np.array([[x, y] for x in (x_start, x_end) for y in ys], dtype=np.float64)
    xs = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H)[:, 0, 0]
    return int(np.floor(xs.min())), int(np.ceil(xs.max()))


def match_local_tone(base, patch, x_start, x_end, context_width=60):
    """Adjust the patch columns' mean/std per channel to match the columns of
    base immediately either side of the artifact."""
    h, w = base.shape[:2]
    left = max(0, x_start - context_width)
    right = min(w, x_end + 1 + context_width)

    ref_cols = np.concatenate([
        base[:, left:x_start].reshape(-1, 3),
        base[:, x_end + 1:right].reshape(-1, 3)
    ], axis=0).astype(np.float32)

    patch_cols = patch[:, x_start:x_end + 1].reshape(-1, 3).astype(np.float32)

    # Only the artifact columns change, so only they are taken to float.
    roi = patch[:, x_start:x_end + 1].astype(np.float32)
    for c in range(3):
        ref_mean, ref_std = ref_cols[:, c].mean(), ref_cols[:, c].std() + 1e-6
        src_mean, src_std = patch_cols[:, c].mean(), patch_cols[:, c].std() + 1e-6
        scale = ref_std / src_std
        shift_val = ref_mean - src_mean * scale
        roi[:, :, c] = patch[:, x_start:x_end + 1, c].astype(np.float32) * scale + shift_val

    out = patch.copy()
    out[:, x_start:x_end + 1] = np.clip(roi, 0, 255).astype(np.uint8)
    return out


def feather_patch(base, patch, x_start, x_end, feather=40):
    """Replace columns [x_start, x_end] of base with patch, ramping alpha over
    `feather` px on each side so there is no hard seam."""
    h, w = base.shape[:2]
    fx_start = max(0, x_start - feather)
    fx_end = min(w - 1, x_end + feather)

    def alpha_at(x):
        if x < x_start:
            return (x - fx_start) / max(1, (x_start - fx_start))
        if x > x_end:
            return 1 - (x - x_end) / max(1, (fx_end - x_end))
        return 1.0

    # Only the feather window [fx_start, fx_end] changes, so only it is taken to
    # float (the full image would be ~1.7 GB per copy at 1200dpi).
    alpha = np.array([alpha_at(x) for x in range(fx_start, fx_end + 1)])
    a = alpha.astype(np.float32)[None, :, None]
    b = (1 - alpha).astype(np.float32)[None, :, None]
    base_f = base[:, fx_start:fx_end + 1].astype(np.float32)
    patch_f = patch[:, fx_start:fx_end + 1].astype(np.float32)
    blended = b * base_f + a * patch_f

    out = base.copy()
    out[:, fx_start:fx_end + 1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def save_debug_steps(out_dir, x_start, x_end, steps, log=print):
    """Save a full annotated image and a tight seam crop for each (name, image, label)."""
    pad = 300
    for name, img, label in steps:
        h, w = img.shape[:2]
        cx0 = max(0, x_start - pad)
        cx1 = min(w, x_end + pad)

        annotated = img.copy()
        cv2.rectangle(annotated, (x_start, 0), (x_end, h - 1), (0, 0, 255), 6)
        cv2.putText(annotated, label, (50, 120), cv2.FONT_HERSHEY_SIMPLEX,
                    3, (0, 0, 255), 6, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out_dir, f"debug_{name}_full.jpg"), annotated)

        crop = img[:, cx0:cx1].copy()
        cv2.rectangle(crop, (x_start - cx0, 0), (x_end - cx0, crop.shape[0] - 1), (0, 0, 255), 4)
        cv2.imwrite(os.path.join(out_dir, f"debug_{name}_seam.jpg"), crop)

        log(f"  debug_{name}_full.jpg + debug_{name}_seam.jpg  —  {label}")


# ── Entry points ──────────────────────────────────────────────────────────────

def calibrate(image1, dpi=None, vertical_offset=None, force=False,
              config_path=CONFIG_PATH, log=print):
    """Detect the artifact line in image1 and store it, the scan width and a
    default vertical offset in the config under this DPI's profile.
    Returns the profile dict."""
    img1 = load_image(image1)
    cfg = load_config(config_path)
    dpi = resolve_dpi(dpi, image1, log)
    profile = cfg.get(dpi_key(dpi), {})
    check_dpi_matches(image1, img1, dpi, profile, log, strict_width=False)

    have_line = "line_start" in profile and "line_end" in profile
    saved = (profile.get("line_start"), profile.get("line_end"))
    width_changed = have_line and profile.get("image_width") not in (None, img1.shape[1])
    if width_changed:
        log(f"  scan width changed ({profile['image_width']} -> {img1.shape[1]}px); "
            "the line position will be re-detected")

    if have_line and vertical_offset is not None and not width_changed:
        # Only setting the default offset: keep the saved line, since the image
        # given here may not be a good one to detect it on.
        x_start, x_end = saved
        log(f"Keeping saved line position: columns {x_start}-{x_end}")
    else:
        log("Detecting artifact line...")
        line = detect_blue_line(img1)
        if line is None:
            if have_line and not width_changed:
                x_start, x_end = saved
                log(f"  WARNING: no line detected in this scan; keeping saved columns {x_start}-{x_end}")
            else:
                raise PipelineError("could not detect a blue artifact line — calibrate on a "
                                    "scan of a mostly blank, non-blue page")
        else:
            x_start, x_end = line
            log(f"  found at columns {x_start}-{x_end} (width {x_end - x_start + 1}px)")
            if have_line and not width_changed and (x_start, x_end) != saved:
                # The detected edges wander a few px between scans; a detector hijacked
                # by blue content lands somewhere else entirely, so judge by overlap.
                overlap = min(x_end, saved[1]) - max(x_start, saved[0]) + 1
                if overlap < LINE_MIN_OVERLAP * (saved[1] - saved[0] + 1) and not force:
                    raise PipelineError(
                        f"detected line {x_start}-{x_end} barely overlaps the saved "
                        f"{saved[0]}-{saved[1]} — blue content in this scan may have fooled the "
                        "detector. Calibrate on a blank page, or pass --force if the scanner "
                        "setup really changed")
                log(f"  (replaces previously saved {saved[0]}-{saved[1]})")

    # The step is measured per scan at stitch time; the profile only stores a
    # default for scans that are too blank near the line to measure.
    v_offset = resolve_vertical_offset(img1, vertical_offset, profile, x_start, x_end,
                                       "calibration scan", log)
    log(f"Profile default vertical offset: {v_offset:+d}px")

    profile["line_start"] = x_start
    profile["line_end"] = x_end
    profile["vertical_offset"] = v_offset
    profile["image_width"] = img1.shape[1]
    cfg[dpi_key(dpi)] = profile
    save_config(cfg, config_path, log)
    log(f"Calibration saved for DPI profile '{dpi}': "
        f"line={x_start}-{x_end}, vertical_offset={v_offset}px, image_width={img1.shape[1]}px")
    return profile


def run_pipeline(image1, image2, output, dpi=None, vertical_offset=None, feather=40,
                 rotate_deg=0, debug=False, overwrite=False, config_path=CONFIG_PATH,
                 log=print):
    """
    Stitch image2's clean columns over image1's artifact line and write `output`.

    output:          file to write; a folder or a name without an extension is
                     accepted (see resolve_output_path) — the result's "output"
                     says where it was actually saved
    overwrite:       replace `output` if it exists; by default an existing file
                     is kept and the result saved as 'name_2.png' (next_free_path)
    dpi:             profile to use (int/str); read from image1's header if None
    vertical_offset: override the profile's saved sensor offset (px)
    log:             callable receiving one status line at a time
    Returns a dict describing what was used. Raises PipelineError on failure.
    """
    output = resolve_output_path(output, image1, log)
    if not overwrite and os.path.exists(output):    # never replace a finished stitch silently
        free = next_free_path(output)
        log(f"  {os.path.basename(output)} already exists — keeping it and saving as "
            f"{os.path.basename(free)}")
        output = free
    img1 = load_image(image1)
    cfg = load_config(config_path)
    dpi = resolve_dpi(dpi, image1, log)
    profile = cfg.get(dpi_key(dpi), {})

    # Line position — always the saved calibration, never auto-detected
    if "line_start" in profile and "line_end" in profile:
        x_start, x_end = profile["line_start"], profile["line_end"]
        log(f"Using saved line position for DPI '{dpi}': columns {x_start}-{x_end} "
            f"(width {x_end - x_start + 1}px)")
    else:
        raise PipelineError(
            f"no calibration found for DPI '{dpi}'.\n"
            f"Run:  python3 stitch_remove_scanline.py scan1.jpg --calibrate --dpi {dpi}"
        )

    warnings = []

    def _log(msg):                                  # pass through, collecting WARNING lines
        if "WARNING:" in msg:
            warnings.append(msg.split("WARNING:", 1)[1].strip())
        log(msg)

    if rotate_deg not in (0, 180):
        raise PipelineError("rotate_deg must be 0 or 180: at 90/270 scan 2's artifact becomes "
                            "a horizontal band that no column patch can avoid")

    check_dpi_matches(image1, img1, dpi, profile, _log)

    img2 = load_image(image2)
    check_dpi_matches(image2, img2, dpi, profile, _log)
    if img2.shape[:2] != img1.shape[:2]:
        # Same scanner + same DPI + same scan area always gives identical sizes;
        # anything else means the line column is wrong too, so don't resize-and-hope.
        raise PipelineError(
            f"scan sizes differ: {os.path.basename(image1)} is {img1.shape[1]}x{img1.shape[0]}, "
            f"{os.path.basename(image2)} is {img2.shape[1]}x{img2.shape[0]} — "
            "both scans must use the same DPI and scan area")

    # The scanner's left/right sensor halves are vertically out of step, and the
    # step differs from scan to scan. Each scan is corrected on its own, in its
    # native frame (the line sits at x_start in both), by shifting whole rows —
    # no resampling. The first estimate comes from each scan alone (or the
    # profile default); then the step is measured where the two scans overlap,
    # and if that calls for other whole-pixel steps the pair is corrected and
    # aligned again. Scan 2 matters too: the patch comes from it, and an
    # uncorrected step makes the homography split the difference.
    forced = vertical_offset is not None
    _log("Estimating the vertical sensor step in each scan...")
    if forced:
        _log(f"  forced to {vertical_offset:+d}px for both scans")
        steps, sources = (vertical_offset, vertical_offset), ["forced", "forced"]
    else:
        (v1, src1), (v2, src2) = (initial_step(img1, profile, x_start, x_end, "scan 1", _log),
                                  initial_step(img2, profile, x_start, x_end, "scan 2", _log))
        steps, sources = (v1, v2), [src1, src2]

    h, w = img1.shape[:2]
    line2 = (w - 1 - x_end, w - 1 - x_start) if rotate_deg == 180 else (x_start, x_end)
    scale = _dpi_scale(dpi)
    img2_cache = [img2]          # the first pass takes it and frees it; a second pass reloads
    del img2

    def stitch_pass(v1, v2):
        img2 = img2_cache.pop() if img2_cache else load_image(image2)
        img2c = apply_vertical_offset(img2, x_start, v2)
        del img2                                    # ~0.4 GB at 1200dpi
        if rotate_deg == 180:                       # legacy flip-the-page workflow
            img2c = cv2.rotate(img2c, cv2.ROTATE_180)
        img1c = apply_vertical_offset(img1, x_start, v1)
        _log(f"Aligning image2 onto image1's frame (steps {v1:+d}/{v2:+d}px)...")
        warped, H = align_to_base(img1c, img2c, log=_log)
        return img1c, img2c, warped, H, measure_seam(img1c, warped, (x_start, x_end),
                                                     line2, H, scale)

    img1_corrected, img2c, warped2, H, meas = stitch_pass(*steps)
    measured = None
    if not forced:
        # Each pass measures what is left of each step; a pass that starts far off
        # aligns the halves as a compromise, so the reading sharpens as the
        # corrections converge. Stop when the whole-pixel steps stop changing.
        tried = {steps}
        for attempt in range(STEP_PASSES):
            measured = [steps[0] + meas["e1"]["value"] if meas["e1"] else None,
                        steps[1] + meas["e2"]["value"] if meas["e2"] else None]
            _log("  measured where the scans overlap: " + ", ".join(
                f"{label} {measured[i]:+.2f}px ({meas[key]['n']} row windows, spread "
                f"{meas[key]['spread']:.2f}px)" if meas[key] else f"{label} too little detail"
                for i, key, label in ((0, "e1", "scan 1"), (1, "e2", "scan 2"))))
            for i in (0, 1):
                if measured[i] is not None:
                    sources[i] = "overlap"
            better = tuple(int(round(t)) if t is not None else v for t, v in zip(measured, steps))
            if better in tried or attempt == STEP_PASSES - 1:
                break
            tried.add(better)
            steps = better
            del img1_corrected, img2c, warped2
            img1_corrected, img2c, warped2, H, meas = stitch_pass(*steps)
        for i, label in ((0, "scan 1"), (1, "scan 2")):
            if sources[i] == "profile default":
                _log(f"  WARNING: {label}: could not measure the vertical sensor step (too little "
                     f"detail near the line, alone or where the scans overlap) — used the profile "
                     f"default {steps[i]:+d}px; check the seam")

    # The patch is one rigid piece of scan 2: nudge it (sub-pixel, scan 2 only —
    # it is resampled by the alignment anyway) so it sits evenly across both
    # blend zones rather than where the whole-page fit happened to put it.
    shift = seam_shift(meas, scale)
    if shift:
        _log(f"  aligning the patch: scan 2 moved {abs(shift):.2f}px "
             f"{'up' if shift > 0 else 'down'} to sit evenly across both blend zones")
        H = np.array([[1, 0, 0], [0, 1, -shift], [0, 0, 1]]) @ H
        del warped2                                 # ~0.4 GB at 1200dpi: don't hold two
        warped2 = cv2.warpPerspective(img2c, H, (w, h))
        meas = measure_seam(img1_corrected, warped2, (x_start, x_end), line2, H, scale)
    del img2c
    if not debug:
        del img1                                    # no more passes: free it for the blend (~0.4 GB at 1200dpi)
    v1, v2 = steps

    # See where the alignment put scan 2's own artifact line. On top of scan 1's
    # line the patch would copy the artifact straight back in; inside the blend
    # margin a faint trace can survive.
    l2_start, l2_end = warped_line_columns(H, line2[0], line2[1], h)
    patch_lo, patch_hi = x_start - feather, x_end + feather
    if l2_end >= x_start and l2_start <= x_end:
        raise PipelineError(
            f"scan 2's own artifact line lands at columns {l2_start}-{l2_end}, on top of "
            f"scan 1's ({x_start}-{x_end}) — the patch would copy the artifact back in. "
            "Shift scan 2 further sideways and rescan")
    if l2_end > patch_lo and l2_start < patch_hi:     # the outermost columns have patch weight 0
        _log(f"  WARNING: scan 2's artifact line lands at columns {l2_start}-{l2_end}, inside "
             f"the blend margin ({patch_lo}-{patch_hi}) — a faint trace may remain; shift "
             "scan 2 further next time")
    else:
        _log(f"  scan 2's own line lands at columns {l2_start}-{l2_end} (clear of the patch window)")

    # Seam check: how far the patch sits from scan 1 in each blend zone, as built
    zones = {side: meas[f"zone_{side}"]["value"] if meas[f"zone_{side}"] else None
             for side in ("left", "right")}
    worst = _seam_worst(meas)
    if worst is None:
        _log("Seam check: too little detail at the seam to measure")
    else:
        _log("Seam check: patch off by " + ", ".join(
            f"{abs(v):.2f}px {side}" for side, v in zones.items() if v is not None)
            + f" (steps {v1:+d}/{v2:+d}px)")
        if worst > SEAM_WARN * scale:
            _log(f"  WARNING: seam check: the patch sits {worst:.1f}px off scan 1 in a blend "
                 "zone, so the seam may look soft there"
                 + (" — the forced step looks wrong" if forced else
                    " — the page may have moved or flexed between the scans"))

    _log("Matching local tone of patch to surrounding image...")
    warped2_toned = match_local_tone(img1_corrected, warped2, x_start, x_end)

    _log("Blending with feather...")
    result = feather_patch(img1_corrected, warped2_toned, x_start, x_end, feather=feather)

    try:
        out_dpi = int(float(dpi))
    except ValueError:
        out_dpi = None                              # a profile not named after its DPI
    write_image(output, result, out_dpi)
    _log(f"Saved result: {output}" + (f" ({out_dpi}dpi)" if out_dpi else ""))

    if debug:
        out_dir = os.path.dirname(os.path.abspath(output))
        save_debug_steps(out_dir, x_start, x_end, [
            ("01_original",         img1,            "Image 1 before any processing"),
            ("02_vertical_fixed",   img1_corrected,  f"Image 1 after {v1:+d}px vertical sensor correction"),
            ("03_img2_aligned",     warped2,         f"Image 2 after {v2:+d}px correction + homography alignment"),
            ("04_img2_tone_matched", warped2_toned,  "Image 2 after local tone matching"),
            ("05_final_result",     result,          "Final blended result"),
        ], log=_log)

    return {"output": output, "dpi": dpi, "line": (x_start, x_end),
            "vertical_offset": v1, "vertical_offset_scan2": v2,
            "step_source": tuple(sources), "step_measured": measured and tuple(measured),
            "seam_check": None if worst is None else dict(zones, worst=worst),
            "warnings": warnings}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image1", help="first scan (base)")
    ap.add_argument("image2", nargs="?",
                    help="second scan (shifted to cover the artifact); not needed for --calibrate")
    ap.add_argument("-o", "--output", default="stitched_result.png")
    ap.add_argument("--dpi", type=int, default=None,
                    help="DPI profile to use (default: read from image header)")
    ap.add_argument("--rotate-deg", type=int, choices=[0, 180], default=0,
                    help="180 for the legacy flip-the-page method (default 0)")
    ap.add_argument("--feather", type=int, default=40)
    ap.add_argument("--vertical-offset", type=int, default=None,
                    help="force this sensor offset for both scans instead of measuring it "
                         "(pixels, positive = right side too low; 0 = no correction)")
    ap.add_argument("--calibrate", action="store_true",
                    help="detect line position + save config for this DPI, then exit")
    ap.add_argument("--force", action="store_true",
                    help="with --calibrate: accept a detected line far from the saved one")
    ap.add_argument("--debug", action="store_true",
                    help="save per-step debug images next to the output")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace the output file if it exists (default: keep it and save "
                         "as name_2.png, name_3.png, ...)")
    args = ap.parse_args()

    try:
        if args.calibrate:
            calibrate(args.image1, dpi=args.dpi, vertical_offset=args.vertical_offset,
                      force=args.force)
            return
        if args.image2 is None:
            ap.error("image2 is required for normal (non-calibrate) use")
        run_pipeline(args.image1, args.image2, args.output,
                     dpi=args.dpi, vertical_offset=args.vertical_offset,
                     feather=args.feather, rotate_deg=args.rotate_deg, debug=args.debug,
                     overwrite=args.overwrite)
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
