"""
Die Cut Sheet Maker - geometry core (no AI, deterministic).

Input  : image (PNG/JPG) or PDF
Output : print PDF with registration marks, cut-line proof PDF, native-format .plt, preview PNG

All constants that may need tuning are at the top.
"""
import base64
import io
import math
import os
import re
import subprocess
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

# ======================= EDITABLE CONSTANTS =======================
SHEET_LONG_MM = 482.6          # 19 in
SHEET_SHORT_MM = 330.2         # 13 in
MARK_EDGE_MM = 7.0             # outer corner of each bracket from the sheet edge
MARK_ARM_MM = 7.0              # bracket arm length
MARK_LINE_MM = 0.4             # bracket line width
DOT_RADIUS_MM = 0.3
DOT_OFFSETS_MM = (3.0, 5.4)    # beyond the end of the bottom-right bracket's horizontal arm
SAFE_MARGIN_MM = 15.0          # pieces stay this far inside every sheet edge
PLT_UNITS_PER_MM = 40.0
PLT_SIMPLIFY_MM = 0.03
PLT_TICK = "U-39,40 D-39,40 D-39,80 "
# header template: {W},{H} = frame (sheet minus 2*edge) ; {SL},{SS} = sheet long/short ; {E} = edge offset
PLT_HEADER = ("IN FSIZE{W},{H} CMD:32,{SL},{SS},{E},{E};CMD:18,1;CMD:103,0;TB26,{W},{H} ")
DEFAULT_DPI = 300.0
ART_MAX_DPI = 300.0
MAGENTA_MIN = (0.85, 0.20, 0.50)   # r >=, g <=, b >=  -> treated as cut-line colour
K_PT = 25.4 / 72.0
# ==================================================================


class PrepError(Exception):
    pass


# ---------------------------------------------------------------- helpers
def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode != 0:
        raise PrepError("%s failed: %s" % (cmd[0], r.stderr.decode("utf8", "replace")[:300]))
    return r


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def smooth_closed(p, win):
    """circular moving-average smoothing of a closed polygon."""
    n = len(p)
    if n < 8 or win < 3:
        return p
    win = min(win | 1, n - (1 - n % 2))
    k = np.ones(win) / win
    pad = win // 2
    out = []
    for c in range(2):
        v = np.r_[p[-pad:, c], p[:, c], p[:pad, c]]
        out.append(np.convolve(v, k, mode="valid"))
    return np.c_[out[0], out[1]]


def mask_to_polys(mask, pxmm, origin=(0.0, 0.0), want_holes=False, min_hole_mm2=4.0, smooth_mm=0.4):
    """binary mask -> (outers, holes) as mm polygons (closed, no repeated last point)."""
    m = (mask > 0).astype(np.uint8)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outers, holes = [], []
    if hier is None:
        return outers, holes
    for c, h in zip(cnts, hier[0]):
        if len(c) < 12:
            continue
        p = c.reshape(-1, 2).astype(np.float64) + 0.5
        p = smooth_closed(p, int(round(smooth_mm * pxmm)))
        p = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 0.02 * pxmm, True).reshape(-1, 2)
        if len(p) < 4:
            continue
        q = p / pxmm + np.array(origin)
        if h[3] < 0:
            outers.append(q)
        elif want_holes and poly_area(q) >= min_hole_mm2:
            holes.append(q)
    return outers, holes


def offset_polys(polys, delta_mm, pxmm=10.0):
    """grow outer polygons by delta_mm using a raster pass; returns new outer polygons."""
    if not polys:
        return polys
    allp = np.vstack(polys)
    pad = delta_mm + 2.0
    mn = allp.min(0) - pad
    mx = allp.max(0) + pad
    w, h = int(np.ceil((mx[0] - mn[0]) * pxmm)), int(np.ceil((mx[1] - mn[1]) * pxmm))
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round((p - mn) * pxmm).astype(np.int32)], 1)
    r = int(round(delta_mm * pxmm))
    if r > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    outers, _ = mask_to_polys(m, pxmm, origin=mn, smooth_mm=0.3)
    return outers


# ---------------------------------------------------------------- loading
class Piece:
    """one artwork + its cut polygons, in local mm coordinates (origin = art top-left)."""
    def __init__(self):
        self.outers = []      # list of Nx2 (cut + used for nesting)
        self.holes = []       # inner cuts (cut first)
        self.clip = []        # polygons used to clip the art (slightly larger than outers)
        self.art_svg = ""     # svg fragment in LOCAL MM units
        self.warnings = []


# ---------------------------------------------------------------- shape detection (background NOT removed)
DETECT_MAX_PX = 2600
SHAPE_NAMES = {"round": "ROUND", "oval": "OVAL", "rect": "RECTANGLE", "own": "own outline of the artwork", "full": "full size of the file"}


def _filled(mask):
    """outer outlines filled; specks dropped. returns (filled mask, contours big -> small)"""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lim = mask.size * 2e-5
    cnts = sorted([c for c in cnts if len(c) >= 8 and cv2.contourArea(cv2.convexHull(c)) > lim], key=cv2.contourArea, reverse=True)
    out = np.zeros_like(mask)
    if cnts:
        cv2.drawContours(out, cnts, -1, 1, thickness=cv2.FILLED)
    return out, cnts


def _fit_ellipse(pts, tol):
    """(cx, cy, rx, ry) of an upright circle / oval when EVERY point lies on it (within tol), else None"""
    p = pts.reshape(-1, 2).astype(np.float64)
    (x0, y0), (x1, y1) = p.min(0), p.max(0) + 1
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    if min(rx, ry) < 10:
        return None
    if abs(rx - ry) <= 0.015 * max(rx, ry):
        rx = ry = (rx + ry) / 2
    d = np.hypot((p[:, 0] + 0.5 - cx) / rx, (p[:, 1] + 0.5 - cy) / ry) - 1
    return (cx, cy, rx, ry) if np.percentile(np.abs(d), 98) <= tol else None


def _draw_ellipse(shape, e):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return ((((xx + 0.5 - e[0]) / e[2]) ** 2 + ((yy + 0.5 - e[1]) / e[3]) ** 2) <= 1).astype(np.uint8)


def _crisp(diff, filled, c):
    """True when the colour changes at once at this outline (a real edge), False for a soft shadow / JPEG noise"""
    dist = cv2.distanceTransform(np.pad(filled, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    u = max(1.0, max(diff.shape) / 1000.0)
    near = (dist > 2 * u) & (dist <= 4 * u)
    deep = (dist > 10 * u) & (dist <= 14 * u)
    if near.sum() < 50 or deep.sum() < 50:
        return True
    return float(np.median(diff[near])) >= 0.6 * float(np.median(diff[deep]))


def _around(filled, kind, geo, bins=72):
    """share of the directions in which the artwork really reaches the edge of the circle / rectangle"""
    yy, xx = np.nonzero(filled)
    if kind == "round":
        cx, cy, rx, ry = geo
        r = np.hypot((xx - cx) / rx, (yy - cy) / ry)
        k = r > 0.86
        a = ((np.arctan2((yy[k] - cy) / ry, (xx[k] - cx) / rx) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
        return len(np.unique(a)) / float(bins)
    x0, y0, x1, y1 = geo
    m = 0.08 * min(x1 - x0, y1 - y0)
    hit = []
    for k, v, lo, hi in ((xx < x0 + m, yy, y0, y1), (xx > x1 - m, yy, y0, y1), (yy < y0 + m, xx, x0, x1), (yy > y1 - m, xx, x0, x1)):
        hit.append(len(np.unique(((v[k] - lo) / float(hi - lo + 1) * 18).astype(int))) / 18.0)
    return min(hit)


def detect_shape(rgb):
    """The picture still has its background. Find what has to be cut.
    returns (mask 0/1, name, background colour or None)"""
    H0, W0 = rgb.shape[:2]
    f = DETECT_MAX_PX / float(max(H0, W0))
    im = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else rgb
    h, w = im.shape[:2]

    def give(mask, name, bg):
        if mask.shape != (H0, W0):
            mask = (cv2.resize(mask.astype(np.float32), (W0, H0), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        return mask, name, bg

    full = np.ones((h, w), np.uint8)
    # background = the colour shared by the four corners
    k = max(2, int(0.006 * min(h, w)))
    cor = np.array([np.median(c.reshape(-1, 3), axis=0) for c in (im[:k, :k], im[:k, -k:], im[-k:, :k], im[-k:, -k:])], np.float32)
    bg = np.median(cor, axis=0)
    if np.abs(cor - bg).max() > 24:
        return give(full, "full", None)
    white = bg.min() >= 235
    diff = np.abs(im.astype(np.float32) - bg).max(axis=2)
    edge = np.concatenate([diff[0], diff[-1], diff[:, 0], diff[:, -1]])
    calm = edge[edge < 28]
    share = len(calm) / float(len(edge))
    noise = float(np.percentile(calm, 99)) if len(calm) else 0.0

    def cut_bg(t):
        cand = np.pad((diff < t).astype(np.uint8), 2, constant_values=1)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cand[:2], cand[-2:], cand[:, :2], cand[:, -2:] = 1, 1, 1, 1
        cv2.floodFill(cand, np.zeros((h + 6, w + 6), np.uint8), (0, 0), 2)
        fg = (cand[2:-2, 2:-2] != 2).astype(np.uint8)
        return cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    levels = [t for t in (4, 7, 12, 20) if t > noise + 1] + [28]
    last = None
    for t in levels:                                   # faint edges first (cream sticker on white paper)
        m, cs = _filled(cut_bg(t))
        if not cs:
            continue
        last = (m, cs)
        a = cv2.contourArea(cs[0])
        hull = cv2.contourArea(cv2.convexHull(np.vstack(cs)))
        if a < 0.97 * m.sum() * 0.985 or a < 0.55 * hull and a < 0.5 * m.size and len(cs) > 1:
            continue
        one = np.zeros_like(m)
        cv2.drawContours(one, cs[:1], -1, 1, thickness=cv2.FILLED)
        if not _crisp(diff, one, cs[0]):
            continue
        e0 = _fit_ellipse(cs[0], 0.014)
        # the same edge is cleaner (no JPEG fringe) at a higher level; keep it only if the size stays the same
        b0 = np.array(cv2.boundingRect(cs[0]))
        for t2 in (60, 28, 20, 12):
            if t2 <= t:
                break
            m2, c2 = _filled(cut_bg(t2))
            if not c2 or cv2.contourArea(c2[0]) < 0.965 * a or cv2.arcLength(c2[0], True) > cv2.arcLength(cs[0], True):
                continue
            b2 = np.array(cv2.boundingRect(c2[0]))
            if max(np.abs(b2[:2] - b0[:2]).max(), np.abs((b2 + np.roll(b2, 2))[2:] - (b0 + np.roll(b0, 2))[2:]).max()) <= max(3, 0.01 * max(b0[2:])):
                cs, a = c2, cv2.contourArea(c2[0])
                one = np.zeros_like(m)
                cv2.drawContours(one, cs[:1], -1, 1, thickness=cv2.FILLED)
                break
        e = _fit_ellipse(cs[0], 0.014) or e0
        if e is not None:
            return give(_draw_ellipse(m.shape, e), "round" if e[2] == e[3] else "oval", bg)
        box = cv2.boundingRect(cs[0])
        if a >= 0.97 * box[2] * box[3]:
            return give(one, "rect", bg)
        if share < 0.35:                               # touches most of the border but is no clear shape: a photo
            return give(full, "full", None)
        if a >= 0.55 * cv2.contourArea(cv2.convexHull(cs[0])) and _solid_middle(one, cs[0]):
            return give(one, "own", bg)
    if last is None:
        raise PrepError("Could not find the artwork in the image.")
    if share < 0.35:
        return give(full, "full", None)
    # several parts (flower wreath, dashed line, text): do they stand on a circle or on a frame?
    m, cs = last
    allp = np.vstack(cs)
    hp = cv2.convexHull(allp).reshape(-1, 2)
    (x0, y0), (x1, y1) = hp.min(0), hp.max(0) + 1
    (cx, cy), r = cv2.minEnclosingCircle(hp.astype(np.float32))
    area = cv2.contourArea(hp)
    if abs((x1 - x0) - (y1 - y0)) <= 0.06 * max(x1 - x0, y1 - y0) and area >= 0.90 * math.pi * r * r:
        geo = (cx + 0.5, cy + 0.5, r + 0.5, r + 0.5)
        if _around(m, "round", geo) >= 0.6:
            return give(_draw_ellipse(m.shape, geo), "round", bg)
    geo = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0)
    if abs(area / (math.pi * geo[2] * geo[3]) - 1) <= 0.06 and _around(m, "round", geo) >= 0.6:
        return give(_draw_ellipse(m.shape, geo), "oval", bg)
    if area >= 0.93 * (x1 - x0) * (y1 - y0) and _around(m, "rect", (x0, y0, x1, y1)) >= 0.6:
        box = np.zeros_like(m)
        box[y0:y1, x0:x1] = 1
        return give(box, "rect", bg)
    if m.sum() >= 0.6 * area and white:                # a few solid pictures side by side: cut each one
        return give(m, "own", bg)
    return give(full, "full", None)                    # loose text / logo: the file itself is the card


def _solid_middle(one, c):
    """False when the background has leaked into the middle (open wreath)"""
    hull = np.zeros_like(one)
    cv2.fillPoly(hull, [cv2.convexHull(c)], 1)
    dist = cv2.distanceTransform(np.pad(hull, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    mid = dist > 0.5 * dist.max()
    return one[mid].mean() >= 0.85


def _clean_background(img_rgba, mask, bg):
    """white paper instead of a coloured / black background around the shape"""
    if bg is None or bg.min() >= 235:
        return img_rgba
    a = np.array(img_rgba.convert("RGB"))
    k = max(1, int(round(max(mask.shape) / 1200.0)))
    keep = cv2.erode(np.pad(mask, k), np.ones((2 * k + 1, 2 * k + 1), np.uint8))[k:-k, k:-k]
    a[keep == 0] = 255
    return Image.fromarray(a).convert("RGBA")


def _find_cut(img, warnings, from_pdf):
    """returns (image, mask). Transparent pictures keep their own outline; all others go through detect_shape."""
    a = np.array(img)[:, :, 3]
    if a.min() < 250 and (a < 250).mean() > 0.01:
        m = (a > 127).astype(np.uint8)
        if not from_pdf:
            return img, m
        ys, xs = np.where(m > 0)
        if len(xs) < 50:
            raise PrepError("Could not find the artwork in the image.")
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if m[y0:y1, x0:x1].mean() >= 0.999:            # a page-like rectangle: look inside it
            img = img.crop((x0, y0, x1, y1))
        else:
            fill, cs = _filled(m)
            if cs and cv2.contourArea(cs[0]) >= 0.95 * fill.sum() and _solid_middle(fill, cs[0]):
                return img, m                          # one clear outline
    white = Image.new("RGBA", img.size, (255, 255, 255, 255))
    white.alpha_composite(img)
    mask, name, bg = detect_shape(np.array(white.convert("RGB")))
    note = "Cut shape found: %s." % SHAPE_NAMES[name]
    if name == "full":
        note += " No clear outline was seen; if this is wrong, use a PNG with a transparent background."
    warnings.append(note)
    return _clean_background(white, mask, bg), mask


def piece_from_image(img, dpi, piece_w_mm, border_mm, cut_inner, from_pdf=False):
    """img: PIL RGBA. Returns Piece (scale already applied, so s == 1)."""
    pc = Piece()
    img = img.convert("RGBA")
    img, fg = _find_cut(img, pc.warnings, from_pdf)
    fg = cv2.morphologyEx(np.pad(fg, 2, mode="edge"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))[2:-2, 2:-2]
    ys, xs = np.where(fg > 0)
    if len(xs) < 50:
        raise PrepError("Could not find the artwork in the image.")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mm_per_px = (piece_w_mm / float(x1 - x0)) if piece_w_mm and piece_w_mm > 0 else 25.4 / (dpi or DEFAULT_DPI)
    pad_mm = border_mm + 2.0
    pad_px = int(round(pad_mm / mm_per_px))
    crop = img.crop((max(0, x0 - pad_px), max(0, y0 - pad_px), min(img.width, x1 + pad_px), min(img.height, y1 + pad_px)))
    fgc = fg[max(0, y0 - pad_px):min(img.height, y1 + pad_px), max(0, x0 - pad_px):min(img.width, x1 + pad_px)]
    # place on a white canvas with a full pad so the offset contour always fits inside the art rectangle
    ox = pad_px - (x0 - max(0, x0 - pad_px))
    oy = pad_px - (y0 - max(0, y0 - pad_px))
    cw, ch = (x1 - x0) + 2 * pad_px, (y1 - y0) + 2 * pad_px
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    canvas.paste(crop.convert("RGB"), (ox, oy), crop.split()[3] if img.mode == "RGBA" else None)
    maskc = np.zeros((ch, cw), np.uint8)
    maskc[oy:oy + fgc.shape[0], ox:ox + fgc.shape[1]] = fgc
    W_mm, H_mm = cw * mm_per_px, ch * mm_per_px
    # working raster for geometry
    pxmm = max(4.0, min(12.0, 2600.0 / max(W_mm, H_mm)))
    gw, gh = int(round(W_mm * pxmm)), int(round(H_mm * pxmm))
    g = cv2.resize(maskc * 255, (gw, gh), interpolation=cv2.INTER_AREA)
    g = (g > 127).astype(np.uint8)
    # merge tiny gaps, drop specks
    k_close = max(3, int(round(1.0 * pxmm)) | 1)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
    keep = np.zeros_like(g)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] / (pxmm * pxmm) >= 1.0:
            keep[lab == i] = 1
    g = keep
    inner = []
    if cut_inner:
        _, inner = mask_to_polys(g, pxmm, want_holes=True)
    else:                                              # fill holes (outline only)
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        g = np.zeros_like(g)
        cv2.drawContours(g, cnts, -1, 1, thickness=cv2.FILLED)
    r = int(round(border_mm * pxmm))
    if r > 0:
        g = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.35 * pxmm)
    g = (gs > 0.5).astype(np.uint8)
    outers, _ = mask_to_polys(g, pxmm)
    if not outers:
        raise PrepError("Could not trace the outline.")
    pc.outers = outers
    pc.holes = inner
    pc.clip = offset_polys(outers, 0.3)
    # embedded art (JPEG on white, capped at ART_MAX_DPI at final size)
    tw = int(min(cw, round(W_mm / 25.4 * ART_MAX_DPI)))
    th = int(round(tw * ch / float(cw)))
    art = canvas.resize((tw, th), Image.LANCZOS) if (tw, th) != (cw, ch) else canvas
    buf = io.BytesIO()
    art.save(buf, "JPEG", quality=93, dpi=(ART_MAX_DPI, ART_MAX_DPI))
    b64 = base64.b64encode(buf.getvalue()).decode()
    pc.art_svg = ('<image x="0" y="0" width="%.4f" height="%.4f" preserveAspectRatio="none" '
                  'xlink:href="data:image/jpeg;base64,%s"/>') % (W_mm, H_mm, b64)
    pc.size_mm = (W_mm, H_mm)
    return pc


def _bez(p0, p1, p2, p3, n=24):
    t = np.linspace(0, 1, n + 1)[1:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def _parse_path(d):
    tok = re.findall(r"[MCLZmclz]|-?\d+\.?\d*(?:[eE][-+]?\d+)?", d)
    subs, pts, i = [], [], 0
    while i < len(tok):
        c = tok[i]
        if c == "M":
            if pts:
                subs.append(np.array(pts))
            pts = [np.array([float(tok[i + 1]), float(tok[i + 2])])]
            i += 3
        elif c == "C":
            j = i + 1
            while j < len(tok) and tok[j] not in "MCLZmclz":
                q = [np.array([float(tok[j + k]), float(tok[j + k + 1])]) for k in (0, 2, 4)]
                pts += list(_bez(pts[-1], q[0], q[1], q[2]))
                j += 6
            i = j
        elif c == "L":
            j = i + 1
            while j < len(tok) and tok[j] not in "MCLZmclz":
                pts.append(np.array([float(tok[j]), float(tok[j + 1])]))
                j += 2
            i = j
        else:
            i += 1
    if pts:
        subs.append(np.array(pts))
    return [s for s in subs if len(s) >= 3]


def _parse_rgb(s):
    m = re.findall(r"([\d.]+)%", s)
    if len(m) == 3:
        return [float(v) / 100.0 for v in m]
    return None


def piece_from_pdf_vector(svg, piece_w_mm):
    """PDF converted to SVG by pdftocairo: use a magenta stroke-only path as the cut line. None if not found."""
    pc = Piece()
    found = None
    for m in re.finditer(r"<path[^>]*?/>", svg):
        tag = m.group(0)
        if 'fill="none"' not in tag:
            continue
        sm = re.search(r'stroke="(rgb\([^)]*\))"', tag)
        if not sm:
            continue
        rgb = _parse_rgb(sm.group(1))
        if not rgb or not (rgb[0] >= MAGENTA_MIN[0] and rgb[1] <= MAGENTA_MIN[1] and rgb[2] >= MAGENTA_MIN[2]):
            continue
        dm = re.search(r' d="([^"]*)"', tag)
        if not dm:
            continue
        found = (tag, dm.group(1))
        break
    if not found:
        return None
    tag, d = found
    subs = _parse_path(d)
    tm = re.search(r'transform="matrix\(([^)]*)\)"', tag)
    if tm:
        a, b, c, dd, e, f = [float(v) for v in tm.group(1).replace(",", " ").split()]
        subs = [np.c_[s[:, 0] * a + s[:, 1] * c + e, s[:, 0] * b + s[:, 1] * dd + f] for s in subs]
    subs = [s * K_PT for s in subs]
    subs = [s for s in subs if poly_area(s) > 1.0]
    if not subs:
        return None
    subs.sort(key=poly_area, reverse=True)
    pc.outers = [subs[0]]
    pc.holes = subs[1:]
    pc.clip = offset_polys(pc.outers, 0.5)
    art = svg.replace(tag, "")
    inner = re.search(r"<svg[^>]*>(.*)</svg>", art, re.S).group(1)
    pc.art_svg = '<g transform="scale(%.8f)">%s</g>' % (K_PT, inner)
    w = max(p[:, 0].max() for p in subs) - min(p[:, 0].min() for p in subs)
    pc.scale_hint = (piece_w_mm / w) if piece_w_mm and piece_w_mm > 0 else 1.0
    return pc


def load_piece(path, kind, piece_w_mm, border_mm, cut_inner, workdir):
    if kind == "pdf":
        svgp = os.path.join(workdir, "in.svg")
        run(["pdftocairo", "-svg", "-f", "1", "-l", "1", path, svgp])
        svg = open(svgp, encoding="utf8").read()
        pc = piece_from_pdf_vector(svg, piece_w_mm)
        if pc is not None:
            pc.source = "pdf-cutline"
            return pc
        dpi = 200
        base = os.path.join(workdir, "page")
        run(["pdftocairo", "-png", "-r", str(dpi), "-transp", "-singlefile", "-f", "1", "-l", "1", path, base])
        img = Image.open(base + ".png").convert("RGBA")
        pc = piece_from_image(img, dpi, piece_w_mm, border_mm, cut_inner, True)
        pc.source = "pdf-raster"
        pc.warnings.append("No magenta cut line found in the PDF; outline was traced from the artwork.")
        pc.scale_hint = 1.0
        return pc
    img = Image.open(path)
    dpi = None
    try:
        dpi = float(img.info.get("dpi", (None,))[0] or 0) or None
    except Exception:
        dpi = None
    if dpi is not None and (dpi < 40 or dpi > 1200):
        dpi = None
    img = img.convert("RGBA")
    pc = piece_from_image(img, dpi or DEFAULT_DPI, piece_w_mm, border_mm, cut_inner)
    pc.source = "image"
    pc.scale_hint = 1.0
    return pc


# ---------------------------------------------------------------- step & repeat layout
def rot_mat(k):
    th = math.radians(90 * k)
    return np.array([[round(math.cos(th)), -round(math.sin(th))], [round(math.sin(th)), round(math.cos(th))]], float)


def _fit(avail, size, gap):
    """how many pieces of this size fit in a line, with exactly `gap` between them."""
    return max(0, int(math.floor((avail + gap + 1e-6) / (size + gap))))


def _size_groups(sizes, tol=1.5):
    """designs of (almost) the same size share one grid. returns [[design, ...], ...]"""
    groups = []
    for i, (w, h) in enumerate(sizes):
        for g in groups:
            w0, h0 = sizes[g[0]]
            if abs(w - w0) <= tol and abs(h - h0) <= tol:
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def _grid_plan(sizes, counts, aw, ah, gap, rotate):
    """Straight rows and columns. Every size group gets its own block of full rows, all pieces of a
    group turned the same way. returns (cells, placed); cell = (design, k, x, y, w, h), origin = usable area."""
    groups = _size_groups(sizes)
    cell = [(max(sizes[i][0] for i in g), max(sizes[i][1] for i in g)) for g in groups]
    fill = all(c <= 0 for c in counts)
    nopt = 2 if rotate else 1
    if nopt ** len(groups) > 1024:
        nopt = 1
    best = None
    for code in range(nopt ** len(groups)):
        ks = [(code // nopt ** j) % nopt for j in range(len(groups))]
        dims = [(h, w) if k else (w, h) for k, (w, h) in zip(ks, cell)]
        cols = [_fit(aw, w, gap) for w, _ in dims]
        rows = [0] * len(groups)

        def used(r):
            return sum(n * (d[1] + gap) for n, d in zip(r, dims)) - gap

        if fill:
            # the same number of each design first, then the free height is filled with more full rows
            q = 0
            while all(cols):
                r = [int(math.ceil(len(g) * (q + 1) / float(c))) for g, c in zip(groups, cols)]
                if used(r) > ah + 1e-6:
                    break
                rows, q = r, q + 1
            while True:
                can = [j for j in range(len(groups)) if cols[j] and
                       used([n + (j == m) for m, n in enumerate(rows)]) <= ah + 1e-6]
                if not can:
                    break
                j = min(can, key=lambda m: (rows[m] * cols[m] / float(len(groups[m])), m))
                rows[j] += 1
            take = []
            for g, n, c in zip(groups, rows, cols):
                tot = n * c
                take.append([tot // len(g) + (1 if m < tot % len(g) else 0) for m in range(len(g))])
            low = min(v for t in take for v in t)
            score = (min(low, 1), low if len(sizes) > 1 else 0, sum(sum(t) for t in take), -sum(ks))
        else:
            take = []
            for j, g in enumerate(groups):
                want = [max(0, int(counts[i])) for i in g]
                need = int(math.ceil(sum(want) / float(cols[j]))) if cols[j] else 0
                while need > 0 and used([need if m == j else n for m, n in enumerate(rows)]) > ah + 1e-6:
                    need -= 1
                rows[j] = need
                room, t = need * cols[j], []
                for v in want:
                    t.append(min(v, room))
                    room -= t[-1]
                take.append(t)
            score = (sum(sum(t) for t in take), -used(rows), -sum(ks))
        if best is None or score > best[0]:
            best = (score, ks, dims, cols, rows, take)
    _, ks, dims, cols, rows, take = best
    cells = []
    y = 0.0
    for j, g in enumerate(groups):
        seq = [i for i, n in zip(g, take[j]) for _ in range(n)]       # design by design, line by line
        if not seq:
            continue
        w, h = dims[j]
        c = min(cols[j], len(seq))
        x0 = (aw - (c * (w + gap) - gap)) / 2.0                       # block centred across the sheet
        for m, i in enumerate(seq):
            cells.append((i, ks[j], x0 + (m % cols[j]) * (w + gap), y + (m // cols[j]) * (h + gap), w, h))
        y += rows[j] * (h + gap)
    return _finish(cells, len(sizes), ah, fill)


def _shelf_plan(sizes, counts, aw, ah, gap, rotate):
    """Fallback for many different sizes: still straight lines, but one line may hold several designs."""
    n = len(sizes)
    fill = all(c <= 0 for c in counts)
    best = None
    for mode in ((0, 1, 2) if rotate else (0,)):                      # as drawn / all lying / all standing
        ks = [1 if (mode == 1 and h > w) or (mode == 2 and w > h) else 0 for w, h in sizes]
        dims = [(h, w) if k else (w, h) for k, (w, h) in zip(ks, sizes)]
        order = sorted(range(n), key=lambda i: (-dims[i][1], i))

        def pack(want):
            shelves, out, left = [], [], 0                            # shelf = [y, height, next x]
            for i in order:
                w, h = dims[i]
                for _ in range(want[i]):
                    sh = next((a for a in shelves if a[1] >= h - 1e-6 and a[2] + w <= aw + 1e-6), None)
                    if sh is None:
                        y = shelves[-1][0] + shelves[-1][1] + gap if shelves else 0.0
                        if w > aw + 1e-6 or y + h > ah + 1e-6:
                            left += 1
                            continue
                        sh = [y, h, 0.0]
                        shelves.append(sh)
                    out.append((i, ks[i], sh[2], sh[0], w, h))
                    sh[2] += w + gap
            return out, left

        if fill:
            out, _ = pack([1] * n)
            q = 2
            while q < 500:
                o2, left = pack([q] * n)
                if left:
                    break
                out, q = o2, q + 1
        else:
            out, _ = pack([max(0, int(c)) for c in counts])
        score = (len(set(c[0] for c in out)), len(out), -sum(ks))
        if best is None or score > best[0]:
            best = (score, out)
    cells = []
    for y in sorted(set(c[3] for c in best[1])):                      # centre every line
        line = [c for c in best[1] if c[3] == y]
        off = (aw - max(c[2] + c[4] for c in line)) / 2.0
        cells += [(i, k, x + off, yy, w, h) for i, k, x, yy, w, h in line]
    return _finish(cells, n, ah, fill)


def _finish(cells, n, ah, fill):
    if cells and fill:                                                # a full sheet is centred top to bottom too
        dy = (ah - max(c[3] + c[5] for c in cells)) / 2.0
        cells = [(i, k, x, y + dy, w, h) for i, k, x, y, w, h in cells]
    return cells, [sum(1 for c in cells if c[0] == i) for i in range(n)]


def nest_multi(pieces, scales, counts, sheet_w, sheet_h, margin, gap, rotate=True):
    """Step & repeat: straight rows / columns with an equal gap between the cut lines.
    counts[i] == 0 for all -> fill the sheet, spread evenly between designs.
    returns (placements, warnings, c0s); placement = dict(i, k, R, t)."""
    warns = []
    aw, ah = sheet_w - 2 * margin, sheet_h - 2 * margin
    n = len(pieces)
    c0s = [np.vstack(pc.outers).mean(0) for pc in pieces]
    sizes = [tuple(float(v) for v in np.ptp(np.vstack(pc.outers), 0) * s) for pc, s in zip(pieces, scales)]
    for i, (w, h) in enumerate(sizes):
        ok = (w <= aw and h <= ah) or (rotate and h <= aw and w <= ah)
        if not ok:
            if n == 1:
                raise PrepError("The piece is bigger than the usable sheet area (%.0f x %.0f mm)." % (aw, ah))
            raise PrepError("Design %d is bigger than the usable sheet area (%.0f x %.0f mm)." % (i + 1, aw, ah))
    fill = all(c <= 0 for c in counts)
    cells, placed = _grid_plan(sizes, counts, aw, ah, gap, rotate)
    short = any(p == 0 for p in placed) if fill else any(p < c for p, c in zip(placed, counts))
    if short and n > 1:
        c2, p2 = _shelf_plan(sizes, counts, aw, ah, gap, rotate)
        if (sum(1 for p in p2 if p), sum(p2)) > (sum(1 for p in placed if p), sum(placed)):
            cells, placed = c2, p2
    placements = []
    for i, k, x, y, w, h in cells:
        R = rot_mat(k)
        q = np.vstack([(p - c0s[i]) @ R.T * scales[i] for p in pieces[i].outers])
        mn, size = q.min(0), np.ptp(q, 0)
        pos = np.array([margin + x + (w - size[0]) / 2.0, margin + y + (h - size[1]) / 2.0])
        placements.append({"i": i, "k": k, "R": R, "t": scales[i] * (R @ (-c0s[i])) - mn + pos})
    for i in range(n):
        if not fill and 0 < placed[i] < counts[i]:
            if n == 1:
                warns.append("Only %d of the %d requested pieces fit on one sheet." % (placed[i], counts[i]))
            else:
                warns.append("Design %d: only %d of the %d requested pieces fit." % (i + 1, placed[i], counts[i]))
        if placed[i] == 0 and (fill or counts[i] > 0):
            warns.append("Design %d did not fit on the sheet." % (i + 1))
    return placements, warns, c0s


def nest(pc, s, count, sheet_w, sheet_h, margin, gap, rotate=True):
    """one design. returns (placements, warnings, c0)"""
    placements, warns, c0s = nest_multi([pc], [s], [max(0, int(count or 0))], sheet_w, sheet_h, margin, gap, rotate)
    return placements, warns, c0s[0]


def to_sheet(p, s, c0, pl):
    """sheet = s*R*p + t'  where t' already contains -s*R*c0 - mn + shift"""
    return s * (p @ pl["R"].T) + pl["t"]


# ---------------------------------------------------------------- output
def marks_svg(sw, sh):
    E, A = MARK_EDGE_MM, MARK_ARM_MM
    segs = []
    for (cx, cy, dx, dy) in [(E, E, 1, 1), (sw - E, E, -1, 1), (E, sh - E, 1, -1), (sw - E, sh - E, -1, -1)]:
        segs.append("M%.3f %.3f L%.3f %.3f L%.3f %.3f" % (cx + dx * A, cy, cx, cy, cx, cy + dy * A))
    out = ['<path d="%s" fill="none" stroke="#000" stroke-width="%.3f" stroke-linecap="butt" stroke-linejoin="miter"/>' % (" ".join(segs), MARK_LINE_MM)]
    for kk in DOT_OFFSETS_MM:
        out.append('<circle cx="%.3f" cy="%.3f" r="%.3f" fill="#000"/>' % (sw - E - A - kk, sh - E, DOT_RADIUS_MM))
    return "\n".join(out)


def sheet_svg(pc, s, c0, placements, sw, sh, proof=False):
    clip = "".join('<path d="M%s Z"/>' % " L".join("%.3f %.3f" % tuple(r) for r in p) for p in pc.clip)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="%.2fmm" height="%.2fmm" viewBox="0 0 %.2f %.2f">' % (sw, sh, sw, sh),
             '<rect width="%.2f" height="%.2f" fill="#fff"/>' % (sw, sh),
             '<defs><clipPath id="cl">%s</clipPath><g id="art"><g clip-path="url(#cl)">%s</g></g></defs>' % (clip, pc.art_svg)]
    for pl in placements:
        R, t = pl["R"], pl["t"]
        parts.append('<use xlink:href="#art" transform="matrix(%.6f %.6f %.6f %.6f %.4f %.4f)"/>' % (s * R[0, 0], s * R[1, 0], s * R[0, 1], s * R[1, 1], t[0], t[1]))
    parts.append(marks_svg(sw, sh))
    if proof:
        for pl in placements:
            for p in pc.outers + pc.holes:
                q = to_sheet(p, s, c0, pl)
                parts.append('<path d="M%s Z" fill="none" stroke="#f00" stroke-width="0.35"/>' % " L".join("%.3f %.3f" % tuple(r) for r in q))
    parts.append("</svg>")
    return "\n".join(parts)


def _simp(q, tol):
    return cv2.approxPolyDP(q.astype(np.float32).reshape(-1, 1, 2), tol, True).reshape(-1, 2)


def build_plt(pc, s, c0, placements, sw, sh, tick=True):
    """native machine format, Variant A (origin at the bottom-right mark corner).
    sw = sheet short side, sh = sheet long side (mm)."""
    U, E = PLT_UNITS_PER_MM, MARK_EDGE_MM
    FW, FH = int(round((sh - 2 * E) * U)), int(round((sw - 2 * E) * U))
    hdr = PLT_HEADER.format(W=FW, H=FH, SL=int(round(sh * U)), SS=int(round(sw * U)), E=int(round(E * U)))
    out = [hdr + (PLT_TICK if tick else "")]

    def fx(x, y):
        return ((sh - E - y) * U, (sw - E - x) * U)

    def emit(q):
        pts = [tuple(int(round(v)) for v in fx(*r)) for r in _simp(q, PLT_SIMPLIFY_MM)]
        pts.append(pts[0])
        out.append("U%d,%d D%d,%d " % (pts[0] + pts[0]) + " ".join("D%d,%d" % u for u in pts[1:]) + " ")

    # nearest-neighbour order of pieces (by first outer point), holes first inside a piece
    items = []
    for pl in placements:
        items.append((pl, [to_sheet(p, s, c0, pl) for p in pc.holes], [to_sheet(p, s, c0, pl) for p in pc.outers]))
    cur = np.array([sw, sh])
    order = []
    todo = items[:]
    while todo:
        i = int(np.argmin([np.hypot(*(it[2][0][0] - cur)) for it in todo]))
        it = todo.pop(i)
        order.append(it)
        cur = it[2][-1][0]
    for _, holes, outers in order:
        hs = holes[:]
        c = outers[0][0]
        while hs:
            i = int(np.argmin([np.hypot(*(h[0] - c)) for h in hs]))
            h = hs.pop(i)
            emit(h)
            c = h[0]
        for o in outers:
            emit(o)
    return "".join(out).rstrip() + "\r\n"


def process(in_path, kind, outdir, sheet_long=SHEET_LONG_MM, sheet_short=SHEET_SHORT_MM, piece_w_mm=0.0,
            copies=0, gap_mm=3.0, border_mm=2.0, tick=True, cut_inner=False, rotate=True):
    os.makedirs(outdir, exist_ok=True)
    sh, sw = float(max(sheet_long, sheet_short)), float(min(sheet_long, sheet_short))
    with tempfile.TemporaryDirectory() as wd:
        pc = load_piece(in_path, kind, piece_w_mm, border_mm, cut_inner, wd)
        s = getattr(pc, "scale_hint", 1.0)
        warns = list(pc.warnings)
        placements, w2, c0 = nest(pc, s, int(copies or 0), sw, sh, SAFE_MARGIN_MM, float(gap_mm), rotate)
        warns += w2
        if not placements:
            raise PrepError("No piece fits on the sheet.")
        svg = sheet_svg(pc, s, c0, placements, sw, sh, False)
        psvg = sheet_svg(pc, s, c0, placements, sw, sh, True)
        open(os.path.join(wd, "print.svg"), "w", encoding="utf8").write(svg)
        open(os.path.join(wd, "proof.svg"), "w", encoding="utf8").write(psvg)
        run(["rsvg-convert", "-f", "pdf", "-o", os.path.join(outdir, "print.pdf"), os.path.join(wd, "print.svg")])
        run(["rsvg-convert", "-f", "pdf", "-o", os.path.join(outdir, "proof.pdf"), os.path.join(wd, "proof.svg")])
        run(["rsvg-convert", "-f", "png", "-w", "720", "-o", os.path.join(outdir, "preview.png"), os.path.join(wd, "proof.svg")])
    plt = build_plt(pc, s, c0, placements, sw, sh, tick)
    open(os.path.join(outdir, "cut.plt"), "w", newline="", encoding="ascii").write(plt)
    allq = np.vstack([to_sheet(p, s, c0, pl) for pl in placements for p in pc.outers])
    if allq.min() < SAFE_MARGIN_MM - 1 or allq[:, 0].max() > sw - SAFE_MARGIN_MM + 1 or allq[:, 1].max() > sh - SAFE_MARGIN_MM + 1:
        warns.append("Some cut lines are close to the sheet edge.")
    return {"pieces": len(placements), "warnings": warns, "source": pc.source,
            "piece_size_mm": [round(float(v), 1) for v in np.ptp(np.vstack(pc.outers), 0) * s]}


# ================================================================ several designs on one sheet
MULTI_MAX_FILES = 10


def sheet_svg_multi(pieces, scales, c0s, placements, sw, sh, proof=False):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="%.2fmm" height="%.2fmm" viewBox="0 0 %.2f %.2f">' % (sw, sh, sw, sh),
             '<rect width="%.2f" height="%.2f" fill="#fff"/>' % (sw, sh), "<defs>"]
    used = sorted(set(pl["i"] for pl in placements))
    for i in used:
        clip = "".join('<path d="M%s Z"/>' % " L".join("%.3f %.3f" % tuple(r) for r in p) for p in pieces[i].clip)
        parts.append('<clipPath id="cl%d">%s</clipPath><g id="art%d"><g clip-path="url(#cl%d)">%s</g></g>' % (i, clip, i, i, pieces[i].art_svg))
    parts.append("</defs>")
    for pl in placements:
        R, t, s = pl["R"], pl["t"], scales[pl["i"]]
        parts.append('<use xlink:href="#art%d" transform="matrix(%.6f %.6f %.6f %.6f %.4f %.4f)"/>' % (pl["i"], s * R[0, 0], s * R[1, 0], s * R[0, 1], s * R[1, 1], t[0], t[1]))
    parts.append(marks_svg(sw, sh))
    if proof:
        for pl in placements:
            pc, s = pieces[pl["i"]], scales[pl["i"]]
            for p in pc.outers + pc.holes:
                q = to_sheet(p, s, c0s[pl["i"]], pl)
                parts.append('<path d="M%s Z" fill="none" stroke="#f00" stroke-width="0.35"/>' % " L".join("%.3f %.3f" % tuple(r) for r in q))
    parts.append("</svg>")
    return "\n".join(parts)


def build_plt_multi(pieces, scales, c0s, placements, sw, sh, tick=True):
    """same machine format as build_plt (Variant A), several designs."""
    U, E = PLT_UNITS_PER_MM, MARK_EDGE_MM
    FW, FH = int(round((sh - 2 * E) * U)), int(round((sw - 2 * E) * U))
    hdr = PLT_HEADER.format(W=FW, H=FH, SL=int(round(sh * U)), SS=int(round(sw * U)), E=int(round(E * U)))
    out = [hdr + (PLT_TICK if tick else "")]

    def fx(x, y):
        return ((sh - E - y) * U, (sw - E - x) * U)

    def emit(q):
        pts = [tuple(int(round(v)) for v in fx(*r)) for r in _simp(q, PLT_SIMPLIFY_MM)]
        pts.append(pts[0])
        out.append("U%d,%d D%d,%d " % (pts[0] + pts[0]) + " ".join("D%d,%d" % u for u in pts[1:]) + " ")

    items = []
    for pl in placements:
        pc, s, c0 = pieces[pl["i"]], scales[pl["i"]], c0s[pl["i"]]
        items.append(([to_sheet(p, s, c0, pl) for p in pc.holes], [to_sheet(p, s, c0, pl) for p in pc.outers]))
    cur = np.array([sw, sh])
    todo = items[:]
    while todo:
        i = int(np.argmin([np.hypot(*(it[1][0][0] - cur)) for it in todo]))
        holes, outers = todo.pop(i)
        hs = holes[:]
        c = outers[0][0]
        while hs:
            j = int(np.argmin([np.hypot(*(h[0] - c)) for h in hs]))
            h = hs.pop(j)
            emit(h)
            c = h[0]
        for o in outers:
            emit(o)
        cur = outers[-1][0]
    return "".join(out).rstrip() + "\r\n"


def process_multi(inputs, outdir, sheet_long=SHEET_LONG_MM, sheet_short=SHEET_SHORT_MM, gap_mm=3.0, border_mm=2.0,
                  tick=True, cut_inner=False, rotate=True):
    """inputs: list of dict(path, kind, piece_w_mm, copies). All designs on ONE sheet."""
    if not inputs:
        raise PrepError("No file received.")
    if len(inputs) > MULTI_MAX_FILES:
        raise PrepError("At most %d designs on one sheet." % MULTI_MAX_FILES)
    os.makedirs(outdir, exist_ok=True)
    sh, sw = float(max(sheet_long, sheet_short)), float(min(sheet_long, sheet_short))
    pieces, scales, warns = [], [], []
    with tempfile.TemporaryDirectory() as wd:
        for n, it in enumerate(inputs):
            sub = os.path.join(wd, "d%d" % n)
            os.makedirs(sub)
            try:
                pc = load_piece(it["path"], it["kind"], it.get("piece_w_mm", 0), border_mm, cut_inner, sub)
            except PrepError as e:
                raise PrepError("Design %d: %s" % (n + 1, e))
            pieces.append(pc)
            scales.append(getattr(pc, "scale_hint", 1.0))
            warns += ["Design %d: %s" % (n + 1, w) for w in pc.warnings]
        counts = [int(it.get("copies", 0) or 0) for it in inputs]
        placements, w2, c0s = nest_multi(pieces, scales, counts, sw, sh, SAFE_MARGIN_MM, float(gap_mm), rotate)
        warns += w2
        if not placements:
            raise PrepError("No piece fits on the sheet.")
        open(os.path.join(wd, "print.svg"), "w", encoding="utf8").write(sheet_svg_multi(pieces, scales, c0s, placements, sw, sh, False))
        open(os.path.join(wd, "proof.svg"), "w", encoding="utf8").write(sheet_svg_multi(pieces, scales, c0s, placements, sw, sh, True))
        run(["rsvg-convert", "-f", "pdf", "-o", os.path.join(outdir, "print.pdf"), os.path.join(wd, "print.svg")])
        run(["rsvg-convert", "-f", "pdf", "-o", os.path.join(outdir, "proof.pdf"), os.path.join(wd, "proof.svg")])
        run(["rsvg-convert", "-f", "png", "-w", "1200", "-o", os.path.join(outdir, "preview.png"), os.path.join(wd, "proof.svg")])
    plt = build_plt_multi(pieces, scales, c0s, placements, sw, sh, tick)
    open(os.path.join(outdir, "cut.plt"), "w", newline="", encoding="ascii").write(plt)
    allq = np.vstack([to_sheet(p, scales[pl["i"]], c0s[pl["i"]], pl) for pl in placements for p in pieces[pl["i"]].outers])
    if allq.min() < SAFE_MARGIN_MM - 1 or allq[:, 0].max() > sw - SAFE_MARGIN_MM + 1 or allq[:, 1].max() > sh - SAFE_MARGIN_MM + 1:
        warns.append("Some cut lines are close to the sheet edge.")
    designs = []
    for i, (pc, s) in enumerate(zip(pieces, scales)):
        designs.append({"pieces": sum(1 for pl in placements if pl["i"] == i),
                        "piece_size_mm": [round(float(v), 1) for v in np.ptp(np.vstack(pc.outers), 0) * s]})
    return {"pieces": len(placements), "warnings": warns, "designs": designs}
