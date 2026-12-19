import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from pysat.card import CardEnc, EncType
from pysat.solvers import Glucose3

CONFIG_PATH = Path("tametsi_config.json")
TEMPLATE_DIR = Path("tametsi_templates")
BOARD_PATH = Path("tametsi_board.json")
GLYPH = 32
FONT = cv2.FONT_HERSHEY_SIMPLEX
RADIUS = {"hex": 1.25, "square4": 1.2, "square8": 1.5}
LABEL_RE = re.compile(r"\d+|none|qmark|topo-(?:hex|square4|square8|r\d+(?:\.\d+)?)")

DEFAULT_CONFIG = {
    "tolerance": 20,  # colour difference still counted as the same fill colour
    "match_threshold": 0.1,  # max glyph distance (0 identical, 1 disjoint)
    "topology": "auto",  # auto = topology symbol, else geometry guess
    "radius": None,  # force a neighbour distance factor
    "roi": None,  # [x, y, w, h] only look here for cells
    "hud_region": [0.85, 0.05, 1.0, 0.4],  # fractions x0,y0,x1,y1 of the screen
    "numbers_count_down": True,
    "hint_reach": 1.0,  # max distance (in cell spacings) from a hint to its line
    "hidden": [],  # optional manual hidden colours (RGB list) overriding auto
    "revealed": None,  # RGB, remembered automatically
    "flagged": None,  # RGB, remembered automatically
}


# --------------------------------------------------------------------------- config / io
def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    return cfg


def save_config(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def load_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Cannot read image: {path}")
    return img


def rgb_of(bgr):
    return [int(round(v)) for v in np.asarray(bgr)[::-1]]


# --------------------------------------------------------------------------- palette
def fill_ratio(mask, contour):
    """Share of the area inside `contour` that is really mask (low for rings/borders)."""
    x, y, w, h = cv2.boundingRect(contour)
    m = np.zeros((h, w), np.uint8)
    cv2.drawContours(m, [(contour - np.array([x, y])).astype(np.int32)], -1, 255, -1)
    tot = cv2.countNonZero(m)
    return 0.0 if tot == 0 else cv2.countNonZero(m & mask[y : y + h, x : x + w]) / tot


def auto_colors(img, cfg):
    """Flat fill colours that form several solid, equally sized blobs (= cell colours)."""
    H, W = img.shape[:2]
    tol = max(6, cfg["tolerance"] // 2)  # stricter than detection: keeps similar greys apart
    q = (img >> 4).astype(np.int32)
    key = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    vals, counts = np.unique(key, return_counts=True)
    imgi = img.astype(np.int16)
    cands = []
    for idx in np.argsort(-counts)[:24]:
        if counts[idx] < 300:
            break
        bgr = np.median(img[key == vals[idx]], axis=0)
        if any(np.abs(bgr - c["seed"]).max() <= tol for c in cands):
            continue
        seed = bgr
        diff = np.abs(imgi - bgr.astype(np.int16)).max(axis=2)
        mask = ((diff <= tol) * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for c in contours:
            a = cv2.contourArea(c)
            if a < 100 or a > 0.05 * H * W:
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            if hull <= 0 or a / hull < 0.9 or fill_ratio(mask, c) < 0.55:
                continue
            blobs.append((a, c))
        if not blobs:
            continue
        med = float(np.median([a for a, _ in blobs]))
        good = [(a, c) for a, c in blobs if 0.75 * med <= a <= 1.33 * med]
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [c for _, c in good], -1, 255, -1)
        inside = (filled > 0) & (mask > 0)
        if not inside.any():
            continue
        cands.append({"seed": seed, "bgr": np.median(img[inside], axis=0), "n": len(good), "area": med, "contours": [c for _, c in good]})
    if not cands:
        return []
    cands.sort(key=lambda c: -c["n"])
    ref = cands[0]["area"]
    cands = [c for c in cands if 0.5 * ref <= c["area"] <= 2.0 * ref]
    return lattice_filter(cands)


def lattice_filter(cands):
    """Drop colours whose blobs are not packed like cells (UI buttons, icons, ...)."""
    pts = []
    for i, c in enumerate(cands):
        for cnt in c["contours"]:
            m = cv2.moments(cnt)
            if m["m00"]:
                pts.append((i, m["m10"] / m["m00"], m["m01"] / m["m00"]))
    if len(pts) < 3:
        return cands
    P = np.array([[x, y] for _, x, y in pts])
    d = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    unit = float(np.median(nn))
    keep = []
    for i, c in enumerate(cands):
        mine = [nn[k] for k, (ci, _, _) in enumerate(pts) if ci == i]
        if mine and np.mean([v <= 1.6 * unit for v in mine]) >= 0.5:
            keep.append(c)
    return keep


def is_grey(bgr):
    return float(np.max(bgr) - np.min(bgr)) <= 30


def detect_palette(img, cfg):
    """Roles: revealed = very dark grey, flagged = almost white, everything else
    (any hue, including medium greys) = a hidden-cell colour."""
    cands = auto_colors(img, cfg)
    bri = lambda c: float(c["bgr"].mean())
    greys = sorted([c for c in cands if is_grey(c["bgr"])], key=bri)
    revealed = greys[0] if greys and bri(greys[0]) < 90 else None
    flagged = greys[-1] if greys and bri(greys[-1]) > 200 else None
    hidden = []
    for c in sorted(cands, key=lambda c: -c["n"]):
        if c is revealed or c is flagged:
            continue
        if all(np.abs(c["bgr"] - h).max() > cfg["tolerance"] for h in hidden):  # merge shades of one colour
            hidden.append(c["bgr"])
    changed = False
    for key, found in (("revealed", revealed), ("flagged", flagged)):
        if found is not None and cfg[key] != rgb_of(found["bgr"]):
            cfg[key] = rgb_of(found["bgr"])
            changed = True
    if changed:
        save_config(cfg)
    toarr = lambda rgb: None if rgb is None else np.array(rgb[::-1], np.float64)
    if cfg["hidden"]:
        hidden = [toarr(c) for c in cfg["hidden"]]
    return {"hidden": hidden, "revealed": toarr(cfg["revealed"]), "flagged": toarr(cfg["flagged"])}


# --------------------------------------------------------------------------- cells / topology
def find_cells(img, cfg, palette):
    H, W = img.shape[:2]
    roi = np.full((H, W), 255, np.uint8)
    if cfg["roi"]:
        x, y, rw, rh = cfg["roi"]
        roi[:] = 0
        roi[y : y + rh, x : x + rw] = 255
    layers = [("hidden", k, col) for k, col in enumerate(palette["hidden"])]
    for st in ("revealed", "flagged"):
        if palette[st] is not None:
            layers.append((st, None, palette[st]))
    imgi = img.astype(np.int16)
    raw = []
    for state, k, col in layers:
        diff = np.abs(imgi - col.astype(np.int16)).max(axis=2)
        mask = ((diff <= cfg["tolerance"]) * 255).astype(np.uint8) & roi
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            m = cv2.moments(c)
            if area < 100 or m["m00"] == 0 or fill_ratio(mask, c) < 0.55:
                continue
            raw.append({"state": state, "color": k, "area": area, "contour": c, "x": m["m10"] / m["m00"], "y": m["m01"] / m["m00"]})
    if not raw:
        sys.exit("No cells found (is a puzzle visible? try --roi or adjust 'tolerance' in the config).")
    med = float(np.median([c["area"] for c in raw]))
    cells = [c for c in raw if 0.4 * med <= c["area"] <= 2.5 * med]
    cells.sort(key=lambda c: (round(c["y"]), c["x"]))
    for i, c in enumerate(cells):
        c["id"] = i
    return cells


def distance_matrix(cells):
    pts = np.array([[c["x"], c["y"]] for c in cells])
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return d


def geometry_topology(d, unit):
    n1 = (d <= unit * 1.15).sum(axis=1)
    n2 = (d <= unit * 1.5).sum(axis=1)
    if n1.max() >= 5:
        return "hex"
    return "square8" if n2.max() > n1.max() else "square4"


def topo_from_label(label):
    m = re.fullmatch(r"topo-(hex|square4|square8|r(\d+(?:\.\d+)?))", label or "")
    if not m:
        return None
    if m.group(2):
        return f"radius {m.group(2)}", float(m.group(2))
    return m.group(1), RADIUS[m.group(1)]


def set_neighbors(cells, d, unit, factor):
    for i, c in enumerate(cells):
        c["neighbors"] = [int(j) for j in np.where(d[i] <= unit * factor)[0]]


# --------------------------------------------------------------------------- glyphs
def normalize_glyph(crop):
    h, w = crop.shape
    s = (GLYPH - 4) / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((GLYPH, GLYPH), np.uint8)
    y0, x0 = (GLYPH - nh) // 2, (GLYPH - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = r
    return out


def ink_glyph(d, min_peak=6.0, frac=0.4, min_area=10):
    """d = 'distance from background' map. The ink threshold is relative to the strongest
    pixel, so a faint (exhausted) number gives the same shape as a bright one."""
    peak = float(d.max())
    if peak < min_peak:
        return None
    ink = d >= max(3.0, frac * peak)
    if ink.sum() < min_area:
        return None
    ys, xs = np.nonzero(ink)
    return normalize_glyph((ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] * 255).astype(np.uint8))


def glyph_dist(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    return 1.0 - float(np.minimum(a, b).sum() / max(np.maximum(a, b).sum(), 1.0))


def load_templates():
    out = []
    if TEMPLATE_DIR.exists():
        for p in sorted(TEMPLATE_DIR.glob("*.png")):
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                out.append((p.stem.split("__")[0], im))
    return out


def classify(g, templates, thr, margin=0.02):
    """Nearest label, or "?" if too far or two different labels are nearly tied."""
    best = {}
    for label, im in templates:
        d = glyph_dist(g, im)
        if d < best.get(label, 1.0):
            best[label] = d
    ranked = sorted(best.items(), key=lambda kv: kv[1])
    if not ranked or ranked[0][1] > thr:
        return "?"
    if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < margin:
        return "?"
    return ranked[0][0]


def parse_label(label):
    return int(label) if re.fullmatch(r"\d+", label) else None


def cell_glyph(img, cell):
    x, y, w, h = cv2.boundingRect(cell["contour"])
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [(cell["contour"] - np.array([x, y])).astype(np.int32)], -1, 255, -1)
    k3 = np.ones((3, 3), np.uint8)
    zero = dict(borderType=cv2.BORDER_CONSTANT, borderValue=0)  # default would not erode at the box edge
    inner = cv2.erode(mask, k3, iterations=max(2, int(0.15 * min(w, h))), **zero) > 0
    if inner.sum() < 20:
        return None
    patch = img[y : y + h, x : x + w].astype(np.float32)
    fill = np.median(patch[inner], axis=0)  # the cell's own fill colour
    d = np.where(inner, np.abs(patch - fill).max(axis=2), 0.0)
    # border / bevel residue always touches the edge of the inner area; digits never do
    vis = (d >= 5).astype(np.uint8)
    _, lab = cv2.connectedComponents(vis, connectivity=8)
    edge = inner & (cv2.erode(inner.astype(np.uint8), k3, **zero) == 0)
    bad = np.unique(lab[edge & (vis > 0)])
    keep = (vis > 0) & ~np.isin(lab, bad[bad > 0])
    return ink_glyph(np.where(keep, d, 0.0), min_area=max(10, 0.003 * cell["area"]))


def read_group(dsub, ink_sub, templates, thr):
    """Label a group of ink: whole shape first, then digit by digit for plain numbers."""
    masked = np.where(ink_sub, dsub, 0.0)
    g = ink_glyph(masked)
    if g is None:
        return None, ""
    lbl = classify(g, templates, thr)
    if lbl != "?":
        return g, lbl
    peak = float(masked.max())
    inkb = (ink_sub & (dsub >= max(3.0, 0.4 * peak))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inkb, connectivity=8)
    comps = sorted([i for i in range(1, n) if st[i, 4] >= 3], key=lambda i: st[i, 0])
    if len(comps) >= 2:
        digs = []
        for i in comps:
            bx, by, bw, bh = st[i, :4]
            gi = normalize_glyph(((lab[by : by + bh, bx : bx + bw] == i) * 255).astype(np.uint8))
            lab_i = classify(gi, templates, thr)
            if not re.fullmatch(r"\d", lab_i):
                break
            digs.append(lab_i)
        else:
            return g, "".join(digs)
    return g, "?"


# --------------------------------------------------------------------------- background / flags
def cell_footprint(shape, cells, unit):
    m = np.zeros(shape[:2], np.uint8)
    cv2.drawContours(m, [c["contour"] for c in cells], -1, 255, -1)
    r = max(3, int(0.22 * unit))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


def estimate_background(img, cmask, block=16):
    H, W = img.shape[:2]
    gh, gw = H // block + 1, W // block + 1
    grid = np.full((gh, gw, 3), np.nan, np.float32)
    for by in range(gh):
        for bx in range(gw):
            blk = img[by * block : (by + 1) * block, bx * block : (bx + 1) * block]
            free = ~cmask[by * block : (by + 1) * block, bx * block : (bx + 1) * block]
            if free.sum() > 0.2 * block * block:
                grid[by, bx] = np.median(blk[free], axis=0)
    glob = np.nanmedian(grid.reshape(-1, 3), axis=0)
    glob = np.where(np.isnan(glob), 0, glob)
    for k in range(3):
        ch = grid[..., k]
        ch[np.isnan(ch)] = glob[k]
    return cv2.resize(grid, (gw * block, gh * block), interpolation=cv2.INTER_NEAREST)[:H, :W]


def flag_border_color(img, cell, hidden, tol):
    """Index of the hidden colour that a flagged cell's border has (or None)."""
    if not hidden:
        return None
    x, y, w, h = cv2.boundingRect(cell["contour"])
    pad = 8
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(m, [(cell["contour"] - np.array([x0, y0])).astype(np.int32)], -1, 255, -1)
    k = np.ones((3, 3), np.uint8)
    ring = (cv2.dilate(m, k, iterations=4) > 0) & (cv2.dilate(m, k, iterations=1) == 0)
    px = img[y0:y1, x0:x1][ring].astype(np.int16)
    if len(px) == 0:
        return None
    counts = [int((np.abs(px - col.astype(np.int16)).max(axis=1) <= max(tol, 25)).sum()) for col in hidden]
    best = int(np.argmax(counts))
    return best if counts[best] >= 0.2 * len(px) else None


# --------------------------------------------------------------------------- HUD
def read_hud(img, bg, cfg, palette, cmask, templates, unit):
    """Per-colour remaining-mine counts and the topology symbol, top-right corner."""
    H, W = img.shape[:2]
    fx0, fy0, fx1, fy1 = cfg["hud_region"]
    x0, y0, x1, y1 = int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H)
    res = {"counts": {}, "topo_label": None, "unknown": [], "boxes": [], "icon_box": None}
    hidden = palette["hidden"]
    if not hidden:
        return res
    thr = cfg["match_threshold"]
    sbg = bg[y0:y1, x0:x1].astype(np.float32)
    p = img[y0:y1, x0:x1].astype(np.float32) - sbg
    free = ~cmask[y0:y1, x0:x1]
    mag = np.abs(p).max(axis=2)
    best_rel = np.full(mag.shape, 9.0, np.float32)
    best_k = np.full(mag.shape, -1, np.int32)
    alphas = []
    for k, col in enumerate(hidden):
        v = col.astype(np.float32) - sbg
        vmax = np.abs(v).max(axis=2)
        a = (p * v).sum(axis=2) / ((v * v).sum(axis=2) + 1e-6)
        resid = np.abs(p - a[..., None] * v).max(axis=2)
        rel = resid / (np.abs(a) * vmax + 8)
        ok = (a >= 0.12) & (a <= 2.0) & (rel <= 0.3) & (mag >= 6) & (vmax >= 30) & free
        upd = ok & (rel < best_rel)
        best_rel[upd] = rel[upd]
        best_k[upd] = k
        alphas.append(a)
    boxes = []

    sub_u8 = img[y0:y1, x0:x1]

    def colour_ok(lab, st, i, k):
        """The component's own (core) colour must be the cell colour k: this keeps the yellow
        topology icon and yellow line hints from being read as an orange number."""
        bx, by, bw, bh = (int(v) for v in st[i, :4])
        sel = lab[by : by + bh, bx : bx + bw] == i
        pix = sub_u8[by : by + bh, bx : bx + bw][sel].astype(np.float32)
        mg = mag[by : by + bh, bx : bx + bw][sel]
        col = np.median(pix[mg >= np.percentile(mg, 60)], axis=0)
        ref = hidden[k]
        if is_grey(ref):
            return is_grey(col)  # a grey group's number may be lighter than its cells
        return float(np.abs(col - ref).max()) <= 50

    def digit_comps(ink, k):
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        comps = [i for i in range(1, n) if st[i, 4] >= 4 and 5 <= st[i, 3] <= unit and st[i, 2] <= unit and colour_ok(lab, st, i, k)]
        if comps:  # digits of one number have similar heights
            mh = float(np.median([st[i, 3] for i in comps]))
            comps = [i for i in comps if 0.6 * mh <= st[i, 3] <= 1.6 * mh]
        return lab, st, sorted(comps, key=lambda i: st[i, 0])

    for k in range(len(hidden)):
        m = best_k == k
        res["counts"][k] = None
        if not m.any():
            continue
        a = alphas[k]
        # pass 1: find the digit-sized pieces; pass 2: set the ink threshold from those pixels only,
        # so stray matches elsewhere (UI edges of a similar hue) cannot thicken or thin the digits
        lab, st, comps = digit_comps((m & (a >= 0.4 * float(np.percentile(a[m], 90)))).astype(np.uint8), k)
        if not comps:
            continue
        keep = cv2.dilate(np.isin(lab, comps).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        mm = m & keep
        peak = float(np.percentile(a[mm], 95))
        lab, st, comps = digit_comps((mm & (a >= 0.4 * peak)).astype(np.uint8), k)
        digits, all_ok = [], bool(comps)
        for i in comps:
            bx, by, bw, bh = (int(v) for v in st[i, :4])
            g = normalize_glyph(((lab[by : by + bh, bx : bx + bw] == i) * 255).astype(np.uint8))
            lbl = classify(g, templates, thr)
            boxes.append((x0 + bx, y0 + by, bw, bh, k))
            if re.fullmatch(r"\d", lbl):
                digits.append(lbl)
            else:
                all_ok = False
                res["unknown"].append((g, f"HUD number, colour {k}"))
        if all_ok:
            res["counts"][k] = int("".join(digits))
    res["boxes"] = boxes
    if boxes:  # topology symbol: nearest blob above the numbers
        ytop = min(b[1] for b in boxes)
        xmin, xmax = min(b[0] for b in boxes), max(b[0] + b[2] for b in boxes)
        dh = float(np.median([b[3] for b in boxes]))
        tops = sorted({min(b[1] for b in boxes if b[4] == k) for k in set(b[4] for b in boxes)})
        pitch = float(np.median(np.diff(tops))) if len(tops) >= 2 else 3 * dh
        wy0, wy1 = max(0, int(ytop - 3.5 * pitch)), ytop - 2
        wx0, wx1 = max(0, int(xmin - 2 * unit)), min(W, int(xmax + 2 * unit))
        if wy1 > wy0 + 4:
            diff = np.abs(img.astype(np.float32) - bg.astype(np.float32)).max(axis=2)
            reg = np.zeros((H, W), bool)
            reg[wy0:wy1, wx0:wx1] = True
            raw = (diff >= 25) & reg & ~cmask
            if raw.sum() >= 10:
                kk = max(3, int(0.5 * dh)) | 1
                dil = cv2.dilate(raw.astype(np.uint8), np.ones((kk, kk), np.uint8))
                n, lab, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
                best = None
                for i in range(1, n):
                    w_, h_ = st[i, 2], st[i, 3]
                    if (raw & (lab == i)).sum() < 10 or not (0.3 * unit <= w_ <= 2.2 * unit and 0.3 * unit <= h_ <= 2.2 * unit):
                        continue
                    if best is None or st[i, 1] + st[i, 3] > st[best, 1] + st[best, 3]:
                        best = i
                if best is not None:
                    x, y, w, h = (int(v) for v in st[best, :4])
                    gm = (raw & (lab == best))[y : y + h, x : x + w]
                    g = ink_glyph(np.where(gm, diff[y : y + h, x : x + w], 0.0))
                    res["icon_box"] = (x, y, w, h)
                    if g is not None:
                        lbl = classify(g, templates, thr)
                        if lbl == "?":
                            res["unknown"].append((g, "topology symbol (top right)"))
                        elif lbl.startswith("topo-"):
                            res["topo_label"] = lbl
    return res


# --------------------------------------------------------------------------- line hints
def line_axes(cells, unit):
    """Straight-line directions of the lattice: [(unit vector, step length)]."""
    pts = {c["id"]: np.array([c["x"], c["y"]]) for c in cells}
    items = []
    for c in cells:
        for j in c["neighbors"]:
            v = pts[j] - pts[c["id"]]
            L = float(np.linalg.norm(v))
            if 0 < L <= 1.15 * unit:
                items.append((math.degrees(math.atan2(v[1], v[0])) % 180.0, L))
    items.sort()
    groups = []
    for a, L in items:
        if groups and a - groups[-1][-1][0] <= 6:
            groups[-1].append((a, L))
        else:
            groups.append([(a, L)])
    if len(groups) > 1 and groups[0][0][0] + 180 - groups[-1][-1][0] <= 6:
        wrap = [(a - 180, L) for a, L in groups.pop()]
        groups[0] = wrap + groups[0]
    axes = []
    for g in groups:
        ang = math.radians(float(np.mean([a for a, _ in g])))
        axes.append((np.array([math.cos(ang), math.sin(ang)]), float(np.median([L for _, L in g]))))
    return axes


def read_hints(img, bg, cfg, cells, unit, cmask, exclude, templates):
    H, W = img.shape[:2]
    thr = cfg["match_threshold"]
    diff = np.abs(img.astype(np.float32) - bg.astype(np.float32)).max(axis=2)
    seeds = np.full((H, W), 255, np.uint8)
    for c in cells:
        seeds[min(H - 1, int(c["y"])), min(W - 1, int(c["x"]))] = 0
    near = cv2.distanceTransform(seeds, cv2.DIST_L2, 3) <= 3.5 * unit
    ink = (diff >= 10) & ~cmask & near & ~exclude
    k = max(3, int(0.12 * unit)) | 1
    dil = cv2.dilate(ink.astype(np.uint8), np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    hints, unknown, skipped = [], [], []
    groups = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        if h < 0.08 * unit or h > 0.9 * unit or w > 1.6 * unit:
            continue
        gm = ((lab == i) & ink)[y : y + h, x : x + w]
        if gm.sum() >= 10:
            groups.append((x, y, w, h, gm))
    med_h = float(np.median([g[3] for g in groups])) if len(groups) >= 3 else None
    for x, y, w, h, gm in groups:
        if med_h and h > 1.35 * med_h:  # two overlapping hints merged into one blob
            skipped.append(f"hint blob near ({x + w // 2},{y + h // 2}) looks like overlapping hints; ignored")
            continue
        g, lbl = read_group(diff[y : y + h, x : x + w], gm, templates, thr)
        if g is None or lbl in ("none", "qmark"):
            continue
        if lbl == "?":
            unknown.append((g, f"line hint near ({x + w // 2},{y + h // 2})"))
        hints.append({"x": x + w / 2.0, "y": y + h / 2.0, "label": lbl, "box": (x, y, w, h)})
    return hints, unknown, skipped


def attach_hints(hints, cells, unit, reach):
    axes = line_axes(cells, unit)
    P = np.array([[c["x"], c["y"]] for c in cells])
    ids = [c["id"] for c in cells]
    for h in hints:
        h["candidates"] = []
        p = np.array([h["x"], h["y"]])
        found = {}
        for u0, step in axes:
            for s in (1, -1):
                u = u0 * s
                rel = p - P
                along = -(rel @ u)  # how far behind the cell the hint sits
                perp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
                ok = (along >= 0.3 * step) & (along <= reach * step) & (perp <= 0.5 * step)
                for ci in np.nonzero(ok)[0]:
                    ghost = P[ci] - step * u
                    if np.min(np.linalg.norm(P - ghost, axis=1)) < 0.4 * step:
                        continue  # not the first cell of its line
                    v = P - P[ci]
                    t = v @ u
                    q = np.abs(v[:, 0] * u[1] - v[:, 1] * u[0])
                    line = tuple(sorted(ids[m] for m in np.nonzero((t >= -0.1 * step) & (q <= 0.3 * step))[0]))
                    gd = float(np.linalg.norm(p - ghost))
                    found[line] = min(found.get(line, 1e9), gd)
        if found:
            best = min(found.values())
            h["candidates"] = [list(l) for l, gd in found.items() if gd <= best + 0.35 * unit]


# --------------------------------------------------------------------------- scan pipeline
def scan(img, cfg, templates):
    palette = detect_palette(img, cfg)
    if palette["revealed"] is None and not palette["hidden"]:
        sys.exit("Could not find any cells. Is a puzzle visible in the screenshot?")
    cells = find_cells(img, cfg, palette)
    d = distance_matrix(cells)
    unit = float(np.median(d.min(axis=1)))
    cmask = cell_footprint(img.shape, cells, unit)
    bg = estimate_background(img, cmask)
    thr = cfg["match_threshold"]
    warnings, unknown = [], []

    for c in cells:
        c["color"] = c["color"] if c["state"] == "hidden" else None
        if c["state"] == "flagged":
            c["color"] = flag_border_color(img, c, palette["hidden"], cfg["tolerance"])
    if palette["flagged"] is None:
        warnings.append("no flagged (light grey) cells seen yet - flag one cell once so the colour is learned")

    hud = read_hud(img, bg, cfg, palette, cmask, templates, unit)
    unknown += hud["unknown"]

    topo = None
    if cfg["radius"]:
        topo = (f"radius {cfg['radius']}", float(cfg["radius"]), "config")
    elif cfg["topology"] != "auto":
        topo = (cfg["topology"], RADIUS[cfg["topology"]], "config")
    elif hud["topo_label"]:
        name, factor = topo_from_label(hud["topo_label"])
        topo = (name, factor, "symbol")
    if topo is None:
        name = geometry_topology(d, unit)
        topo = (name, RADIUS[name], "geometry guess (topology symbol not learned yet)")
    set_neighbors(cells, d, unit, topo[1])

    for c in cells:
        c["glyph"], c["label"] = None, ""
        if c["state"] == "revealed":
            g = cell_glyph(img, c)
            if g is not None:
                c["glyph"], c["label"] = g, classify(g, templates, thr)
                if c["label"] == "?":
                    unknown.append((g, f"cell #{c['id']}"))

    exclude = np.zeros(img.shape[:2], bool)
    for bx, by, bw, bh, _ in hud["boxes"]:
        exclude[max(0, by - 6) : by + bh + 6, max(0, bx - 6) : bx + bw + 6] = True
    if hud["icon_box"]:
        bx, by, bw, bh = hud["icon_box"]
        exclude[max(0, by - 6) : by + bh + 6, max(0, bx - 6) : bx + bw + 6] = True
    hints, unk2, skipped = read_hints(img, bg, cfg, cells, unit, cmask, exclude, templates)
    unknown += unk2
    warnings += skipped
    attach_hints(hints, cells, unit, cfg["hint_reach"])
    return {"cells": cells, "unit": unit, "topo": topo, "palette": palette, "hud": hud, "hints": hints, "unknown": unknown, "warnings": warnings}


def to_board(S, cfg):
    warnings = list(S["warnings"])
    cells_out = []
    for c in S["cells"]:
        label, clue = c["label"], None
        if c["state"] == "revealed" and label not in ("", "none", "qmark"):
            p = parse_label(label)
            if label == "?":
                warnings.append(f"cell #{c['id']} at ({c['x']:.0f},{c['y']:.0f}): unrecognised symbol (run `learn`)")
            elif p is not None:
                clue = {"n": p}
            else:
                warnings.append(f"cell #{c['id']}: label '{label}' is not a clue; ignored")
        cells_out.append({"id": c["id"], "x": round(c["x"], 1), "y": round(c["y"], 1), "state": c["state"], "color": c["color"], "label": label, "clue": clue, "neighbors": c["neighbors"]})
    colors = [{"id": k, "rgb": rgb_of(col), "remaining": S["hud"]["counts"].get(k)} for k, col in enumerate(S["palette"]["hidden"])]
    for col in colors:
        if col["remaining"] is None:
            warnings.append(f"colour {col['id']} (RGB {col['rgb']}): HUD count not read (symbol unknown or hidden)")
    hints_out = []
    for h in S["hints"]:
        p = parse_label(h["label"]) if h["label"] != "?" else None
        if h["label"] == "?":
            warnings.append(f"line hint near ({h['x']:.0f},{h['y']:.0f}): unrecognised symbol (run `learn`)")
        elif p is None:
            continue
        elif not h["candidates"]:
            warnings.append(f"hint {h['label']} at ({h['x']:.0f},{h['y']:.0f}) is not next to any line; ignored")
        else:
            hints_out.append({"x": round(h["x"], 1), "y": round(h["y"], 1), "label": h["label"], "n": p, "candidates": h["candidates"]})
    board = {"settings": {"numbers_count_down": cfg["numbers_count_down"]}, "colors": colors, "cells": cells_out, "hints": hints_out, "extra": []}
    return board, warnings


# --------------------------------------------------------------------------- solver
class Model:
    """One boolean per hidden/flagged cell (True = mine). Revealed cells are safe."""

    def __init__(self, board):
        self.cells = {c["id"]: c for c in board["cells"]}
        self.var = {}
        for i, c in self.cells.items():
            if c["state"] in ("hidden", "flagged"):
                self.var[i] = len(self.var) + 1
        self.top = len(self.var)
        self.sat = Glucose3()
        self.sels = []
        self.warnings = []
        self.stats = {"clues": 0, "hints": 0, "ambiguous": 0, "colours": 0}
        down = board.get("settings", {}).get("numbers_count_down", True)
        flagged = {i for i, c in self.cells.items() if c["state"] == "flagged"}
        orig = lambda n, ids: n + sum(1 for i in ids if i in flagged) if down else n

        for c in board["cells"]:
            cl = c.get("clue")
            if cl and c["state"] == "revealed":
                ids = c["neighbors"]
                self.add(f"cell #{c['id']} clue {cl['n']}", [(ids, orig(cl["n"], ids))])
                self.stats["clues"] += 1
        for h in board.get("hints", []):
            cands = [(ids, orig(h["n"], ids)) for ids in h["candidates"]]
            self.add(f"line hint {h['n']} near ({h['x']:.0f},{h['y']:.0f})" f" [{len(cands)} candidate line(s)]", cands)
            self.stats["hints"] += 1
            self.stats["ambiguous"] += len(cands) > 1
        unknown_flag = any(c["state"] == "flagged" and c.get("color") is None for c in board["cells"])
        for col in board.get("colors", []):
            if col.get("remaining") is None:
                continue
            if unknown_flag and down:
                self.warnings.append("a flag's original colour could not be read: colour counts skipped")
                break
            ids = [i for i, c in self.cells.items() if c.get("color") == col["id"] and c["state"] in ("hidden", "flagged")]
            self.add(f"colour {col['id']} count {col['remaining']}", [(ids, orig(col["remaining"], ids))])
            self.stats["colours"] += 1
        for k, e in enumerate(board.get("extra", [])):
            self.add(f"extra constraint #{k}", [(e["cells"], e["n"])])

    def _count(self, lits, n, g):
        add = self.sat.add_clause
        if n < 0 or n > len(lits):
            add([-g])
        elif n == 0:
            for l in lits:
                add([-l, -g])
        elif n == len(lits):
            for l in lits:
                add([l, -g])
        else:
            cnf = CardEnc.equals(lits=lits, bound=n, top_id=self.top, encoding=EncType.seqcounter)
            self.top = max(self.top, cnf.nv)
            for cl in cnf.clauses:
                add(cl + [-g])

    def _one(self, ids, n, g):
        self._count([self.var[c] for c in ids if c in self.var], n, g)

    def add(self, desc, cands):
        """cands: list of (cell ids, n); exactly one of them has to hold."""
        self.top += 1
        sel = self.top
        self.sels.append((sel, desc))
        if len(cands) == 1:
            guards = [sel]
        else:
            guards = []
            for _ in cands:
                self.top += 1
                guards.append(self.top)
            self.sat.add_clause([-sel] + guards)
        for (ids, n), g in zip(cands, guards):
            self._one(ids, n, g)

    def solve(self, extra=()):
        return self.sat.solve(assumptions=[s for s, _ in self.sels] + list(extra))

    def conflict(self):
        core = set(self.sat.get_core() or [])
        return [d for s, d in self.sels if s in core]

    def deduce(self):
        if not self.solve():
            return None
        base = {l for l in self.sat.get_model() if l > 0}
        safe, mines, both = [], [], set()
        for cid, v in self.var.items():
            if v in both:
                continue
            is_mine = v in base
            if self.solve([-v if is_mine else v]):
                m = {l for l in self.sat.get_model() if l > 0}
                both.add(v)
                both.update(v2 for v2 in self.var.values() if (v2 in m) != (v2 in base))
            else:
                (mines if is_mine else safe).append(cid)
        return safe, mines


def run_solver(board, image=None, out_png="tametsi_result.png"):
    model = Model(board)
    cells = model.cells
    states = [c["state"] for c in cells.values()]
    s = model.stats
    print(f"Board: {len(cells)} cells ({states.count('hidden')} hidden, {states.count('flagged')} flagged, " f"{states.count('revealed')} revealed)")
    print(f"Constraints: {s['clues']} cell clues, {s['hints']} line hints ({s['ambiguous']} ambiguous), " f"{s['colours']} colour counts")
    for w in model.warnings:
        print("warning:", w)
    res = model.deduce()
    if res is None:
        print("\nCONTRADICTION: the clues cannot all be true - probably a misread symbol or a misplaced hint.")
        print("Constraints in the conflict (check these on tametsi_scan.png):")
        for d in model.conflict():
            print("   -", d)
        return None
    safe, mines = res
    pos = lambda i: f"#{i} ({cells[i]['x']:.0f},{cells[i]['y']:.0f})"
    wrong_flags = [i for i in safe if cells[i]["state"] == "flagged"]
    safe = [i for i in safe if cells[i]["state"] != "flagged"]
    new_mines = [i for i in mines if cells[i]["state"] != "flagged"]
    print()
    if wrong_flags:
        print("WRONG FLAGS (these cells are safe): " + ", ".join(pos(i) for i in wrong_flags))
    hid_nb = lambda i: sum(cells[j]["state"] != "revealed" for j in cells[i]["neighbors"])
    safe.sort(key=lambda i: -hid_nb(i))
    print("Forced SAFE (reveal):", ", ".join(pos(i) for i in safe) or "none")
    print("Forced MINES (flag): ", ", ".join(pos(i) for i in new_mines) or "none")
    if wrong_flags:
        print(f"\nNEXT MOVE: remove the wrong flag on cell {pos(wrong_flags[0])}")
    elif safe:
        print(f"\nNEXT MOVE: reveal cell {pos(safe[0])}")
    elif new_mines:
        print(f"\nNEXT MOVE: flag cell {pos(new_mines[0])} as a mine")
    else:
        print("\nNo forced move found. Either a symbol was misread, a hint wasn't recognised, " "or the board is done.")
    if image is not None:
        out = image.copy()
        for i, col in [(i, (0, 220, 0)) for i in safe + wrong_flags] + [(i, (0, 0, 230)) for i in new_mines]:
            p = (int(cells[i]["x"]), int(cells[i]["y"]))
            cv2.circle(out, p, 9, col, -1)
            cv2.circle(out, p, 10, (0, 0, 0), 1)
        first = (wrong_flags or safe or new_mines or [None])[0]
        if first is not None:
            cv2.circle(out, (int(cells[first]["x"]), int(cells[first]["y"])), 16, (0, 255, 255), 2)
        cv2.imwrite(out_png, out)
        print(f"(overlay written to {out_png}: green = reveal, red = mine, yellow ring = suggestion)")
    return safe, new_mines


# --------------------------------------------------------------------------- commands
def draw_scan(img, S, path="tametsi_scan.png"):
    out = img.copy()
    colors = {"hidden": (255, 160, 0), "revealed": (0, 200, 0), "flagged": (0, 140, 255)}
    for c in S["cells"]:
        p = (int(c["x"]), int(c["y"]))
        cv2.drawContours(out, [c["contour"]], -1, colors[c["state"]], 1)
        cv2.putText(out, str(c["id"]), (p[0] - 8, p[1] + 14), FONT, 0.3, (255, 0, 255), 1)
        if c["label"]:
            cv2.putText(out, c["label"], (p[0] - 8, p[1] - 4), FONT, 0.4, (0, 0, 255), 1)
        if c["state"] == "flagged" and c["color"] is not None:
            cv2.putText(out, f"f{c['color']}", (p[0] - 8, p[1] + 4), FONT, 0.35, (0, 100, 255), 1)
    for bx, by, bw, bh, k in S["hud"]["boxes"]:
        cv2.rectangle(out, (bx - 1, by - 1), (bx + bw + 1, by + bh + 1), (0, 255, 255), 1)
    for k, n in S["hud"]["counts"].items():
        bs = [b for b in S["hud"]["boxes"] if b[4] == k]
        if bs:
            cv2.putText(out, f"c{k}={n}", (max(b[0] + b[2] for b in bs) + 6, bs[0][1] + bs[0][3]), FONT, 0.45, (0, 255, 255), 1)
    if S["hud"]["icon_box"]:
        x, y, w, h = S["hud"]["icon_box"]
        cv2.rectangle(out, (x - 2, y - 2), (x + w + 2, y + h + 2), (255, 255, 0), 1)
        cv2.putText(out, S["hud"]["topo_label"] or "topo?", (x - 70, y + h), FONT, 0.4, (255, 255, 0), 1)
    P = {c["id"]: (int(c["x"]), int(c["y"])) for c in S["cells"]}
    for h in S["hints"]:
        x, y, w, hh = h["box"]
        cv2.rectangle(out, (x - 1, y - 1), (x + w + 1, y + hh + 1), (255, 0, 255), 1)
        cv2.putText(out, h["label"], (x, y - 3), FONT, 0.4, (255, 0, 255), 1)
        for line in h["candidates"]:
            first = min(line, key=lambda i: math.dist(P[i], (h["x"], h["y"])))
            cv2.line(out, (int(h["x"]), int(h["y"])), P[first], (255, 0, 255), 1)
    cv2.imwrite(path, out)


def do_scan(path):
    cfg = load_config()
    img = load_image(path)
    S = scan(img, cfg, load_templates())
    board, warnings = to_board(S, cfg)
    BOARD_PATH.write_text(json.dumps(board))
    draw_scan(img, S)
    st = [c["state"] for c in S["cells"]]
    print(f"Scanned {len(S['cells'])} cells ({st.count('hidden')} hidden in {len(S['palette']['hidden'])} colours, " f"{st.count('flagged')} flagged, {st.count('revealed')} revealed), spacing ~{S['unit']:.1f}px")
    print(f"Neighbourhood: {S['topo'][0]} (from {S['topo'][2]})")
    counts = ", ".join(f"c{k}={v}" for k, v in S["hud"]["counts"].items())
    print(f"HUD colour counts: {counts or 'none found'};  line hints found: {len(S['hints'])}")
    print(f"-> {BOARD_PATH}, tametsi_scan.png")
    for w in warnings:
        print("warning:", w)
    return img, board


def cmd_scan(a):
    do_scan(a.image)


def cmd_next(a):
    img, board = do_scan(a.image)
    print()
    run_solver(board, img)


def cmd_solve(a):
    board = json.loads(Path(a.board).read_text())
    run_solver(board, cv2.imread(a.image) if a.image else None)


def cmd_learn(a):
    cfg, templates = load_config(), load_templates()
    clusters = []
    for path in a.images:
        S = scan(load_image(path), cfg, templates)
        for g, ctx in S["unknown"]:
            for cl in clusters:
                if glyph_dist(cl["g"], g) <= cfg["match_threshold"] / 2:
                    cl["n"] += 1
                    break
            else:
                clusters.append({"g": g, "n": 1, "ctx": ctx})
    if not clusters:
        print("Nothing new to learn: every symbol on these screenshots is already known.")
        return
    cols, tile = 8, 80
    rows = math.ceil(len(clusters) / cols)
    sheet = np.zeros((rows * 96, cols * tile, 3), np.uint8)
    for i, cl in enumerate(clusters):
        r, c = divmod(i, cols)
        big = cv2.cvtColor(cv2.resize(cl["g"], (64, 64), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        sheet[r * 96 + 4 : r * 96 + 68, c * tile + 8 : c * tile + 72] = big
        cv2.putText(sheet, f"#{i} x{cl['n']}", (c * tile + 8, r * 96 + 86), FONT, 0.45, (0, 255, 255), 1)
    cv2.imwrite("tametsi_glyphs.png", sheet)
    print(f"{len(clusters)} unknown symbol(s). Open tametsi_glyphs.png and label them.")
    print("Labels: 3 (any number) | qmark (the ?) | none | topo-hex / topo-square8 / topo-square4 / " "topo-r2.3 | empty = skip")
    TEMPLATE_DIR.mkdir(exist_ok=True)
    for i, cl in enumerate(clusters):
        while True:
            label = input(f"label for #{i} (seen in: {cl['ctx']}): ").strip()
            if label == "" or LABEL_RE.fullmatch(label):
                break
            print("  invalid label")
        if label:
            k = len(list(TEMPLATE_DIR.glob(f"{label}__*.png")))
            cv2.imwrite(str(TEMPLATE_DIR / f"{label}__{k}.png"), cl["g"])
    print(f"Templates saved in {TEMPLATE_DIR}/")


def main():
    ap = argparse.ArgumentParser(description="Tametsi next-move helper (see the file docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("learn", help="teach it the numbers / symbols (typed labels)")
    p.add_argument("images", nargs="+")
    p.set_defaults(f=cmd_learn)
    p = sub.add_parser("scan", help="screenshot -> tametsi_board.json")
    p.add_argument("image")
    p.set_defaults(f=cmd_scan)
    p = sub.add_parser("next", help="screenshot -> next move")
    p.add_argument("image")
    p.set_defaults(f=cmd_next)
    p = sub.add_parser("solve", help="board json -> next move")
    p.add_argument("board", nargs="?", default=str(BOARD_PATH))
    p.add_argument("--image")
    p.set_defaults(f=cmd_solve)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
