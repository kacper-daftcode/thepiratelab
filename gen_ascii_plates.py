#!/usr/bin/env python3
"""Generate the archival ASCII plates for thepiratelab.com.

The hero plate ("The Flying Dutchman") is rendered procedurally:

  1. A three-masted ship is modelled in a 228 x 100 character design space and
     rasterised into supersampled luminance / material buffers (square pixels,
     12 x 20 px per character cell) with a painter's algorithm.
  2. Tonal surfaces (sails, hull, spars) become density-ramp glyphs, thin
     rigging becomes direction-aware line glyphs (| / \\ _ . - ' "), and the
     sea, reflections and lantern light are composed at cell level.
  3. Each plate is emitted as plain text plus a tiny per-cell colour map (PNG),
     which the site paints through the glyphs with `background-clip: text`.

Everything is deterministic (fixed seeds) and needs only numpy + Pillow.

Usage:
  python3 gen_ascii_plates.py            # writes assets/plates.json
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import random
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Design space: every coordinate below is expressed in character cells of the
# full-size plate (column, row). Smaller plates rescale the same scene.
DESIGN_COLS = 228.0
DESIGN_ROWS = 100.0
WATERLINE = 79.0

SX, SY = 12, 20  # supersampling: pixels per character cell (0.6 : 1 aspect)

MAT_SAIL, MAT_WOOD, MAT_RIG, MAT_FLAG, MAT_GLOW, MAT_SEA, MAT_STAR = 1, 2, 3, 4, 5, 6, 7

# Density ramps, ordered by ink coverage measured in IBM Plex Mono.
RAMP_SAIL = " .:-=+*#%@"
RAMP_WOOD = " .:-=#HM"
RAMP_FLAG = " .:;+*x%#"
PLATEAU_SAIL = "#%&0@"  # near-equal density: texture for the brightest cloth

# Colour ramps: luminance (0..1) -> RGB, piecewise linear.
COLOR_RAMPS: dict[int, list[tuple[float, tuple[int, int, int]]]] = {
    MAT_SAIL: [
        (0.00, (48, 57, 48)),
        (0.28, (100, 113, 96)),
        (0.55, (160, 172, 148)),
        (0.78, (214, 213, 194)),
        (1.00, (250, 245, 232)),
    ],
    MAT_WOOD: [
        (0.00, (46, 37, 28)),
        (0.35, (104, 85, 61)),
        (0.70, (171, 145, 104)),
        (1.00, (232, 211, 166)),
    ],
    MAT_RIG: [(0.00, (52, 59, 51)), (1.00, (152, 160, 143))],
    MAT_FLAG: [(0.00, (70, 30, 25)), (0.60, (150, 70, 56)), (1.00, (196, 104, 82))],
    MAT_GLOW: [(0.00, (176, 140, 84)), (1.00, (255, 231, 170))],
    MAT_SEA: [(0.00, (34, 41, 37)), (0.55, (84, 96, 88)), (1.00, (140, 152, 140))],
    MAT_STAR: [(0.00, (70, 78, 68)), (1.00, (214, 208, 190))],
}


def ramp_color(mat: int, lum: float) -> tuple[int, int, int]:
    stops = COLOR_RAMPS[mat]
    lum = max(0.0, min(1.0, lum))
    for (l0, c0), (l1, c1) in zip(stops, stops[1:]):
        if lum <= l1:
            f = (lum - l0) / max(1e-6, l1 - l0)
            return tuple(int(round(a + (b - a) * f)) for a, b in zip(c0, c1))  # type: ignore[return-value]
    return stops[-1][1]


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Canvas:
    """Supersampled painter's-algorithm canvas addressed in design cells."""

    def __init__(self, cols: int, rows: int, seed: int = 7) -> None:
        self.cols, self.rows = cols, rows
        self.W, self.H = cols * SX, rows * SY
        self.kx = cols / DESIGN_COLS * SX  # px per design column
        self.ky = rows / DESIGN_ROWS * SY  # px per design row
        self.fill_lum = np.zeros((self.H, self.W), np.float32)
        self.fill_mat = np.zeros((self.H, self.W), np.uint8)
        self.line_cov = np.zeros((self.H, self.W), np.float32)
        self.line_c2 = np.zeros((self.H, self.W), np.float32)  # cos(2*theta)
        self.line_s2 = np.zeros((self.H, self.W), np.float32)  # sin(2*theta)
        self.line_lum = np.zeros((self.H, self.W), np.float32)
        self.line_mat = np.zeros((self.H, self.W), np.uint8)
        self.rng = np.random.default_rng(seed)

    # -- coordinate helpers -------------------------------------------------
    def _bbox(self, c0: float, r0: float, c1: float, r1: float) -> tuple[int, int, int, int]:
        x0 = max(0, int(math.floor(c0 * self.kx)) - 2)
        y0 = max(0, int(math.floor(r0 * self.ky)) - 2)
        x1 = min(self.W, int(math.ceil(c1 * self.kx)) + 2)
        y1 = min(self.H, int(math.ceil(r1 * self.ky)) + 2)
        return x0, y0, x1, y1

    def _grid(self, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = bbox
        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5) / self.kx
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) / self.ky
        return np.meshgrid(xs, ys)

    def noise(self, shape: tuple[int, int], cells: float) -> np.ndarray:
        """Smooth value noise in [-1, 1] with features ~`cells` design columns wide."""
        h, w = shape
        gw = max(2, int(w / max(1.0, cells * self.kx)) + 2)
        gh = max(2, int(h / max(1.0, cells * self.kx)) + 2)
        small = (self.rng.random((gh, gw)) * 255).astype(np.uint8)
        img = Image.fromarray(small, "L").resize((w, h), Image.BICUBIC)
        return np.asarray(img, dtype=np.float32) / 127.5 - 1.0

    # -- fills --------------------------------------------------------------
    def fill(
        self,
        box: tuple[float, float, float, float],
        fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        mat: int,
    ) -> None:
        """Paint `fn(C, R) -> (mask, lum)` evaluated on pixel centres inside `box`."""
        bbox = self._bbox(*box)
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return
        C, R = self._grid(bbox)
        mask, lum = fn(C, R)
        lum = np.clip(lum, 0.0, 1.0).astype(np.float32)
        self.fill_lum[y0:y1, x0:x1][mask] = lum[mask] if lum.shape == mask.shape else lum
        self.fill_mat[y0:y1, x0:x1][mask] = mat
        self.line_cov[y0:y1, x0:x1][mask] = 0.0  # occlude rigging drawn earlier

    def poly_mask(self, pts: list[tuple[float, float]]) -> tuple[tuple[int, int, int, int], np.ndarray]:
        cs = [p[0] for p in pts]
        rs = [p[1] for p in pts]
        bbox = self._bbox(min(cs), min(rs), max(cs), max(rs))
        x0, y0, x1, y1 = bbox
        img = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
        ImageDraw.Draw(img).polygon([(c * self.kx - x0, r * self.ky - y0) for c, r in pts], fill=255)
        return bbox, np.asarray(img) > 0

    def fill_poly(
        self,
        pts: list[tuple[float, float]],
        mat: int,
        lum: float | Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        bbox, mask = self.poly_mask(pts)
        x0, y0, x1, y1 = bbox
        if not mask.any():
            return
        if callable(lum):
            C, R = self._grid(bbox)
            lum_arr = np.clip(lum(C, R), 0.0, 1.0).astype(np.float32)
            self.fill_lum[y0:y1, x0:x1][mask] = lum_arr[mask]
        else:
            self.fill_lum[y0:y1, x0:x1][mask] = lum
        self.fill_mat[y0:y1, x0:x1][mask] = mat
        self.line_cov[y0:y1, x0:x1][mask] = 0.0

    def erase(self, pts: list[tuple[float, float]]) -> None:
        bbox, mask = self.poly_mask(pts)
        x0, y0, x1, y1 = bbox
        self.fill_mat[y0:y1, x0:x1][mask] = 0
        self.fill_lum[y0:y1, x0:x1][mask] = 0.0
        self.line_cov[y0:y1, x0:x1][mask] = 0.0

    # -- lines --------------------------------------------------------------
    def line(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        width: float = 0.24,
        mat: int = MAT_RIG,
        lum: float = 0.5,
    ) -> None:
        """Stroke a thin line (width in rows). Lines carry their orientation."""
        w_px = max(1.0, width * self.ky)
        pad = w_px / self.kx + 0.5
        bbox = self._bbox(min(p0[0], p1[0]) - pad, min(p0[1], p1[1]) - pad, max(p0[0], p1[0]) + pad, max(p0[1], p1[1]) + pad)
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        a = (p0[0] * self.kx - x0, p0[1] * self.ky - y0)
        b = (p1[0] * self.kx - x0, p1[1] * self.ky - y0)
        ImageDraw.Draw(img).line([a, b], fill=255, width=int(round(w_px)))
        mask = np.asarray(img) > 0
        theta = math.atan2(-(b[1] - a[1]), b[0] - a[0])
        self.line_cov[y0:y1, x0:x1][mask] = 1.0
        self.line_c2[y0:y1, x0:x1][mask] = math.cos(2 * theta)
        self.line_s2[y0:y1, x0:x1][mask] = math.sin(2 * theta)
        self.line_lum[y0:y1, x0:x1][mask] = lum
        self.line_mat[y0:y1, x0:x1][mask] = mat

    def polyline(self, pts: list[tuple[float, float]], **kw: Any) -> None:
        for a, b in zip(pts, pts[1:]):
            self.line(a, b, **kw)


# ---------------------------------------------------------------------------
# The ship
# ---------------------------------------------------------------------------

def sheer(c: np.ndarray | float) -> np.ndarray | float:
    """Row of the main wale: lowest amidships, sweeping up to stern and bow."""
    d = (np.asarray(c, dtype=np.float32) - 100.0) / 70.0
    return 70.0 - np.where(d < 0, 7.0, 4.0) * d * d


def _mast(x_base: float, r_base: float, rake: float) -> Callable[[Any], Any]:
    """Mast centreline: column as a function of row (raked aft towards the top)."""
    return lambda r: x_base - rake * (r_base - r)


def _sail_shade(s: np.ndarray, t: np.ndarray, seams: int, reefs: tuple[float, ...], wrinkle: np.ndarray, bright: float) -> np.ndarray:
    # Cylinder-like volume: brightest ~64% across, falling into deep shade at the luff.
    cyl = np.cos((s - 0.64) * 2.5)
    lum = 0.12 + 0.88 * np.clip(cyl, 0.0, 1.0) ** 1.35
    lum *= 1.0 - 0.34 * t ** 1.5                               # darker towards the foot
    lum *= 0.55 + 0.45 * smoothstep(0.0, 0.12, t)              # shadow under the yard
    lum *= 0.92 + 0.08 * np.sin(np.pi * t)                     # belly
    if seams:
        f = (s * seams) % 1.0
        lum *= 1.0 - 0.22 * np.exp(-(((f - 0.5) / 0.085) ** 2))
    for tb in reefs:
        lum *= 1.0 - 0.24 * np.exp(-(((t - tb) / 0.018) ** 2))
    lum *= 1.0 + 0.07 * wrinkle
    return lum * bright


def square_sail(
    cv: Canvas,
    mast: Callable[[Any], Any],
    r_top: float,
    r_bot: float,
    hw_top: float,
    hw_bot: float,
    *,
    off: float = 2.6,
    bulge: float = 4.0,
    bright: float = 1.0,
    seams: int = 8,
    reefs: tuple[float, ...] = (),
    roach: float = 1.2,
) -> None:
    """A wind-filled square sail seen in profile: hollow luff, full leech, arched foot."""
    left = mast(r_bot) + off - max(hw_top, hw_bot) - 1.0
    right = mast(r_top) + off + max(hw_top, hw_bot) + bulge + 1.0

    def fn(C: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = (R - r_top) / (r_bot - r_top)
        tc = np.clip(t, 0.0, 1.0)
        arc = np.sin(np.pi * tc ** 0.85)
        cx = mast(R) + off
        hw = hw_top + (hw_bot - hw_top) * tc
        xl = cx - hw + bulge * 0.42 * arc
        xr = cx + hw + bulge * arc
        s = (C - xl) / (xr - xl)
        sc = np.clip(s, 0.0, 1.0)
        foot = r_bot - roach * np.sin(np.pi * sc)
        mask = (t >= 0.0) & (s >= 0.0) & (s <= 1.0) & (R <= foot)
        wr = cv.noise(C.shape, 5.0)
        return mask, _sail_shade(sc, tc, seams, reefs, wr, bright)

    cv.fill((left, r_top, right, r_bot), fn, MAT_SAIL)
    cx = mast(r_top) + off
    cv.line((cx - hw_top - 1.3, r_top), (cx + hw_top + 1.5, r_top), width=0.62, mat=MAT_WOOD, lum=0.78)


def tri_sail(
    cv: Canvas,
    head: tuple[float, float],
    tack: tuple[float, float],
    clew: tuple[float, float],
    *,
    bright: float = 0.9,
    hollow: float = 0.20,
) -> None:
    """Fore-and-aft triangular sail; luff = head->tack, hollow leech = head->clew."""
    cs = [head[0], tack[0], clew[0]]
    rs = [head[1], tack[1], clew[1]]
    (x1, y1), (x2, y2), (x3, y3) = head, tack, clew
    det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)

    def fn(C: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b_head = ((y2 - y3) * (C - x3) + (x3 - x2) * (R - y3)) / det
        b_tack = ((y3 - y1) * (C - x3) + (x1 - x3) * (R - y3)) / det
        b_clew = 1.0 - b_head - b_tack
        u = b_clew / np.maximum(1e-6, b_head + b_clew)          # position along the leech
        w = b_tack / np.maximum(1e-6, b_tack + b_clew)          # position along the foot
        mask = (b_head >= 0) & (b_tack >= 0) & (b_clew >= 0)
        mask &= b_tack >= hollow * np.sin(np.pi * np.clip(u, 0, 1))        # hollow leech
        mask &= b_head >= 0.09 * np.sin(np.pi * np.clip(w, 0, 1))          # arched foot
        across = np.clip(b_tack * 2.4, 0.0, 1.0)                           # 0 at the leech .. 1 at the luff
        lum = 0.10 + 0.90 * np.sin(across * np.pi * 0.62) ** 1.2          # belly just behind the luff
        lum *= 0.66 + 0.34 * np.clip(b_head + 0.35, 0, 1) ** 0.8          # fading towards the foot
        lum *= 1.0 + 0.07 * cv.noise(C.shape, 4.0)
        f = (b_tack * 6.0) % 1.0
        lum *= 1.0 - 0.16 * np.exp(-(((f - 0.5) / 0.1) ** 2))             # panel seams parallel to the leech
        return mask, lum * bright

    cv.fill((min(cs), min(rs), max(cs), max(rs)), fn, MAT_SAIL)


def rail(c: np.ndarray | float) -> np.ndarray | float:
    """Row of the main rail (sheer line): lowest amidships, sweeping up to stern and bow."""
    d = (np.asarray(c, dtype=np.float32) - 102.0) / 70.0
    return 70.5 - np.where(d < 0, 3.6, 3.2) * d * d


def draw_ship(cv: Canvas) -> dict[str, Any]:
    """Paint the ship back-to-front. Returns anchor points for lights and spindrift."""
    main = _mast(104.0, 70.0, 0.026)
    fore = _mast(142.0, 67.5, 0.018)
    mizz = _mast(68.0, 66.0, 0.038)
    main_top, fore_top, mizz_top = 2.5, 6.5, 11.5

    sprit_root, sprit_tip = (160.0, 66.2), (206.0, 44.0)

    def on_sprit(f: float) -> tuple[float, float]:
        return (
            sprit_root[0] + (sprit_tip[0] - sprit_root[0]) * f,
            sprit_root[1] + (sprit_tip[1] - sprit_root[1]) * f,
        )

    def R0(c: float) -> float:
        return float(rail(c))

    rig = dict(mat=MAT_RIG, width=0.20)

    # ---- 1. standing rigging (behind everything painted later) ----
    cv.line((fore(10.5), 10.5), on_sprit(0.99), lum=0.58, **rig)      # fore royal stay
    cv.line((fore(20.5), 20.5), on_sprit(0.72), lum=0.52, **rig)      # fore topmast stay
    cv.line((fore(32.0), 32.0), on_sprit(0.44), lum=0.48, **rig)      # forestay
    cv.line((main(4.5), 4.5), (fore(10.0), 10.0), lum=0.42, **rig)
    cv.line((main(14.0), 14.0), (fore(29.0), 29.0), lum=0.40, **rig)
    cv.line((main(27.0), 27.0), (fore(47.0), 47.0), lum=0.40, **rig)
    cv.line((main(46.5), 46.5), (fore(66.0) - 2.5, 65.6), lum=0.38, **rig)
    cv.line((mizz(12.5), 12.5), (main(14.5), 14.5), lum=0.38, **rig)
    cv.line((mizz(25.0), 25.0), (main(27.5), 27.5), lum=0.38, **rig)
    cv.line((mizz(42.0), 42.0), (main(47.0), 47.0), lum=0.36, **rig)
    # backstays
    cv.line((main(5.0), 5.0), (main(69.5) - 14.0, 69.4), lum=0.36, **rig)
    cv.line((fore(9.0), 9.0), (fore(67.0) - 12.0, 68.8), lum=0.36, **rig)
    cv.line((mizz(16.0), 16.0), (mizz(65.5) - 9.5, 65.4), lum=0.34, **rig)
    # shroud fans from the tops down to the channels
    for mast, r_hi, r_lo, spread, n in ((main, 46.4, 69.4, 9.0, 3), (fore, 46.4, 66.6, 8.0, 3), (mizz, 42.4, 65.4, 7.0, 3)):
        for i in range(n):
            dx = -spread * (0.34 + 0.66 * i / (n - 1))
            cv.line((mast(r_hi) - 0.4, r_hi), (mast(r_lo) + dx, r_lo), lum=0.44, mat=MAT_RIG, width=0.17)
            cv.line((mast(r_hi) + 0.4, r_hi), (mast(r_lo) - dx * 0.6, r_lo), lum=0.38, mat=MAT_RIG, width=0.17)
    for mast, r_hi, r_lo, spread in ((main, 26.6, 46.0, 4.6), (fore, 28.6, 46.0, 4.2), (mizz, 24.6, 42.0, 3.6)):
        for i in range(2):
            dx = -spread * (0.45 + 0.55 * i)
            cv.line((mast(r_hi) - 0.3, r_hi), (mast(r_lo) + dx, r_lo), lum=0.38, mat=MAT_RIG, width=0.15)

    # ---- 2. masts and tops ----
    for mast, r_hi, r_lo, w_hi, w_lo, lum in (
        (main, main_top, 70.5, 0.55, 2.0, 0.62),
        (fore, fore_top, 68.0, 0.50, 1.8, 0.66),
        (mizz, mizz_top, 66.5, 0.45, 1.6, 0.56),
    ):
        pts_l, pts_r = [], []
        for rr in np.linspace(r_hi, r_lo, 24):
            f = (rr - r_hi) / (r_lo - r_hi)
            w = w_hi + (w_lo - w_hi) * f ** 0.8
            pts_l.append((mast(rr) - w / 2, rr))
            pts_r.append((mast(rr) + w / 2, rr))
        cv.fill_poly(pts_l + pts_r[::-1], MAT_WOOD, lambda C, R, lum=lum, r_hi=r_hi, r_lo=r_lo: lum * (0.70 + 0.30 * (R - r_hi) / (r_lo - r_hi)) + 0 * C)
    for mast, rr, hw in ((main, 46.6, 2.6), (fore, 46.6, 2.3), (mizz, 42.6, 2.0), (main, 26.6, 1.5), (fore, 28.6, 1.4), (mizz, 24.6, 1.2)):
        x = mast(rr)
        cv.fill_poly([(x - hw, rr - 0.42), (x + hw, rr - 0.42), (x + hw * 0.8, rr + 0.42), (x - hw * 0.8, rr + 0.42)], MAT_WOOD, 0.74)

    # ---- 3. headsails (painted before, hence behind, the fore square sails) ----
    tri_sail(cv, (fore(11.0) + 0.8, 11.0), on_sprit(0.975), (181.0, 49.6), bright=1.00)
    tri_sail(cv, (fore(21.0) + 0.8, 21.0), on_sprit(0.71), (170.0, 54.4), bright=0.94)
    tri_sail(cv, (fore(32.5) + 0.8, 32.5), on_sprit(0.43), (160.5, 59.4), bright=0.86)

    # ---- 4. spanker on the mizzen gaff ----
    throat, peak = (mizz(43.5) - 0.9, 43.5), (45.5, 33.0)
    tack, clew = (mizz(57.0) - 0.9, 57.0), (37.0, 56.0)
    cv.line((mizz(43.0), 43.0), (peak[0] - 1.6, peak[1] - 0.7), width=0.5, mat=MAT_WOOD, lum=0.70)   # gaff
    cv.line((mizz(57.5), 57.5), (clew[0] - 1.8, clew[1] + 0.5), width=0.5, mat=MAT_WOOD, lum=0.66)   # boom

    def spanker_lum(C: np.ndarray, R: np.ndarray) -> np.ndarray:
        s = np.clip((C - clew[0]) / (throat[0] - clew[0]), 0.0, 1.0)     # 0 = leech (aft) .. 1 = luff (mast)
        t = np.clip((R - peak[1]) / (tack[1] - peak[1]), 0.0, 1.0)
        lum = 0.08 + 0.82 * np.clip(np.cos((s - 0.56) * 2.4), 0, 1) ** 1.25
        lum *= 1.0 - 0.30 * t ** 1.4
        f = (s * 7.0) % 1.0
        lum *= 1.0 - 0.20 * np.exp(-(((f - 0.5) / 0.09) ** 2))
        lum *= 1.0 + 0.07 * cv.noise(C.shape, 5.0)
        return lum * 0.86

    cv.fill_poly([throat, peak, clew, tack], MAT_SAIL, spanker_lum)

    # ---- 5. square sails: three towers of canvas ----
    square_sail(cv, mizz, 16.5, 23.4, 6.2, 8.2, off=2.0, bulge=2.4, bright=0.74, seams=4, roach=0.8)
    square_sail(cv, mizz, 25.5, 40.4, 9.2, 12.4, off=2.2, bulge=3.6, bright=0.82, seams=6, reefs=(0.22,), roach=1.4)

    square_sail(cv, main, 5.5, 12.4, 6.0, 8.2, off=2.2, bulge=2.2, bright=0.86, seams=4, roach=0.7)
    square_sail(cv, main, 14.5, 25.4, 8.8, 11.6, off=2.4, bulge=3.2, bright=0.93, seams=6, roach=1.1)
    square_sail(cv, main, 27.5, 45.4, 12.2, 15.2, off=2.7, bulge=4.3, bright=0.99, seams=8, reefs=(0.20, 0.36), roach=1.6)
    square_sail(cv, main, 47.5, 66.4, 15.6, 16.4, off=3.0, bulge=4.6, bright=0.92, seams=9, reefs=(0.22,), roach=2.6)

    square_sail(cv, fore, 9.5, 15.4, 5.4, 7.2, off=2.0, bulge=2.0, bright=0.90, seams=4, roach=0.6)
    square_sail(cv, fore, 17.5, 27.4, 7.8, 10.4, off=2.2, bulge=2.9, bright=0.96, seams=5, roach=1.0)
    square_sail(cv, fore, 29.5, 45.4, 11.0, 13.8, off=2.5, bulge=4.0, bright=1.00, seams=7, reefs=(0.20, 0.36), roach=1.5)
    square_sail(cv, fore, 47.5, 63.4, 14.2, 14.8, off=2.8, bulge=4.4, bright=0.94, seams=9, reefs=(0.24,), roach=2.3)

    # ---- 6. pennants streaming forward on a following wind ----
    def pennant(x: float, r: float, length: float, height: float, lum: float = 0.9) -> None:
        pts_top, pts_bot = [], []
        for i in range(15):
            f = i / 14
            wave = math.sin(f * math.pi * 2.3) * 0.30 * f
            taper = 1.0 - 0.82 * f
            pts_top.append((x + length * f, r + wave - height * 0.5 * taper))
            pts_bot.append((x + length * f, r + wave + height * 0.5 * taper))
        cv.fill_poly(pts_top + pts_bot[::-1], MAT_FLAG, lambda C, R: lum * (0.62 + 0.38 * np.cos((C - x) * 1.1) ** 2) + 0 * R)

    pennant(main(main_top) + 0.3, main_top + 0.9, 12.0, 1.5)
    pennant(fore(fore_top) + 0.3, fore_top + 0.9, 9.5, 1.3, 0.86)
    pennant(mizz(mizz_top) + 0.3, mizz_top + 0.9, 8.0, 1.2, 0.78)

    # ---- 7. bowsprit and dolphin striker (clean strokes) ----
    cv.line(sprit_root, on_sprit(0.62), width=0.62, mat=MAT_WOOD, lum=0.70)
    cv.line(on_sprit(0.60), sprit_tip, width=0.40, mat=MAT_WOOD, lum=0.78)
    striker_top = on_sprit(0.58)
    striker_bot = (striker_top[0] + 0.4, striker_top[1] + 5.6)
    cv.line(striker_top, striker_bot, width=0.3, mat=MAT_WOOD, lum=0.54)
    cv.line(striker_bot, on_sprit(0.99), lum=0.40, **rig)
    cv.line(striker_bot, (174.4, 70.4), lum=0.38, **rig)

    # ---- 8. hull: black strakes, two ochre gun-stripes, bright rails ----
    wl = WATERLINE
    top = [
        (33.0, R0(33) - 5.0), (50.0, R0(50) - 5.0),             # poop
        (50.6, R0(50) - 3.0), (82.0, R0(82) - 3.0),             # quarterdeck
        (82.6, R0(82) - 0.5), (128.0, R0(128) - 0.5),           # waist
        (128.6, R0(128) - 2.7), (160.0, R0(160) - 2.7),         # forecastle
        (160.8, R0(161) - 0.5), (172.6, R0(173) - 0.5),         # head rails
    ]
    beak = [(178.8, 64.6), (179.4, 65.6), (176.4, 68.2)]
    stem = [(173.4, 71.8), (170.6, 75.6), (168.4, wl)]
    stern = [(41.0, wl), (37.6, 75.8), (35.0, 71.6), (33.4, 67.6), (32.6, 63.8)]
    hull_pts = top + beak + stem + stern

    def hull_lum(C: np.ndarray, R: np.ndarray) -> np.ndarray:
        d = R - rail(C)                                                           # rows below the main rail
        lum = np.full(C.shape, 0.17, np.float32)                                  # black strakes
        lum = np.where((d >= 2.5) & (d < 3.5), 0.62, lum)                         # upper gun-stripe
        lum = np.where((d >= 4.5) & (d < 5.5), 0.50, lum)                         # lower gun-stripe
        lum = np.where(np.abs(d) < 0.5, 0.90, lum)                                # main rail
        lum = np.where((np.abs(d + 3.0) < 0.5) & (C > 50.0) & (C < 82.6), 0.84, lum)     # quarterdeck rail
        lum = np.where((np.abs(d + 5.0) < 0.5) & (C < 50.6), 0.92, lum)                  # poop rail
        lum = np.where((np.abs(d + 2.7) < 0.5) & (C > 128.0) & (C < 160.8), 0.84, lum)   # forecastle rail
        lum = np.where((d < -0.5) & (lum < 0.5), 0.24, lum)                       # bulwarks of the upper works
        lum = np.where(R > wl - 1.0, 0.30, lum)                                   # boot-topping at the waterline
        lum *= 0.72 + 0.28 * smoothstep(32.0, 60.0, C)                            # the stern turns away from the light
        lum *= 0.84 + 0.16 * smoothstep(180.0, 152.0, C)
        return lum

    cv.fill_poly(hull_pts, MAT_WOOD, hull_lum)

    def cell_box(c0: float, r0: float, w: float) -> list[tuple[float, float]]:
        return [(c0, r0 + 0.02), (c0 + w, r0 + 0.02), (c0 + w, r0 + 0.98), (c0, r0 + 0.98)]

    for c0 in np.arange(55.0, 160.0, 6.0):       # gun ports, upper stripe
        cv.erase(cell_box(float(c0), math.floor(R0(c0 + 1.0) + 2.5 + 0.5), 2.0))
    for c0 in np.arange(58.0, 156.0, 6.0):       # gun ports, lower stripe (staggered)
        cv.erase(cell_box(float(c0), math.floor(R0(c0 + 1.0) + 4.5 + 0.5), 2.0))

    # stern gallery windows, great cabin lights and lanterns (warm glow)
    lights: list[tuple[float, float, float]] = []

    def glow(c0: float, r0: float, w: float, lum: float) -> None:
        cv.fill_poly(cell_box(c0, r0, w), MAT_GLOW, lum)
        lights.append((c0 + w / 2, r0 + 0.5, lum))

    for c0 in (36.0, 40.0, 44.0, 48.0):
        glow(c0, math.floor(R0(c0) + 1.5), 2.0, 0.86)
    for c0 in (36.0, 41.0, 46.0):
        glow(c0, math.floor(R0(c0) - 2.5), 1.0, 0.64)
    lant_r = math.floor(R0(33) - 8.4)
    cv.line((32.5, R0(33) - 5.2), (32.5, lant_r + 1.0), width=0.22, mat=MAT_WOOD, lum=0.62)
    glow(32.0, lant_r, 1.0, 1.0)
    glow(160.0, math.floor(R0(160) - 4.4), 1.0, 0.80)                             # forecastle lantern

    return {"lights": lights, "bow": sprit_tip, "hull": (32.0, 180.0)}


# ---------------------------------------------------------------------------
# Supersampled buffers -> character cells
# ---------------------------------------------------------------------------

def _cells(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    return a.reshape(rows, SY, cols, SX)


def _line_glyph(angle: float, cov: float, ycen: float) -> str:
    """Pick a glyph for a stroke with the given direction (degrees, 0..180)."""
    if 72.0 <= angle <= 108.0:
        return "H" if cov > 0.80 else ("I" if cov > 0.52 else "|")
    if 36.0 < angle < 72.0:
        return "/"
    if 108.0 < angle < 144.0:
        return "\\"
    # near-horizontal: flat steps; "^" asks the caller to draw "_" in the row above
    if cov > 0.50:
        return "="
    if ycen > 0.66:
        return "_"
    if ycen > 0.30:
        return "-"
    return "^"


def compose(cv: Canvas, anchors: dict[str, Any], seed: int = 11) -> dict[str, Any]:
    rows, cols = cv.rows, cv.cols
    rng = random.Random(seed)
    k = cols / DESIGN_COLS

    mats = _cells(cv.fill_mat, rows, cols)
    lums = _cells(cv.fill_lum, rows, cols)
    area = float(SX * SY)

    cov_by_mat = {m: (mats == m).sum(axis=(1, 3)) / area for m in (MAT_SAIL, MAT_WOOD, MAT_FLAG, MAT_GLOW)}
    lum_by_mat = {
        m: (lums * (mats == m)).sum(axis=(1, 3)) / np.maximum(1.0, (mats == m).sum(axis=(1, 3)))
        for m in cov_by_mat
    }
    fill_cov = (mats > 0).sum(axis=(1, 3)) / area

    lc = _cells(cv.line_cov, rows, cols)
    l_cov = lc.sum(axis=(1, 3)) / area
    l_n = np.maximum(1.0, lc.sum(axis=(1, 3)))
    l_c2 = (_cells(cv.line_c2, rows, cols) * lc).sum(axis=(1, 3)) / l_n
    l_s2 = (_cells(cv.line_s2, rows, cols) * lc).sum(axis=(1, 3)) / l_n
    l_lum = (_cells(cv.line_lum, rows, cols) * lc).sum(axis=(1, 3)) / l_n
    l_wood = (lc * (_cells(cv.line_mat, rows, cols) == MAT_WOOD)).sum(axis=(1, 3)) / l_n
    yy = (np.arange(SY, dtype=np.float32) + 0.5) / SY
    l_ycen = (lc.sum(axis=3) * yy[None, :, None]).sum(axis=1) / l_n

    chars = [[" "] * cols for _ in range(rows)]
    rgb = np.zeros((rows, cols, 3), np.uint8)
    shade = np.zeros((rows, cols), np.float32)   # luminance actually drawn (feeds the reflections)
    kind = np.zeros((rows, cols), np.uint8)      # material actually drawn
    dither = np.random.default_rng(seed).random((rows, cols))

    def put(r: int, c: int, ch: str, mat: int, lum: float) -> None:
        chars[r][c] = ch
        rgb[r, c] = ramp_color(mat, lum)
        shade[r, c] = lum
        kind[r, c] = mat

    wl_row = int(round(WATERLINE * k))
    for r in range(min(rows, wl_row + 1)):
        for c in range(cols):
            fc = float(fill_cov[r, c])
            lcv = float(l_cov[r, c])
            if cov_by_mat[MAT_GLOW][r, c] > 0.22:
                g = float(lum_by_mat[MAT_GLOW][r, c])
                put(r, c, "@" if g > 0.92 else ("#" if g > 0.70 else "o"), MAT_GLOW, g)
                continue
            # visible strokes (rigging and thin spars)
            if lcv > 0.085 and (fc < 0.55 or lcv > 0.20):
                ang = (math.degrees(math.atan2(float(l_s2[r, c]), float(l_c2[r, c]))) / 2.0) % 180.0
                mat = MAT_WOOD if l_wood[r, c] > 0.5 else MAT_RIG
                ch = _line_glyph(ang, lcv, float(l_ycen[r, c]))
                if ch == "^":
                    if r > 0 and chars[r - 1][c] == " ":
                        put(r - 1, c, "_", mat, float(l_lum[r, c]))
                        continue
                    ch = "-"
                put(r, c, ch, mat, float(l_lum[r, c]))
                continue
            if fc < 0.07:
                continue
            m = max(cov_by_mat, key=lambda mm: cov_by_mat[mm][r, c])
            lum = float(lum_by_mat[m][r, c])
            jit = float(dither[r, c]) - 0.5
            if m == MAT_SAIL:
                n = len(RAMP_SAIL) - 1
                x = (0.14 + 0.86 * lum ** 0.80) * min(1.0, fc * 1.15) * n + jit * 0.9
                idx = int(max(1, min(n, round(x))))
                ch = RAMP_SAIL[idx]
                if idx >= n - 2:
                    ch = PLATEAU_SAIL[int(dither[r, c] * 9973) % len(PLATEAU_SAIL)]
                col_l = lum * (0.45 + 0.55 * fc ** 0.7)
            elif m == MAT_WOOD:
                n = len(RAMP_WOOD) - 1
                x = (0.46 + 0.54 * lum ** 0.9) * min(1.0, fc * 1.1) * n + jit * 0.35
                idx = int(max(1, min(n, round(x))))
                ch = RAMP_WOOD[idx]
                col_l = lum * (0.50 + 0.50 * fc ** 0.7)
            else:  # pennants
                ch = "=" if fc > 0.72 else ("~" if fc > 0.36 else "-")
                col_l = lum * (0.6 + 0.4 * fc)
            put(r, c, ch, m, col_l)

    _warm_spill(chars, rgb, kind, anchors, k)
    _paint_sea(chars, rgb, shade, anchors, k, rng)
    sparks = _sparks(chars, rgb, anchors, k, rng)
    return {"chars": chars, "rgb": rgb, "sparks": sparks}


def _warm_spill(chars, rgb, kind, anchors, k) -> None:
    """Lantern light spilling onto the timber and canvas around each lamp."""
    rows, cols = len(chars), len(chars[0])
    gold = np.array(ramp_color(MAT_GLOW, 0.9), np.float32)
    for lx, lr, power in anchors["lights"]:
        cx, cy = lx * k, lr * k
        rad = (3.2 + 3.4 * power) * max(0.6, k)
        for r in range(max(0, int(cy - rad)), min(rows, int(cy + rad) + 1)):
            for c in range(max(0, int(cx - rad / 0.6)), min(cols, int(cx + rad / 0.6) + 1)):
                if chars[r][c] == " " or kind[r, c] == MAT_GLOW:
                    continue
                d = math.hypot((c + 0.5 - cx) * 0.6, r + 0.5 - cy) / rad
                if d >= 1.0:
                    continue
                w = 0.55 * power * (1.0 - d) ** 2
                rgb[r, c] = np.clip(rgb[r, c].astype(np.float32) * (1 - w) + gold * w, 0, 255).astype(np.uint8)


def _paint_sea(chars, rgb, shade, anchors, k, rng) -> None:
    """Waterline foam, a compressed reflection of the ship and sparse far ripples."""
    rows, cols = len(chars), len(chars[0])
    wl = int(round(WATERLINE * k))
    h0, h1 = anchors["hull"][0] * k, anchors["hull"][1] * k
    cx, half = (h0 + h1) / 2.0, (h1 - h0) / 2.0 + 20.0 * k
    lights = [(lx * k, lr * k, p) for lx, lr, p in anchors["lights"]]
    gold = np.array(ramp_color(MAT_GLOW, 0.5), np.float32)

    def sea_put(r: int, c: int, ch: str, inten: float, warm: float = 0.0) -> None:
        if not (0 <= r < rows and 0 <= c < cols) or chars[r][c] != " ":
            return
        base = np.array(ramp_color(MAT_SEA, inten), np.float32)
        if warm > 0.02:
            base = base * (1 - warm) + gold * warm
        chars[r][c] = ch
        rgb[r, c] = np.clip(base, 0, 255).astype(np.uint8)

    # 1. the waterline: broken foam hugging the hull, thinning out into open water
    for c in range(cols):
        if h0 + 7 * k <= c <= h1 - 11 * k:
            if rng.random() < 0.10:
                continue
            sea_put(wl, c, rng.choice("~~=~-~"), 0.62 + 0.2 * rng.random())
            continue
        dist = (h0 + 7 * k - c) if c < h0 + 7 * k else (c - (h1 - 11 * k))
        reach = 26.0 * k
        if dist > reach or rng.random() < 0.25 + 0.55 * dist / reach:
            continue
        sea_put(wl, c, rng.choice("~--_-~"), 0.55 * (1.0 - dist / reach) + 0.12)
    # bow wave curling off the stem, and the wake trailing astern
    stem_c = int(round(169.0 * k))
    for i, ch in enumerate("~^'"):
        sea_put(wl - 1, stem_c + 1 + i, ch, 0.74 - 0.1 * i)
    for i, ch in enumerate("~~-~_-  -"):
        if ch != " ":
            sea_put(wl + 1, int(round(38.0 * k)) - i, ch, 0.56 - 0.045 * i)

    # 2. reflection + ripples below
    for r in range(wl + 1, rows):
        depth = (r - wl - 1) / max(1.0, rows - wl - 1)          # 0 just under the foam .. 1 at the bottom edge
        src = wl - 1 - int((r - wl - 1) * 3.0)                       # compressed mirror row
        c = int(rng.random() * 4)
        while c < cols:
            run = rng.randint(3, 11)
            gap = rng.randint(2, 5 + int(depth * 9))
            for cc in range(c, min(cols, c + run)):
                dn = abs(cc - cx) / half
                fall = max(0.0, 1.0 - dn ** 2.4) * (1.0 - depth) ** 1.15
                refl = float(shade[src, cc]) if 0 <= src < rows else 0.0
                inten = 0.22 * fall + 0.50 * refl * (1.0 - depth) ** 1.7
                warm = 0.0
                for lx, lr, p in lights:
                    d = abs(cc + 0.5 - lx)
                    if d < 2.0:
                        warm = max(warm, (1.0 - d / 2.0) * p * (1.0 - depth) ** 1.2 * 0.85)
                lvl = inten + 0.35 * warm
                if lvl < 0.075:
                    continue
                ch = "=" if lvl > 0.50 else ("~" if lvl > 0.36 else ("-" if lvl > 0.20 else ("_" if lvl > 0.13 else ".")))
                sea_put(r, cc, ch, min(1.0, inten * 1.5 + 0.10), warm)
            c += run + gap


def _sparks(chars, rgb, anchors, k, rng) -> list[dict[str, Any]]:
    """Spindrift blown off the bow plus the lantern lights: the animated cells."""
    rows, cols = len(chars), len(chars[0])
    sparks: list[dict[str, Any]] = []
    for lx, lr, _p in anchors["lights"]:
        c, r = int(lx * k), int(lr * k)
        if 0 <= r < rows and 0 <= c < cols and chars[r][c] != " ":
            sparks.append({"c": c, "r": r, "ch": chars[r][c], "k": "gold", "d": round(rng.random() * 4.0, 2)})
    bx, br = anchors["bow"][0] * k, anchors["bow"][1] * k
    placed = attempts = 0
    while placed < int(30 * max(0.5, k)) and attempts < 4000:
        attempts += 1
        t = rng.random() ** 1.5
        c = int(bx - 14 * k + t * 36 * k + rng.gauss(0, 3.0 * k))
        r = int(br - 26 * k + rng.random() * 40 * k - t * 10 * k)
        if not (0 <= r < rows - 24 * k and 0 <= c < cols):
            continue
        neigh = [chars[rr][cc] for rr in range(max(0, r - 1), min(rows, r + 2)) for cc in range(max(0, c - 3), min(cols, c + 4))]
        if any(ch != " " for ch in neigh):
            continue
        ch = rng.choice([".", ".", ".", ".", "'", ":", "*"])
        lum = 0.25 + 0.75 * rng.random() ** 1.6
        chars[r][c] = ch
        rgb[r, c] = ramp_color(MAT_STAR, lum * 0.6)
        if lum > 0.42:
            sparks.append({"c": c, "r": r, "ch": ch, "k": "bone", "d": round(rng.random() * 6.0, 2)})
        placed += 1
    return sparks


def _dilate_colors(rgb: np.ndarray, filled: np.ndarray, passes: int = 6) -> np.ndarray:
    """Bleed colours into empty cells so scaling the map never darkens glyph edges."""
    out = rgb.astype(np.float32)
    have = filled.copy()
    for _ in range(passes):
        acc = np.zeros_like(out)
        cnt = np.zeros(have.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sh = np.roll(have, (dy, dx), axis=(0, 1))
            so = np.roll(out, (dy, dx), axis=(0, 1))
            if dy == 1:
                sh[0, :] = False
            if dy == -1:
                sh[-1, :] = False
            if dx == 1:
                sh[:, 0] = False
            if dx == -1:
                sh[:, -1] = False
            acc += so * sh[..., None]
            cnt += sh
        grow = (~have) & (cnt > 0)
        out[grow] = acc[grow] / cnt[grow][:, None]
        have |= grow
    out[~have] = (60, 66, 58)
    return np.clip(out, 0, 255).astype(np.uint8)


def render_ship_plate(cols: int = 228, rows: int = 100) -> dict[str, Any]:
    cv = Canvas(cols, rows)
    anchors = draw_ship(cv)
    cells = compose(cv, anchors)
    chars, rgb = cells["chars"], cells["rgb"]
    filled = np.array([[ch != " " for ch in row] for row in chars])
    cmap = _dilate_colors(rgb, filled)
    buf = io.BytesIO()
    Image.fromarray(cmap, "RGB").quantize(colors=160, method=Image.MEDIANCUT, dither=Image.NONE).save(buf, format="PNG", optimize=True)
    text = "\n".join("".join(row).rstrip() for row in chars)
    return {
        "cols": cols,
        "rows": rows,
        "text": text,
        "map": base64.b64encode(buf.getvalue()).decode("ascii"),
        "glyphs": int(filled.sum()),
        "sparks": cells["sparks"],
    }


# ---------------------------------------------------------------------------
# Hardware topology specimens for the recipe plates
# ---------------------------------------------------------------------------

def generate_topology_plate(kind: str, seed: int = 7) -> str:
    """Generate compact archival ASCII specimen plates (drawn on a 54x15 grid) for individual recipe pages."""
    rng = random.Random(seed)
    cols, rows = 54, 15
    grid = [[("", " ") for _ in range(cols)] for _ in range(rows)]

    def put(r: int, c: int, ch: str, cls: str) -> None:
        if 0 <= r < rows and 0 <= c < cols:
            grid[r][c] = (cls, ch)

    def put_str(r: int, c: int, s: str, cls: str) -> None:
        for i, ch in enumerate(s):
            put(r, c + i, ch, cls)

    def draw_die(r0: int, c0: int, h: int, w: int, label: str, accent: str = "s-hi") -> None:
        for dr in range(h):
            for dc in range(w):
                r, c = r0 + dr, c0 + dc
                if dr in (0, h - 1) and dc in (0, w - 1):
                    put(r, c, "+", "w-hi")
                elif dr in (0, h - 1):
                    put(r, c, "-", "w-mid")
                elif dc in (0, w - 1):
                    put(r, c, "|", "w-mid")
                else:
                    ch = rng.choice([":", ".", ":", "=", "#"]) if (dr + dc) % 2 == 0 else "."
                    put(r, c, ch, "s-sh")
        put_str(r0 + h // 2, c0 + max(1, (w - len(label)) // 2), label, accent)

    if kind == "4x-ring":
        draw_die(1, 5, 5, 16, "GPU0 · SM120", "s-hi")
        draw_die(1, 33, 5, 16, "GPU1 · SM120", "s-hi")
        draw_die(9, 5, 5, 16, "GPU2 · SM120", "s-mid")
        draw_die(9, 33, 5, 16, "GPU3 · SM120", "s-mid")
        put_str(3, 21, "<== P2P ===>", "w-hi")
        put_str(11, 21, "<== P2P ===>", "w-hi")
        for rr in (6, 7, 8):
            put_str(rr, 12, "||", "w-mid")
            put_str(rr, 40, "||", "w-mid")
        # the specimen is shared by every 4-card plate, so it names the hardware, not one stack's collectives
        put_str(7, 21, "PCIe P2P RING", "p-bone")
    elif kind == "2x-pair":
        # two cards and the one link between them: the smallest tensor-parallel machine
        draw_die(4, 5, 5, 16, "GPU0 · SM120", "s-hi")
        draw_die(4, 33, 5, 16, "GPU1 · SM120", "s-hi")
        put_str(6, 21, "<== P2P ===>", "w-hi")
        put_str(11, 16, "PCIe P2P · FULL DUPLEX", "p-bone")
    elif kind == "8x-hypercube":
        for i, (r0, c0) in enumerate([(1, 2), (1, 15), (1, 28), (1, 41), (9, 2), (9, 15), (9, 28), (9, 41)]):
            draw_die(r0, c0, 5, 11, f"SM120·{i}", "s-hi" if i < 4 else "s-mid")
        put_str(7, 3, "PIX(r^1)  -->  PHB(r^2)  -->  SYS(r^4) HYPERCUBE", "w-hi")
    elif kind == "1x-5090-uva":
        draw_die(2, 3, 9, 18, "RTX 5090 32G", "s-hi")
        put_str(4, 6, "EXL3 5.75-d7", "s-mid")
        put_str(8, 6, "CUBIT SASS", "w-hi")
        put_str(5, 22, "== PCIe5 ==", "w-hi")
        put_str(6, 22, " uint4 UVA ", "p-bone")
        put_str(7, 22, "== dedup ==", "w-mid")
        draw_die(2, 34, 9, 18, "HOST RAM UVA", "s-hi")
        put_str(4, 37, "trellis-kv", "s-mid")
        put_str(8, 37, "1M CTX POOL", "w-hi")
    elif kind == "1x-5090-hybrid":
        # one card and the host's CPU: the hot experts on the GPU, the cold ones computed beside it
        draw_die(2, 3, 9, 18, "RTX 5090 32G", "s-hi")
        put_str(4, 6, "HOT EXPERTS", "s-mid")
        put_str(8, 6, "EXL3 TRUNK", "w-hi")
        put_str(5, 22, "== PCIe5 ==", "w-hi")
        put_str(6, 22, "  overlap  ", "p-bone")
        put_str(7, 22, "== async ==", "w-mid")
        draw_die(2, 34, 9, 18, "AVX-512 VNNI", "s-hi")
        put_str(4, 37, "COLD EXPERTS", "s-mid")
        put_str(8, 37, "MXFP4 STORE", "w-hi")
    elif kind == "2x-pro6000-hybrid":
        # two cards hold most of every layer's experts; the host's CPU computes the rest beside rank 0
        draw_die(1, 2, 5, 20, "GPU0 · 96G · HOT", "s-hi")
        draw_die(1, 31, 5, 20, "GPU1 · 96G · HOT", "s-hi")
        put_str(3, 23, "<=P2P=>", "w-hi")
        for rr in (6, 7, 8):
            put_str(rr, 11, "||", "w-mid")
            put_str(rr, 40, "||", "w-mid")
        put_str(7, 16, "MISSES JOIN AT RANK 0", "p-bone")
        draw_die(9, 2, 5, 49, "AVX-512 VNNI · COLD EXPERTS · MXFP4 STORE", "s-mid")
    elif kind == "2x-5090-hybrid":
        # the same machine on two 32 GB cards
        draw_die(1, 2, 5, 20, "GPU0 · 32G · HOT", "s-hi")
        draw_die(1, 31, 5, 20, "GPU1 · 32G · HOT", "s-hi")
        put_str(3, 23, "<=P2P=>", "w-hi")
        for rr in (6, 7, 8):
            put_str(rr, 11, "||", "w-mid")
            put_str(rr, 40, "||", "w-mid")
        put_str(7, 16, "MISSES JOIN AT RANK 0", "p-bone")
        draw_die(9, 2, 5, 49, "AVX-512 VNNI · COLD EXPERTS · MXFP4 STORE", "s-mid")
    elif kind == "1x-pro6000-hybrid":
        # one 96 GB card holds a third of every layer's experts; the host's CPU computes the rest beside it
        draw_die(2, 3, 9, 18, "PRO 6000 96G", "s-hi")
        put_str(4, 6, "HOT EXPERTS", "s-mid")
        put_str(8, 6, "EXL3 TRUNK", "w-hi")
        put_str(5, 22, "== PCIe5 ==", "w-hi")
        put_str(6, 22, "  overlap  ", "p-bone")
        put_str(7, 22, "== async ==", "w-mid")
        draw_die(2, 34, 9, 18, "AVX-512 VNNI", "s-hi")
        put_str(4, 37, "COLD EXPERTS", "s-mid")
        put_str(8, 37, "MXFP4 STORE", "w-hi")
    elif kind == "hybrid-5090":
        draw_die(1, 2, 5, 22, "4x RTX 5090 · HOT", "s-hi")
        draw_die(1, 30, 5, 22, "AVX-512 · COLD MoE", "w-hi")
        put_str(3, 24, "<====>", "p-bone")
        put_str(7, 15, "in-graph bit-exact CUDA", "s-mid")
        draw_die(9, 11, 5, 32, "io_uring NVMe · ENGRAM v2", "s-mid")
    elif kind == "8x-b300":
        for i in range(4):
            draw_die(1, 2 + i * 13, 4, 11, f"B300·{i}", "s-hi")
            draw_die(10, 2 + i * 13, 4, 11, f"B300·{i+4}", "s-mid")
        put_str(6, 5, "=========== NVLINK 5 · NVSWITCH ===========", "w-hi")
        put_str(8, 9, "SM_103A · 148-SM LATENCY SPECIALIZED", "p-bone")
    elif kind == "m5max-unified":
        # one die, one pool of memory: the weights are mapped, not copied, and the prefix cache spills to NVMe
        draw_die(1, 2, 5, 50, "M5 MAX · 40 GPU CORES · METAL 4.1 NAX", "s-hi")
        for rr in (6, 7, 8):
            put_str(rr, 12, "||", "w-mid")
            put_str(rr, 40, "||", "w-mid")
        put_str(7, 17, "zero-copy MTLBuffer", "p-bone")
        draw_die(9, 2, 5, 23, "128G UNIFIED MEMORY", "s-hi")
        draw_die(9, 29, 5, 23, "NVMe PREFIX CACHE", "s-mid")
        put_str(11, 25, "<==>", "w-hi")
    else:
        raise ValueError(f"no topology specimen is drawn for {kind!r}")

    # The page centres the specimen as one block in a frame of one height (.topo-art in style.css),
    # so the block has to be the drawing and nothing else: no blank columns on its left (those on
    # its right are trimmed below) and no blank rows above or below it.
    inked = [(r, c) for r, row in enumerate(grid) for c, (_, ch) in enumerate(row) if ch != " "]
    top, bottom, left = min(r for r, _ in inked), max(r for r, _ in inked), min(c for _, c in inked)
    grid = [row[left:] for row in grid[top:bottom + 1]]
    rows = len(grid)

    lines: list[str] = []
    for r in range(rows):
        buf: list[str] = []
        cur_cls: str | None = None
        cur_txt: list[str] = []

        def flush() -> None:
            if not cur_txt:
                return
            txt = "".join(cur_txt).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            buf.append(f'<span class="{cur_cls}">{txt}</span>' if cur_cls else txt)

        for cls, ch in grid[r]:
            if cls != cur_cls:
                flush()
                cur_cls = cls
                cur_txt = [ch]
            else:
                cur_txt.append(ch)
        flush()
        lines.append("".join(buf).rstrip())
    return "\n".join(lines)


def main() -> None:
    plates: dict[str, Any] = {
        "hero": render_ship_plate(228, 100),
        "hero_sm": render_ship_plate(132, 58),
        "topologies": {
            k: generate_topology_plate(k)
            for k in ("4x-ring", "2x-pair", "2x-pro6000-hybrid", "1x-pro6000-hybrid", "8x-hypercube", "1x-5090-uva", "1x-5090-hybrid", "hybrid-5090", "8x-b300", "m5max-unified", "2x-5090-hybrid")
        },
    }
    out_path = os.path.join(OUT_DIR, "assets", "plates.json")
    # A PNG encoder may compress the same pixels differently from one Pillow build to the next. Keep
    # the bytes already on disk when the picture did not change, so that a rebuild is a no-op in git.
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            before = json.load(fh)
        for key in ("hero", "hero_sm"):
            old, new = before.get(key), plates[key]
            if old and old.get("text") == new["text"]:
                a, b = (Image.open(io.BytesIO(base64.b64decode(p["map"]))).convert("RGB") for p in (old, new))
                if a.size == b.size and a.tobytes() == b.tobytes():
                    new["map"] = old["map"]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(plates, indent=2, ensure_ascii=False) + "\n")
    for key in ("hero", "hero_sm"):
        p = plates[key]
        print(f"{key}: {p['cols']}x{p['rows']} · {p['glyphs']} glyphs · text {len(p['text'])} B · map {len(p['map'])} B · {len(p['sparks'])} sparks")
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
