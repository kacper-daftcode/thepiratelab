#!/usr/bin/env python3
"""Generate SILVA-inspired multi-tone archival ASCII plates for thepiratelab.com.

Renders crisp, high-contrast shaded nautical & silicon silhouettes with clean
negative-space separation, directional moonlight shading, material zones
(bone/sage sails, walnut/bronze hull & masts, warm brass lantern glow, calm
slate sea reflections, and drifting right-hand particles).
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

RAMP_SAIL = " .,:;-=+*#%0&@"
RAMP_WOOD = " .:-=+*I#HM@"
RAMP_SEA  = " .,-~:;=*"


def _poly(pts: list[tuple[float, float]], sx: float, sy: float) -> list[tuple[float, float]]:
    return [(x * sx, y * sy) for x, y in pts]


def _draw_crescent_sail(
    dl: ImageDraw.ImageDraw,
    dm: ImageDraw.ImageDraw,
    mast_x: float,
    y_top: float,
    y_bot: float,
    w_top: float,
    w_bot: float,
    bulge: float,
    sx: float,
    sy: float,
    bright: float = 0.92,
) -> None:
    """Draw a wind-filled square sail with a crisp concave luff (left) and convex leech (right)."""
    steps = 24
    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        arc = math.sin(t * math.pi)
        w = w_top + (w_bot - w_top) * t
        # Wind blowing left -> right: left edge curves gently right (concave), right edge billows strongly right
        xl = mast_x - w * 0.42 + bulge * 0.42 * arc
        xr = mast_x + w * 0.58 + bulge * 1.15 * arc
        y = y_top + (y_bot - y_top) * t
        left_pts.append((xl, y))
        right_pts.append((xr, y))

    # Subtle curved foot (bottom edge lifts slightly in the middle for authentic sail shape)
    poly = left_pts + list(reversed(right_pts))
    dm.polygon(_poly(poly, sx, sy), fill=1)  # 1 = sail

    # Smooth 3D directional moonlight shading (upper-right highlight, shaded left curl)
    v_slices = 14
    h_slices = 16
    for iy in range(v_slices):
        t0, t1 = iy / v_slices, (iy + 1) / v_slices
        a0, a1 = math.sin(t0 * math.pi), math.sin(t1 * math.pi)
        w0 = w_top + (w_bot - w_top) * t0
        w1 = w_top + (w_bot - w_top) * t1
        y0 = y_top + (y_bot - y_top) * t0
        y1 = y_top + (y_bot - y_top) * t1
        xl0, xr0 = mast_x - w0 * 0.42 + bulge * 0.42 * a0, mast_x + w0 * 0.58 + bulge * 1.15 * a0
        xl1, xr1 = mast_x - w1 * 0.42 + bulge * 0.42 * a1, mast_x + w1 * 0.58 + bulge * 1.15 * a1
        for ix in range(h_slices):
            u0, u1 = ix / h_slices, (ix + 1) / h_slices
            um = 0.5 * (u0 + u1)
            tm = 0.5 * (t0 + t1)
            # Rich moonlight glow across billowing sail belly (hitting dense # % 0 & on crest, tapering cleanly on left)
            crest = math.sin(min(1.0, (um ** 0.65)) * math.pi * 0.90) ** 0.55
            right_bias = 0.36 + 0.64 * (um ** 0.72)
            top_bias = 0.78 + 0.22 * (1.0 - tm)
            cloth = 0.94 + 0.06 * math.cos(um * math.pi * 7.0)
            lum = int(max(60, min(255, 255 * bright * (0.26 + 0.74 * crest * right_bias * top_bias) * cloth)))
            quad = [
                (xl0 + (xr0 - xl0) * u0, y0),
                (xl0 + (xr0 - xl0) * u1, y0),
                (xl1 + (xr1 - xl1) * u1, y1),
                (xl1 + (xr1 - xl1) * u0, y1),
            ]
            dl.polygon(_poly(quad, sx, sy), fill=lum)


def _draw_jib(
    dl: ImageDraw.ImageDraw,
    dm: ImageDraw.ImageDraw,
    apex: tuple[float, float],
    tack: tuple[float, float],
    clew: tuple[float, float],
    sx: float,
    sy: float,
    bright: float = 0.88,
) -> None:
    """Draw a crisp triangular foresail (jib) with curved sunlit leech."""
    pts = [apex, tack, clew]
    dm.polygon(_poly(pts, sx, sy), fill=1)
    # Gradient strips from apex-clew (shaded) to apex-tack (sunlit leading edge)
    n = 12
    for i in range(n):
        u0, u1 = i / n, (i + 1) / n
        um = 0.5 * (u0 + u1)
        p0 = (clew[0] + (tack[0] - clew[0]) * u0, clew[1] + (tack[1] - clew[1]) * u0)
        p1 = (clew[0] + (tack[0] - clew[0]) * u1, clew[1] + (tack[1] - clew[1]) * u1)
        lum = int(max(55, min(255, 255 * bright * (0.30 + 0.70 * (um ** 0.85)))))
        dl.polygon(_poly([apex, p0, p1], sx, sy), fill=lum)


def generate_ship_plate(cols: int = 114, rows: int = 50, seed: int = 42) -> str:
    """Generate a sharp, museum-grade archival ASCII tall ship ('The Flying Dutchman')."""
    W = cols * 10
    H = rows * 18
    lum_img = Image.new("L", (W, H), 0)
    mat_img = Image.new("L", (W, H), 0)  # 0=bg, 1=sail, 2=wood/hull, 3=rigging, 4=water, 5=lantern
    dl = ImageDraw.Draw(lum_img)
    dm = ImageDraw.Draw(mat_img)
    sx, sy = float(W), float(H)

    # --- 1. Minimal delicate stays & bowsprit rigging (never crowding negative space) ---
    stays = [
        # Foremast to bowsprit tip
        ((0.68, 0.14), (0.94, 0.55)),
        ((0.68, 0.28), (0.87, 0.59)),
        # Mast-to-mast top stays
        ((0.68, 0.14), (0.45, 0.08)),
        ((0.45, 0.08), (0.23, 0.18)),
        ((0.23, 0.18), (0.10, 0.57)),
        # Subtle backstays
        ((0.45, 0.24), (0.37, 0.68)),
        ((0.68, 0.30), (0.61, 0.68)),
        ((0.23, 0.34), (0.17, 0.63)),
    ]
    for (x1, y1), (x2, y2) in stays:
        dm.line([(x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=3, width=3)
        dl.line([(x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=120, width=3)

    # --- 2. Masts & long soaring bowsprit (wood = 2) ---
    masts = [
        ((0.23, 0.16), (0.23, 0.66), 8),   # Mizzen (left)
        ((0.45, 0.05), (0.45, 0.69), 11),  # Main (center, tallest)
        ((0.68, 0.11), (0.68, 0.69), 9),   # Fore (right)
        ((0.73, 0.66), (0.96, 0.52), 12),  # Bowsprit soaring forward-right
        ((0.23, 0.59), (0.09, 0.58), 6),   # Spanker boom
        ((0.23, 0.42), (0.11, 0.35), 5),   # Spanker gaff
    ]
    for (x1, y1), (x2, y2), w in masts:
        dm.line([(x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=2, width=w)
        dl.line([(x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=215, width=w)

    # Fighting tops (crow's nests)
    for mx, my, rw in [(0.23, 0.33, 0.025), (0.45, 0.23, 0.032), (0.68, 0.28, 0.028)]:
        box = [(mx - rw, my - 0.008), (mx + rw, my - 0.008), (mx + rw * 0.72, my + 0.013), (mx - rw * 0.72, my + 0.013)]
        dm.polygon(_poly(box, sx, sy), fill=2)
        dl.polygon(_poly(box, sx, sy), fill=225)

    # --- 3. Pennants streaming briskly right ---
    pennants = [
        [(0.45, 0.055), (0.56, 0.042), (0.53, 0.060), (0.58, 0.068), (0.45, 0.074)],
        [(0.68, 0.115), (0.76, 0.104), (0.73, 0.120), (0.68, 0.127)],
        [(0.23, 0.165), (0.30, 0.156), (0.28, 0.170), (0.23, 0.177)],
    ]
    for pen in pennants:
        dm.polygon(_poly(pen, sx, sy), fill=1)
        dl.polygon(_poly(pen, sx, sy), fill=235)

    # --- 4. Crisp, well-separated billowing square sails (clear dark gaps between masts & tiers!) ---
    # Aft spanker (mizzen gaff sail)
    _draw_crescent_sail(dl, dm, 0.165, 0.38, 0.56, 0.075, 0.110, bulge=0.018, sx=sx, sy=sy, bright=0.72)

    # Mizzen mast (left, x=0.23) — 2 crisp sails
    _draw_crescent_sail(dl, dm, 0.23, 0.20, 0.31, 0.075, 0.095, bulge=0.020, sx=sx, sy=sy, bright=0.80)
    _draw_crescent_sail(dl, dm, 0.23, 0.35, 0.49, 0.095, 0.120, bulge=0.026, sx=sx, sy=sy, bright=0.84)

    # Main mast (center, x=0.45) — 3 monumental billowing sails with dark gaps between tiers
    _draw_crescent_sail(dl, dm, 0.45, 0.10, 0.21, 0.100, 0.125, bulge=0.026, sx=sx, sy=sy, bright=0.92)
    _draw_crescent_sail(dl, dm, 0.45, 0.26, 0.41, 0.135, 0.160, bulge=0.036, sx=sx, sy=sy, bright=0.96)
    _draw_crescent_sail(dl, dm, 0.45, 0.46, 0.62, 0.155, 0.175, bulge=0.042, sx=sx, sy=sy, bright=0.90)

    # Fore mast (right, x=0.68) — 3 bright sunlit sails
    _draw_crescent_sail(dl, dm, 0.68, 0.15, 0.25, 0.085, 0.105, bulge=0.022, sx=sx, sy=sy, bright=0.95)
    _draw_crescent_sail(dl, dm, 0.68, 0.30, 0.44, 0.115, 0.135, bulge=0.032, sx=sx, sy=sy, bright=1.00)
    _draw_crescent_sail(dl, dm, 0.68, 0.48, 0.62, 0.125, 0.145, bulge=0.034, sx=sx, sy=sy, bright=0.93)

    # Two sharp triangular jibs along the bowsprit (right prow)
    _draw_jib(dl, dm, apex=(0.73, 0.26), tack=(0.86, 0.57), clew=(0.77, 0.56), sx=sx, sy=sy, bright=0.90)
    _draw_jib(dl, dm, apex=(0.79, 0.36), tack=(0.93, 0.55), clew=(0.85, 0.58), sx=sx, sy=sy, bright=0.96)

    # Horizontal wooden yards on top of each square sail
    for mx, y, hw in [
        (0.23, 0.20, 0.052), (0.23, 0.35, 0.068),
        (0.45, 0.10, 0.068), (0.45, 0.26, 0.090), (0.45, 0.46, 0.102),
        (0.68, 0.15, 0.058), (0.68, 0.30, 0.078), (0.68, 0.48, 0.088),
    ]:
        dm.line([((mx - hw) * sx, y * sy), ((mx + hw) * sx, y * sy)], fill=2, width=5)
        dl.line([((mx - hw) * sx, y * sy), ((mx + hw) * sx, y * sy)], fill=195, width=5)

    # --- 5. Classic High-Stern Galleon Hull (rich aged walnut/bronze) ---
    hull_pts = [
        (0.11, 0.55),  # stern taffrail peak
        (0.21, 0.56),  # quarterdeck
        (0.29, 0.64),  # midship waist
        (0.66, 0.64),  # waist end
        (0.75, 0.61),  # forecastle crest
        (0.84, 0.615), # sharp carved prow / beakhead
        (0.77, 0.72),  # sweeping cutwater bow
        (0.71, 0.79),  # waterline bow
        (0.20, 0.79),  # waterline stern
        (0.14, 0.70),  # stern counter
    ]
    hull_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(hull_mask).polygon(_poly(hull_pts, sx, sy), fill=255)
    dm.polygon(_poly(hull_pts, sx, sy), fill=2)

    hull_lum = Image.new("L", (W, H), 0)
    dhl = ImageDraw.Draw(hull_lum)
    for y0, y1, val in [
        (0.55, 0.62, 235),
        (0.62, 0.67, 210),
        (0.67, 0.72, 170),
        (0.72, 0.76, 130),
        (0.76, 0.795, 95),
    ]:
        dhl.rectangle([0, int(y0 * H), W, int(y1 * H)], fill=val)
    # Bright decorative gold-rail trim along gunwale
    dhl.line([(0.12 * sx, 0.59 * sy), (0.28 * sx, 0.65 * sy), (0.67 * sx, 0.65 * sy), (0.81 * sx, 0.625 * sy)], fill=255, width=5)
    # Crisp dark gunports along main broadside
    for gx in np.linspace(0.26, 0.69, 9):
        dhl.rectangle([int((gx - 0.008) * W), int(0.685 * H), int((gx + 0.008) * W), int(0.712 * H)], fill=35)
    lum_img.paste(hull_lum, (0, 0), hull_mask)

    # Glowing brass stern cabin windows + poop-deck lantern (mat = 5)
    for lx, ly, rx, ry in [
        (0.105, 0.54, 0.011, 0.014),  # poop lantern
        (0.155, 0.60, 0.010, 0.012),  # stern cabin 1
        (0.185, 0.605, 0.010, 0.012), # stern cabin 2
    ]:
        box = [(lx - rx) * sx, (ly - ry) * sy, (lx + rx) * sx, (ly + ry) * sy]
        dm.ellipse(box, fill=5)
        dl.ellipse(box, fill=255)

    # --- 6. Calm obsidian sea ripples & mirrored reflection beneath waterline ---
    for ry, x0, x1, bright in [
        (0.808, 0.14, 0.78, 165),
        (0.832, 0.10, 0.83, 130),
        (0.858, 0.14, 0.80, 98),
        (0.886, 0.20, 0.73, 72),
        (0.916, 0.28, 0.64, 52),
        (0.946, 0.36, 0.55, 36),
    ]:
        dm.line([(x0 * sx, ry * sy), (x1 * sx, ry * sy)], fill=4, width=7)
        dl.line([(x0 * sx, ry * sy), (x1 * sx, ry * sy)], fill=bright, width=7)

    # NO global blur — keep razor-sharp silhouette contrast!
    lum_arr = np.asarray(lum_img, dtype=np.float32) / 255.0
    mat_arr = np.asarray(mat_img, dtype=np.uint8)

    rng = random.Random(seed)
    ch_h = H / rows
    ch_w = W / cols
    lines_html: list[str] = []

    for r in range(rows):
        y0, y1 = int(r * ch_h), int((r + 1) * ch_h)
        row_spans: list[tuple[str, str]] = []
        for c in range(cols):
            x0, x1 = int(c * ch_w), int((c + 1) * ch_w)
            patch_l = lum_arr[y0:y1, x0:x1]
            patch_m = mat_arr[y0:y1, x0:x1]
            nz = patch_m[patch_m > 0]
            coverage = nz.size / max(1, patch_m.size)
            val = float(patch_l.mean())

            if nz.size == 0 or (coverage < 0.16 and 5 not in nz and 3 not in nz):
                # Delicate wind-blown spray / starlight flecks on upper right (echoing SILVA's autumn leaves)
                if c > int(cols * 0.78) and 3 <= r <= int(rows * 0.58):
                    if rng.random() < 0.011:
                        ch = rng.choice([".", "·", ":", "*"])
                        cls = rng.choice(["p-dim", "p-sage", "p-bone"])
                        row_spans.append((cls, ch))
                        continue
                row_spans.append(("", " "))
                continue

            # Priority: lantern(5) > wood(2) if substantial > sail(1) > rigging(3) > water(4)
            if 5 in nz:
                row_spans.append(("p-bone", "*"))
                continue

            vals, counts = np.unique(nz, return_counts=True)
            mat = int(vals[int(np.argmax(counts))])
            v = max(0.0, min(0.999, val + rng.uniform(-0.035, 0.035)))

            if mat == 1:  # Billowing sail — bone -> sage -> deep moss
                idx = int(v * (len(RAMP_SAIL) - 1))
                ch = RAMP_SAIL[max(1, idx)]
                if v > 0.66:
                    cls = "s-hi"
                elif v > 0.44:
                    cls = "s-mid"
                elif v > 0.26:
                    cls = "s-lo"
                else:
                    cls = "s-sh"
            elif mat == 2:  # Galleon hull & masts — warm walnut / aged bronze
                idx = int(v * (len(RAMP_WOOD) - 1))
                ch = RAMP_WOOD[max(1, idx)]
                if v > 0.70:
                    cls = "w-hi"
                elif v > 0.44:
                    cls = "w-mid"
                else:
                    cls = "w-lo"
            elif mat == 3:  # Fine rigging stays
                ch = "/" if c > cols * 0.55 else "\\"
                cls = "r-ln"
            else:  # Calm water ripples beneath keel
                wave_gap = math.sin(c * 0.42 + r * 1.7)
                if wave_gap < -0.25:
                    row_spans.append(("", " "))
                    continue
                idx = int(min(0.999, v * 1.35) * (len(RAMP_SEA) - 1))
                ch = RAMP_SEA[max(1, idx)]
                cls = "sea-hi" if v > 0.34 else "sea-lo"

            row_spans.append((cls, ch))

        buf: list[str] = []
        cur_cls: str | None = None
        cur_txt: list[str] = []

        def flush() -> None:
            if not cur_txt:
                return
            txt = "".join(cur_txt).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            buf.append(f'<span class="{cur_cls}">{txt}</span>' if cur_cls else txt)

        for cls, ch in row_spans:
            if cls != cur_cls:
                flush()
                cur_cls = cls
                cur_txt = [ch]
            else:
                cur_txt.append(ch)
        flush()
        lines_html.append("".join(buf).rstrip())

    while lines_html and not lines_html[0].strip():
        lines_html.pop(0)
    while lines_html and not lines_html[-1].strip():
        lines_html.pop()
    return "\n".join(lines_html)


def generate_topology_plate(kind: str, seed: int = 7) -> str:
    """Generate compact archival ASCII specimen plates (54x15) for individual recipe pages."""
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
        put_str(3, 21, "<== P2P ==>", "w-hi")
        put_str(11, 21, "<== P2P ==>", "w-hi")
        for rr in (6, 7, 8):
            put_str(rr, 12, "||", "w-mid")
            put_str(rr, 40, "||", "w-mid")
        put_str(7, 20, "ce_comm_v2 RING", "p-bone")
    elif kind == "8x-hypercube":
        for i, (r0, c0) in enumerate([(1, 2), (1, 15), (1, 28), (1, 41), (9, 2), (9, 15), (9, 28), (9, 41)]):
            draw_die(r0, c0, 5, 11, f"SM120·{i}", "s-hi" if i < 4 else "s-mid")
        put_str(7, 4, "PIX(r^1)  -->  PHB(r^2)  -->  SYS(r^4) HYPERCUBE", "w-hi")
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
    elif kind == "hybrid-5090":
        draw_die(1, 2, 5, 22, "4x RTX 5090 · HOT", "s-hi")
        draw_die(1, 30, 5, 22, "AVX-512 · COLD MoE", "w-hi")
        put_str(3, 24, "<===>", "p-bone")
        put_str(7, 15, "in-graph bit-exact CUDA", "s-mid")
        draw_die(9, 11, 5, 32, "io_uring NVMe · ENGRAM v2", "s-mid")
    elif kind == "8x-b300":
        for i in range(4):
            draw_die(1, 2 + i * 13, 4, 11, f"B300·{i}", "s-hi")
            draw_die(10, 2 + i * 13, 4, 11, f"B300·{i+4}", "s-mid")
        put_str(6, 7, "=========== NVLINK 5 · NVSWITCH ===========", "w-hi")
        put_str(8, 12, "SM_103A · 148-SM LATENCY SPECIALIZED", "p-bone")
    else:
        return generate_topology_plate("4x-ring", seed=seed)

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
        "hero_ship": generate_ship_plate(),
        "topologies": {
            k: generate_topology_plate(k)
            for k in ("4x-ring", "8x-hypercube", "1x-5090-uva", "hybrid-5090", "8x-b300")
        },
    }
    out_path = os.path.join(OUT_DIR, "assets", "plates.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(plates, fh, indent=2)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
