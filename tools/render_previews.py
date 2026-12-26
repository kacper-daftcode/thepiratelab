#!/usr/bin/env python3
"""Render the preview images in previews/ and the raster icons from the real pages with headless Chrome.

  previews/hero_plate_preview.png     1200x630 social card (from previews/og.html)
  previews/recipe_herobox_preview.png a recipe plate as it renders on the site
  apple-touch-icon.png, favicon.ico   favicon.svg for the clients that ask for a fixed raster path

Start a headless Chrome with the site mounted at /site, then run this script:

  docker run -d --rm --name tpl-chrome -p 127.0.0.1:9222:9222 \\
      -v "$PWD":/site:ro chromedp/headless-shell:latest
  python3 tools/render_previews.py
  docker stop tpl-chrome

Without Docker: any Chrome started with --headless=new --remote-debugging-port=9222, and
--site-url "file://$PWD/".

Needs: pip install -r tools/requirements.txt
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import urllib.request

import websockets
from PIL import Image

SITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Page:
    def __init__(self, ws) -> None:
        self.ws, self.n, self.session = ws, 0, None

    async def send(self, method: str, params: dict | None = None, *, root: bool = False) -> dict:
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params or {}}
        if self.session and not root:
            msg["sessionId"] = self.session
        await self.ws.send(json.dumps(msg))
        while True:
            data = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=60))
            if data.get("id") == self.n:
                if "error" in data:
                    raise RuntimeError(f"{method}: {data['error']}")
                return data.get("result", {})

    async def evaluate(self, expr: str):
        res = await self.send("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        return res.get("result", {}).get("value")

    async def shot(self, url: str, width: int, height: int, clip: str | None = None, pad: int = 0) -> Image.Image:
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 2, "mobile": False},
        )
        # static render: lanterns lit, no entrance animation
        await self.send("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
        await self.send("Page.navigate", {"url": url})
        await asyncio.sleep(1.0)
        await self.evaluate("document.fonts.ready.then(() => true)")
        # the paper grain is invisible at preview size and only bloats the PNG
        await self.evaluate("document.documentElement.style.setProperty('--grain', 'none')")
        await asyncio.sleep(0.6)
        data = (await self.send("Page.captureScreenshot", {"format": "png"}))["data"]
        img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        if clip:  # crop from a plain viewport capture (the viewport must be tall enough to contain it)
            box = await self.evaluate(
                f"(() => {{ const b = document.querySelector({json.dumps(clip)}).getBoundingClientRect();"
                " return [b.left, b.top, b.right, b.bottom]; })()"
            )
            left, top, right, bottom = box
            img = img.crop(tuple(int(round(v * 2)) for v in (left - pad, top - pad, right + pad, bottom + pad)))
        return img


    async def icon(self, url: str, size: int, *, opaque: tuple[int, int, int] | None) -> Image.Image:
        """favicon.svg rendered at `size` pixels: on a solid colour (a touch icon has no transparency)
        or with its rounded corners left clear."""
        await self.send("Emulation.setDeviceMetricsOverride", {"width": size, "height": size, "deviceScaleFactor": 4, "mobile": False})
        r, g, b = opaque or (0, 0, 0)
        await self.send("Emulation.setDefaultBackgroundColorOverride", {"color": {"r": r, "g": g, "b": b, "a": 1 if opaque else 0}})
        await self.send("Page.navigate", {"url": url})
        await asyncio.sleep(0.6)
        data = (await self.send("Page.captureScreenshot", {"format": "png"}))["data"]
        await self.send("Emulation.setDefaultBackgroundColorOverride", {})
        img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB" if opaque else "RGBA")
        return img.resize((size, size), Image.LANCZOS)


def save_png(img: Image.Image, name: str, width: int) -> None:
    height = round(img.height * width / img.width)
    out = img.resize((width, height), Image.LANCZOS).quantize(colors=256, method=Image.MEDIANCUT)
    path = os.path.join(SITE_DIR, "previews", name)
    out.save(path, optimize=True)
    print(f"{name}: {width}x{height}, {os.path.getsize(path) / 1024:.0f} KB")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chrome", default="http://127.0.0.1:9222", help="Chrome DevTools HTTP endpoint")
    ap.add_argument("--site-url", default="file:///site/", help="Base URL of the built site as Chrome sees it")
    ap.add_argument("--recipe", default="glm53-exl3-4xpro6000", help="Recipe id for the plate preview")
    args = ap.parse_args()

    with urllib.request.urlopen(f"{args.chrome}/json/version", timeout=10) as fh:
        ws_url = json.load(fh)["webSocketDebuggerUrl"]
    async with websockets.connect(ws_url, max_size=None) as ws:
        page = Page(ws)
        target = (await page.send("Target.createTarget", {"url": "about:blank"}, root=True))["targetId"]
        page.session = (await page.send("Target.attachToTarget", {"targetId": target, "flatten": True}, root=True))["sessionId"]
        try:
            await page.send("Page.enable")
            card = await page.shot(f"{args.site_url}previews/og.html", 1200, 630)
            save_png(card, "hero_plate_preview.png", 1200)
            plate = await page.shot(f"{args.site_url}recipes/{args.recipe}.html", 1240, 1200, clip=".recipe-plate", pad=20)
            save_png(plate, "recipe_herobox_preview.png", 1200)
            # The icon in the two raster forms that are asked for by a fixed path: the home-screen icon
            # (opaque, the tile's own colour to its corners) and the legacy .ico (corners clear).
            touch = await page.icon(f"{args.site_url}favicon.svg", 180, opaque=(0x0b, 0x0e, 0x0b))
            touch.save(os.path.join(SITE_DIR, "apple-touch-icon.png"), optimize=True)
            ico = await page.icon(f"{args.site_url}favicon.svg", 48, opaque=None)
            ico.save(os.path.join(SITE_DIR, "favicon.ico"), sizes=[(16, 16), (32, 32), (48, 48)])
            print("apple-touch-icon.png: 180x180 · favicon.ico: 16, 32, 48")
        finally:
            await page.send("Target.closeTarget", {"targetId": target}, root=True)


if __name__ == "__main__":
    asyncio.run(main())
