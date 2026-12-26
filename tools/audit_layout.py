#!/usr/bin/env python3
"""Check the built pages for text that leaves its box or runs into its neighbour.

Loads every page in headless Chrome at a ladder of viewport widths (320-1920 px, both sides of
every breakpoint) and measures the ink of each label and figure:

  OVERFLOW  the text is wider than the box that holds it, or is cut off
  OVERLAP   two cells of the same row or group intersect
  TIGHT     two cells that share a line sit closer than the gap the layout keeps between them
  PLATE     an ASCII plate does not fit its stage, or its text does not fit its frame
  OFFSET    a topology specimen does not sit in the middle of its frame
  WRAP      a field that is meant to sit on one line takes two
  PAGE      the page scrolls sideways

It prints the findings and exits 1 if there are any. Run it after a plate is added or changed and
after any change to assets/style.css:

  docker run -d --rm --name tpl-chrome -p 127.0.0.1:9222:9222 \\
      -v "$PWD":/site:ro chromedp/headless-shell:latest
  python3 tools/audit_layout.py            # every page; add page paths to check only those
  docker stop tpl-chrome

Without Docker, any Chrome will do: start it with --headless=new --remote-debugging-port=9222 and
tell the audit where the build is, as Chrome sees it:

  python3 tools/audit_layout.py --site-url "file://$PWD/"

Needs: pip install -r tools/requirements.txt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import urllib.request

import websockets

SITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Both sides of every breakpoint in assets/style.css, plus common phone, tablet and desktop widths.
WIDTHS = [320, 359, 360, 390, 414, 480, 481, 600, 720, 721, 768, 860, 861, 900, 901, 960, 961,
          1024, 1100, 1180, 1181, 1200, 1264, 1440, 1920]

# Runs in the page. `ink` is the extent of an element's visible text (screen-reader-only text
# does not count); a box is what the layout gave the element.
AUDIT_JS = r"""
(() => {
  const out = [];
  const shown = (el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0 && !el.closest('[hidden]'); };
  const name = (el) => (typeof el.className === 'string' && el.className ? '.' + el.className.split(' ')[0] : el.tagName.toLowerCase());
  const text = (el) => el.textContent.replace(/\s+/g, ' ').trim().slice(0, 60);
  const ink = (el) => {
    let L = Infinity, T = Infinity, R = -Infinity, B = -Infinity;
    const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      if (!n.nodeValue.trim() || n.parentElement.closest('.visually-hidden')) continue;
      if (getComputedStyle(n.parentElement).visibility === 'hidden') continue;
      const range = document.createRange();
      range.selectNodeContents(n);
      for (const q of range.getClientRects()) { L = Math.min(L, q.left); T = Math.min(T, q.top); R = Math.max(R, q.right); B = Math.max(B, q.bottom); }
    }
    if (L === Infinity) { const q = el.getBoundingClientRect(); L = q.left; T = q.top; R = q.right; B = q.bottom; }
    return {left: L, top: T, right: R, bottom: B, width: R - L, height: B - T};
  };

  const page = document.documentElement;
  if (page.scrollWidth > page.clientWidth) out.push(`PAGE      scrolls sideways: ${page.scrollWidth}px of content in ${page.clientWidth}px`);

  const boxed = '.row-num, .row-title, .row-sub, .row-hw > span, .row-stat dt, .row-stat dd, .hb-label, .hb-value, .hb-sub,'
              + ' .plate-title, .plate-binomial, .plate-coords, .plate-kicker, .spec-table th, .spec-table td,'
              + ' .plate-nav a > span, .filter-btn, .filter-count, .nav-links a, .quality-gate, .prompt-foot span,'
              + ' .copy-btn, .notes-list li, .prompt-body, .plate-links a';
  document.querySelectorAll(boxed).forEach((el) => {
    if (!shown(el) || el.closest('.visually-hidden')) return;
    const box = el.getBoundingClientRect(), i = ink(el), cs = getComputedStyle(el);
    const cut = el.scrollWidth > el.clientWidth + 1 && (cs.overflow !== 'visible' || cs.textOverflow === 'ellipsis');
    if (i.right > box.right + 1.5 || i.left < box.left - 1.5 || cut)
      out.push(`OVERFLOW  ${name(el)}: ${Math.round(i.width)}px of text in a ${Math.round(box.width)}px box${cut ? ' (cut off)' : ''} | ${text(el)}`);
  });

  const groups = [
    ['.plate-row', '.row-num, .row-title, .row-sub, .row-hw > span, .row-stat dt, .row-stat dd, .copy-btn, .row-arrow'],
    ['.herobox-metrics', '.hb-label, .hb-value, .hb-sub'],
    ['.plate-head', '.plate-kicker, .plate-title, .plate-binomial, .plate-coords'],
    ['.plate-nav', 'a'],
    ['.topbar-inner', '.brand, .nav-links a'],
    ['.filter-row', '.filter-btn, .filter-count'],
    ['.prompt-head', '.prompt-title, .copy-btn'],
    ['.spec-table tr', 'th, td'],
    ['.plate-colophon', 'span'],
  ];
  for (const [group, cells] of groups) {
    document.querySelectorAll(group).forEach((box) => {
      const els = Array.from(box.querySelectorAll(cells)).filter(shown), rects = els.map(ink);
      for (let a = 0; a < els.length; a++) for (let b = a + 1; b < els.length; b++) {
        if (els[a].contains(els[b]) || els[b].contains(els[a])) continue;
        const ox = Math.min(rects[a].right, rects[b].right) - Math.max(rects[a].left, rects[b].left);
        const oy = Math.min(rects[a].bottom, rects[b].bottom) - Math.max(rects[a].top, rects[b].top);
        if (ox > 1.5 && oy > 1.5) out.push(`OVERLAP   ${name(els[a])} "${text(els[a])}" and ${name(els[b])} "${text(els[b])}" (${Math.round(ox)}x${Math.round(oy)}px)`);
      }
    });
  }

  // Cells that share a line keep a gap: an overlap is caught above, but two cells that merely touch
  // (a numeral that fills its column and stops a hair short of the name) read as one word.
  const sameLine = (a, b) => Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1.5;
  const tight = (box, left, right, min) => {
    const a = box.querySelector(left), b = box.querySelector(right);
    if (!a || !b || !shown(a) || !shown(b)) return;
    const ia = ink(a), ib = ink(b), gap = ib.left - ia.right;
    if (sameLine(ia, ib) && gap < min)
      out.push(`TIGHT     ${name(a)} "${text(a)}" ends ${Math.round(gap * 10) / 10}px before ${name(b)} "${text(b)}" (the layout keeps ${min}px)`);
  };
  document.querySelectorAll('.plate-row').forEach((row) => {
    tight(row, '.row-num', '.row-title', 12);
    tight(row, '.row-title', '.row-hw', 10);
    tight(row, '.row-sub', '.row-hw', 10);
    tight(row, '.row-hw', '.row-stats', 10);
    tight(row, '.row-stats', '.row-actions', 10);
    const figures = Array.from(row.querySelectorAll('.row-stat')).filter(shown);
    for (let k = 0; k + 1 < figures.length; k++) {
      const ia = ink(figures[k]), ib = ink(figures[k + 1]), gap = ib.left - ia.right;
      if (sameLine(ia, ib) && gap < 8)
        out.push(`TIGHT     .row-stat "${text(figures[k])}" ends ${Math.round(gap * 10) / 10}px before "${text(figures[k + 1])}" (the layout keeps 8px)`);
    }
  });

  // The lithograph: the frame that is shown lies within its stage (scaled or not) and holds all its rows.
  document.querySelectorAll('.ascii-stage').forEach((stage) => {
    const s = stage.getBoundingClientRect();
    stage.querySelectorAll('.ascii-frame').forEach((frame) => {
      if (!shown(frame)) return;
      const f = frame.getBoundingClientRect(), art = frame.querySelector('.ascii-art');
      if (f.left < s.left - 1.5 || f.right > s.right + 1.5)
        out.push(`PLATE     the frame spans ${Math.round(f.left)}..${Math.round(f.right)}px, its stage ${Math.round(s.left)}..${Math.round(s.right)}px`);
      if (Math.abs((f.left + f.right) / 2 - (s.left + s.right) / 2) > 1.5)
        out.push(`PLATE     the frame is ${Math.round(((f.left + f.right) - (s.left + s.right)) / 2 * 10) / 10}px off the centre of its stage`);
      if (f.top < s.top - 1.5 || f.bottom > s.bottom + 1.5)
        out.push(`PLATE     the frame spans ${Math.round(f.top)}..${Math.round(f.bottom)}px down the page, its stage ${Math.round(s.top)}..${Math.round(s.bottom)}px`);
      if (art && (art.scrollHeight > art.clientHeight + 1 || art.scrollWidth > art.clientWidth + 1))
        out.push(`PLATE     ${art.scrollWidth}x${art.scrollHeight}px of text in a ${art.clientWidth}x${art.clientHeight}px frame`);
      const sparks = frame.querySelector('.ascii-sparks');
      if (art && sparks) {
        const a = art.getBoundingClientRect(), q = sparks.getBoundingClientRect();
        if (Math.abs(a.left - q.left) > 1.5 || Math.abs(a.top - q.top) > 1.5 || Math.abs(a.right - q.right) > 1.5 || Math.abs(a.bottom - q.bottom) > 1.5)
          out.push('PLATE     the sparks layer does not cover the lithograph');
      }
    });
  });

  // A link of a plate (a source document, a way onward from a signpost) stays inside its row of links.
  document.querySelectorAll('.plate-links').forEach((nav) => {
    const n = nav.getBoundingClientRect();
    nav.querySelectorAll('a').forEach((a) => {
      const r = a.getBoundingClientRect();
      if (shown(a) && (r.right > n.right + 1.5 || r.left < n.left - 1.5))
        out.push(`OVERFLOW  .plate-links a: the link spans ${Math.round(r.left)}..${Math.round(r.right)}px, its row ${Math.round(n.left)}..${Math.round(n.right)}px | ${text(a)}`);
    });
  });

  // A topology specimen sits in the middle of its frame, unless it is wider and scrolls inside it.
  document.querySelectorAll('.topo-art').forEach((frame) => {
    const block = frame.querySelector('.topo-block');
    if (!block || !shown(frame) || frame.scrollWidth > frame.clientWidth + 1) return;
    const f = frame.getBoundingClientRect(), b = ink(block);
    const dx = (b.left + b.right) / 2 - (f.left + f.right) / 2, dy = (b.top + b.bottom) / 2 - (f.top + f.bottom) / 2;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2)
      out.push(`OFFSET    the specimen is ${Math.round(dx * 10) / 10}px right and ${Math.round(dy * 10) / 10}px below the centre of its frame`);
  });

  document.querySelectorAll('.row-stat dd, .row-stat dt, .hb-value, .hb-label, .row-hw > span, .plate-kicker, .filter-count').forEach((el) => {
    if (!shown(el)) return;
    const lines = Math.round(ink(el).height / (parseFloat(getComputedStyle(el).lineHeight) || 16));
    if (lines > 1) out.push(`WRAP      ${name(el)} takes ${lines} lines | ${text(el)}`);
  });
  return out;
})()
"""


class Page:
    """One tab of a headless Chrome, driven over the DevTools protocol."""

    def __init__(self, ws) -> None:
        self.ws, self.n, self.session = ws, 0, None

    async def send(self, method: str, params: dict | None = None, *, root: bool = False) -> dict:
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params or {}}
        if self.session and not root:
            msg["sessionId"] = self.session
        await self.ws.send(json.dumps(msg))
        while True:
            data = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=90))
            if data.get("id") == self.n:
                if "error" in data:
                    raise RuntimeError(f"{method}: {data['error']}")
                return data.get("result", {})

    async def evaluate(self, expr: str):
        res = await self.send("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        if "exceptionDetails" in res:
            raise RuntimeError(json.dumps(res["exceptionDetails"])[:400])
        return res.get("result", {}).get("value")

    async def resize(self, width: int) -> None:
        # phones have overlay scrollbars; a desktop viewport keeps its classic one, the tighter case
        phone = width < 600
        await self.send("Emulation.setDeviceMetricsOverride",
                        {"width": width, "height": 844 if phone else 900, "deviceScaleFactor": 1, "mobile": phone})


# what sends the reader on: the script of a signpost, or a meta refresh
REFRESH = re.compile(r'(?:<script>location\.replace\("(?:[^"\\]|\\.)*"\)</script>|<meta http-equiv="refresh"[^>]*>)\s*')


def is_signpost(rel: str) -> bool:
    """A page that sends the reader on at once (build_site.py, REDIRECTS). It still has a layout, the
    one a reader without JavaScript sees, so the audit loads it with the forward taken out; left in,
    the browser would leave for the page it points to."""
    with open(os.path.join(SITE_DIR, rel), encoding="utf-8") as fh:
        return bool(REFRESH.search(fh.read(4096)))


def built_pages(site_url: str) -> list[str]:
    """Every page a reader can land on: the index, the plates and signposts, and the page for an
    address that holds none (its assets are addressed from the root, so only a site served over
    http from its root can show it)."""
    recipes = os.path.join(SITE_DIR, "recipes")
    flat = sorted(f"recipes/{f}" for f in os.listdir(recipes) if f.endswith(".html") and f != "index.html")
    lost = ["404.html"] if site_url.startswith("http") and os.path.exists(os.path.join(SITE_DIR, "404.html")) else []
    return ["index.html", *flat, *lost]


async def audit(chrome: str, site_url: str, pages: list[str], widths: list[int]) -> int:
    with urllib.request.urlopen(f"{chrome}/json/version", timeout=10) as fh:
        ws_url = json.load(fh)["webSocketDebuggerUrl"]
    findings = 0
    async with websockets.connect(ws_url, max_size=None) as ws:
        page = Page(ws)
        target = (await page.send("Target.createTarget", {"url": "about:blank"}, root=True))["targetId"]
        page.session = (await page.send("Target.attachToTarget", {"targetId": target, "flatten": True}, root=True))["sessionId"]
        try:
            await page.send("Page.enable")
            await page.send("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
            for rel in pages:
                await page.resize(widths[0])
                if is_signpost(rel):
                    # the index stands in for the address while the page is written into the tab
                    # without its forward; a <base> keeps its relative addresses where they were
                    with open(os.path.join(SITE_DIR, rel), encoding="utf-8") as fh:
                        source = REFRESH.sub("", fh.read()).replace("<head>", f'<head><base href="{site_url + rel}">', 1)
                    await page.send("Page.navigate", {"url": site_url + "index.html"})
                    await asyncio.sleep(0.6)
                    await page.evaluate(f"document.open(); document.write({json.dumps(source)}); document.close(); true")
                else:
                    await page.send("Page.navigate", {"url": site_url + rel})
                await asyncio.sleep(1.0)
                await page.evaluate("document.fonts.ready.then(() => true)")
                await asyncio.sleep(0.4)
                if not await page.evaluate("!!document.querySelector('.topbar')"):
                    print(f"{rel}: the page did not load from {site_url}")
                    findings += 1
                    continue
                for width in widths:
                    await page.resize(width)
                    # two frames: the layout, then the scripts that react to a resize
                    # (a tab that is not being painted gets no frame: the timer keeps the audit moving,
                    # and the measurements force layout themselves)
                    await page.evaluate(
                        "new Promise((done) => { const t = setTimeout(() => done(false), 1500);"
                        " requestAnimationFrame(() => requestAnimationFrame(() => { clearTimeout(t); done(true); })); })")
                    for line in await page.evaluate(AUDIT_JS):
                        findings += 1
                        print(f"{rel} @ {width}px  {line}")
        finally:
            await page.send("Target.closeTarget", {"targetId": target}, root=True)
    return findings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="*", help="pages relative to the site root (default: index.html and every recipes/<id>.html)")
    ap.add_argument("--chrome", default="http://127.0.0.1:9222", help="Chrome DevTools HTTP endpoint")
    ap.add_argument("--site-url", default="file:///site/", help="base URL of the built site as Chrome sees it")
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)), help="viewport widths in px, comma-separated")
    args = ap.parse_args()

    pages = args.pages or built_pages(args.site_url)
    widths = [int(w) for w in args.widths.split(",")]
    findings = asyncio.run(audit(args.chrome, args.site_url, pages, widths))
    print(f"{len(pages)} page(s) x {len(widths)} widths: {findings} finding(s)")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
