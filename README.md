# thepiratelab.com

Archival silicon monograph & agent-first inference recipe portal for **The Pirate Lab**.

Live site: **https://thepiratelab.com**

![The Pirate Lab — Plate 00](previews/hero_plate_preview.png)

## Architecture

Zero-dependency static HTML/CSS/JS hosted directly on GitHub Pages (`CNAME` + `.nojekyll`),
built from machine-readable recipe catalogs (`recipes/catalog.json`):

- `gen_ascii_plates.py` — draws the plates into `assets/plates.json`. The hero *Flying Dutchman*
  is modelled procedurally (sails, hull, rigging, sea, lanterns), rasterised into supersampled
  luminance/material buffers and converted to characters: density ramps for tonal surfaces,
  direction-aware strokes for rigging. Each plate is plain text plus a tiny per-cell colour map
  (PNG). Two sizes are emitted (228×100 for desktop, 132×58 for phones), plus the per-recipe
  hardware topology specimens. Deterministic; needs only `numpy` + `Pillow`.
- `build_site.py` — reads `recipes/catalog.json` + `assets/plates.json` and emits `index.html`
  (hero plate, index of plates, method), `catalog.json`, the 10 recipe monograph plates
  (`recipes/<id>.html` + clean extensionless `recipes/<id>/index.html`) and `previews/og.html`
  (the 1200×630 source page of the social card).
- `assets/style.css` — the whole design system: obsidian paper, bone/sage/brass inks, three
  typographic voices (Cormorant Garamond capitals & italics, Newsreader body, IBM Plex Mono
  metadata). The ASCII art is painted through its colour map with `background-clip: text`, so the
  page ships ~18 KB of text instead of thousands of coloured `<span>`s.
- `assets/app.js` — progressive enhancement only: 1-click *Copy prompt*, hardware filtering of
  the index, and the font-aware reveal of the lithograph. The site works without it.
- `tools/render_previews.py` — re-renders `previews/*.png` from the real pages with headless
  Chrome (see the docstring for the two commands).

## Rebuilding after a `vLLM-Moet` recipe update

```bash
python3 gen_ascii_plates.py        # only when the plates themselves change
python3 build_site.py --catalog /workspace/vllm-moet/recipes/catalog.json
```

After a visual change, refresh the social card and the recipe preview:

```bash
docker run -d --rm --name tpl-chrome -p 127.0.0.1:9222:9222 -v "$PWD":/site:ro chromedp/headless-shell:latest
python3 tools/render_previews.py
docker stop tpl-chrome
```

## Design notes

- Never put a CSS `filter` (or a lingering CSS animation) on an ancestor of `.ascii-art`:
  Chromium then skips the `background-clip: text` paint and the plate disappears.
- The plate is sized from its container (`cqw`) and the viewport height, so the whole ship stays
  above the fold on laptops; `app.js` only steps in if a browser enforces a minimum font size.

![Recipe plate](previews/recipe_herobox_preview.png)

## License

Apache License 2.0.
