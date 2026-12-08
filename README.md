# thepiratelab.com

Archival silicon monograph & agent-first inference recipe portal for **The Pirate Lab**.

Live site: **https://thepiratelab.com**

![The Pirate Lab — Plate 00](previews/hero_plate_preview.png)

## Architecture

Zero-dependency static HTML/CSS/JS hosted directly on GitHub Pages (`CNAME` + `.nojekyll`),
built from machine-readable recipe catalogs: the vLLM-Moet catalog (`recipes/catalog.json` in that
repo) and this repo's `catalog.local.json` for plates of engines that live elsewhere:

- `gen_ascii_plates.py` — draws the plates into `assets/plates.json`. The hero *Flying Dutchman*
  is modelled procedurally (sails, hull, rigging, sea, lanterns), rasterised into supersampled
  luminance/material buffers and converted to characters: density ramps for tonal surfaces,
  direction-aware strokes for rigging. Each plate is plain text plus a tiny per-cell colour map
  (PNG). Two sizes are emitted (228×100 for desktop, 132×58 for phones), plus the per-recipe
  hardware topology specimens. Deterministic; needs only `numpy` + `Pillow`.
- `build_site.py` — reads the two catalogs + `assets/plates.json` and emits `index.html`
  (hero plate, index of plates, method), `catalog.json` (the feed: the vLLM-Moet catalog followed by
  the local plates), the recipe monograph plates (`recipes/<id>.html` + clean extensionless
  `recipes/<id>/index.html`) and `previews/og.html` (the 1200×630 source page of the social card).
  The editorial part of each plate (headline metrics, notes, specimen) lives in `RECIPE_META` there.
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

## Plates for engines outside vLLM-Moet

`catalog.local.json` holds the plates that are not vLLM-Moet recipes — today one: **HeavyMetal**
([kacper-daftcode/HeavyMetal](https://github.com/kacper-daftcode/HeavyMetal)), the native Metal 4.1
engine for Apple Silicon. Such an entry sets `engine`, `repo_url` and `install` instead of `docker`,
and carries its own `agent_prompt`; the plate then links to that repo's documents and shows a host
manifest for an engine built on the machine (memory per profile, system, licence) instead of a
container manifest. To add one: an entry in `catalog.local.json`, its `RECIPE_META` block in
`build_site.py`, a hardware group in `HW_FILTERS`, and a topology specimen in `gen_ascii_plates.py`.

The numbers on the HeavyMetal plate are the ones its README publishes for release v0.2.0
(*Measured Silicon Performance*, Apple M5 Max, 128 GB) and `docs/ARCHITECTURE.md`.

## Design notes

- Never put a CSS `filter` (or a lingering CSS animation) on an ancestor of `.ascii-art`:
  Chromium then skips the `background-clip: text` paint and the plate disappears.
- The plate is sized from its container (`cqw`) and the viewport height, so the whole ship stays
  above the fold on laptops; `app.js` only steps in if a browser enforces a minimum font size.

![Recipe plate](previews/recipe_herobox_preview.png)

## License

Apache License 2.0.
