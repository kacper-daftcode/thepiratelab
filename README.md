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
  The editorial part of each plate (subtitle, figures, notes, quality gate, specimen) lives in
  `RECIPE_META` there, checked by `lint_editorial()` against the [editorial rules](#editorial-rules);
  the [order of the index](#order-of-the-index) is `INDEX_ORDER`, checked by `lint_order()`. Nothing
  is written until both pass.
- `assets/style.css` — the whole design system: obsidian paper, bone/sage/brass inks, three
  typographic voices (Cormorant Garamond capitals & italics, Newsreader body, IBM Plex Mono
  metadata). The ASCII art is painted through its colour map with `background-clip: text`, so the
  page ships ~18 KB of text instead of thousands of coloured `<span>`s.
- `assets/app.js` — progressive enhancement only: 1-click *Copy prompt*, hardware filtering of
  the index, and the font-aware reveal of the lithograph. The site works without it.
- `tools/render_previews.py` — re-renders `previews/*.png` from the real pages with headless
  Chrome (see the docstring for the two commands).
- `tools/audit_layout.py` — loads every built page in the same headless Chrome at 25 viewport
  widths (320–1920 px) and reports any text that leaves its box, runs into its neighbour or wraps
  where it should not.

## Rebuilding after a `vLLM-Moet` recipe update

```bash
python3 gen_ascii_plates.py        # only when the plates themselves change
python3 build_site.py --catalog /workspace/vllm-moet/recipes/catalog.json
```

The catalog supplies the facts (name, hardware, image, checkpoints, documents); the words on a plate
are this repo's. When the measurements of a recipe change, update its block in `RECIPE_META` to
match; a new recipe needs a block of its own and a place in `INDEX_ORDER`
([Order of the index](#order-of-the-index)). A recipe that leaves the catalog takes its plate with
it: drop its block and its place in `INDEX_ORDER`, and the build deletes its pages from `recipes/`.
The build prints every editorial problem and writes nothing until there are none.

Then check the layout of what was built, and after a visual change refresh the social card and the
recipe preview:

```bash
docker run -d --rm --name tpl-chrome -p 127.0.0.1:9222:9222 -v "$PWD":/site:ro chromedp/headless-shell:latest
python3 tools/audit_layout.py      # every page at 25 widths; exits 1 on any overflow, overlap or stray wrap
python3 tools/render_previews.py   # only after a visual change
docker stop tpl-chrome
```

## Plates for engines outside vLLM-Moet

`catalog.local.json` holds the plates that are not vLLM-Moet recipes — today two Apple Silicon plates powered by **HeavyMetal**
([kacper-daftcode/HeavyMetal](https://github.com/kacper-daftcode/HeavyMetal)), the native Metal 4.1
engine for Apple Silicon: `nemochonk-nano-m5max` and `heavymetal-m5max`. Such an entry sets `engine`, `repo_url` and `install` instead of `docker`,
and carries its own `agent_prompt`; the plate then links to that repo's documents and shows a host
manifest for an engine built on the machine (memory per profile, system, licence) instead of a
container manifest. To add one: an entry in `catalog.local.json`, its `RECIPE_META` block and its
place in `INDEX_ORDER` in `build_site.py`, a GPU type in `HW_FILTERS` when its hardware is a new one
([Hardware filter](#hardware-filter)), and a topology specimen in `gen_ascii_plates.py`.

The numbers on the HeavyMetal plates are the ones its README publishes for release v0.4.0
(*Measured Silicon Performance*, Apple M5 Max, 128 GB), `docs/ARCHITECTURE.md` and the
`thepiratelab/NemoChonk-Nano-95B-A7B-HMQ` / `thepiratelab/Dory2.0-4B-HMQ` /
`thepiratelab/Qwen4-35B-A3B-HMQ-3b` model cards.

## Order of the index

The lab's best results come first, and the heading of the index says so ("best first").
The order is editorial and kept by hand in `INDEX_ORDER` (`build_site.py`), whatever order the
catalogs keep. It is not computed, because no single figure ranks a 35B model on one card against a
1T+ model on eight: sorted by decode speed, the index put the first above both 1T+ plates and
scattered the plates of one model across the list.

- **Models stand in the order the lab ranks their results.** The flagship leads
  (DeepSeek-V4.1-Flash on 4× RTX PRO 6000), then Mistral 5, then the largest models, and so on
  down. This part is a judgment: when a new model arrives, its place is the site owner's call.
- **The plates of one model sit together, the faster configuration first** (single-stream decode
  speed, a range by its low end). A new configuration of a model goes next to its other plates.
- **Every plate is placed on purpose.** A plate that is in the catalogs but not in `INDEX_ORDER`
  does not land at the end of the list: the build stops until it is given a place.

`lint_order()` checks the last two. A plate's numeral is its position, so it moves when a plate is
placed above it: link to a plate by its id (`/recipes/<id>`), never by its number.

## Hardware filter

The filters above the index are GPU types (`RTX PRO 6000`, `RTX 5090`, `B300`, `Apple Silicon`),
never a type with a number of cards: a bar that mixes the two leaves plates out of the filters they
belong to. A plate is listed under every type its hardware line names, so a recipe for RTX 5090s or
RTX PRO 6000s is found under both. `HW_FILTERS` (`build_site.py`) holds the types and the words of a
hardware line that name them; nothing is kept per plate, and the build stops on a plate that no
filter finds.

## Editorial rules

A plate is read by an engineer who knows inference but has never seen this lab's build logs.
`build_site.py` enforces what can be checked mechanically and stops the build otherwise:

- **No build revisions.** `-r43`, `r18`, `cr7` and the like name our own iterations. The image tag
  in the manifest and in the agent prompt is the only place a reader needs one; the copy compares
  against stock or official baselines, never against our previous build. When a catalog name
  carries a revision, the plate's block sets the `name` the prompt uses instead.
- **No test bookkeeping.** "0 Xids", "0 rollbacks", "0 errors" say that nothing broke, which is not
  a result. State what was measured: an accuracy score, a needle-in-a-haystack run, bit-exactness.
- **Plain words for concurrency and benchmarks.** `1 stream`, `8 streams` (not `C=1`, `C=8`); no
  clipped words or bench nicknames in a figure (`pk`, `agg`, `PF`, `BRRR`). A note may name a
  public benchmark once, with its author.
- **The same three figures in every index row**: decode speed on one stream, on N streams, and the
  context window (`stats`). Both speeds must also appear among the four figures of the plate
  (`hb_metrics`), so the index never claims what the plate does not show. A range (`251–291 tok/s`)
  is for figures the catalog itself reports per workload. The single-stream figure also orders the
  plates of one model, so it is the catalog's lead figure for the recipe's default launch settings,
  low end first when it is a range. A peak that needs another setting goes on the plate with that
  setting named, and a host condition that matters (a raised power limit) goes in the figure's
  annotation.
- **Budgets.** Subtitle 44 characters; coords two lines of 30; index figure 13; plate figure:
  label 13, value 13, annotation 26; four notes of at most 500 characters and 8 `<code>` spans
  each; quality gate 150; summary 90–170. They are what fits each cell on one line at the
  narrowest width where it is meant to (`LIMITS` in `build_site.py`).

What the build cannot check: every number on a plate must be in the catalog or in the documents the
plate links to, with the conditions that matter next to it (power limit, workload, checkpoint
release) when they differ from the plate's own; and a note explains one mechanism in a sentence or
two instead of listing switches.

## Design notes

- The index row and the head of a plate are sized for the budgets above: change a budget and the
  layout together, then run `tools/audit_layout.py`. Figures in the index are clipped with an
  ellipsis rather than allowed to run into their neighbour.

- Never put a CSS `filter` (or a lingering CSS animation) on an ancestor of `.ascii-art`:
  Chromium then skips the `background-clip: text` paint and the plate disappears.
- The plate is sized from its container (`cqw`) and the viewport height, so the whole ship stays
  above the fold on laptops; `app.js` only steps in if a browser enforces a minimum font size.

![Recipe plate](previews/recipe_herobox_preview.png)

## License

Apache License 2.0.
