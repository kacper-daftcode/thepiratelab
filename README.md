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
  Beside the pages it writes what a static host needs: `404.html`, `recipes/index.html` (the address
  left when an id is trimmed from a plate's URL), `sitemap.xml`, `robots.txt` and `llms.txt` (the
  index in plain text, for the agents the site is written for). Every file is rendered before the
  first one is written, so a build that stops leaves the site on disk as it was. What reads like an
  e-mail address in the text of a page (the contact address, an image tag such as `name@v1.2.3`) is
  set between `<!--email_off-->` comments (`shield_addresses()`): the CDN in front of the site
  would otherwise replace it with a placeholder and a script that puts it back.
  The editorial part of each plate (subtitle, figures, notes, quality gate, specimen) lives in
  `RECIPE_META` there, checked by `lint_editorial()` against the [editorial rules](#editorial-rules);
  the [order of the index](#order-of-the-index) is `INDEX_ORDER`, checked by `lint_order()`. Nothing
  is written until both pass.
- `assets/style.css` — the whole design system: obsidian paper, bone/sage/brass inks, three
  typographic voices (Cormorant Garamond capitals & italics, Newsreader body, IBM Plex Mono
  metadata). The ASCII art is painted through its colour map with `background-clip: text`, so the
  page ships ~18 KB of text instead of thousands of coloured `<span>`s.
- `assets/app.js` — progressive enhancement only: 1-click *Copy prompt*, hardware filtering of
  the index (kept in the address as `?hw=<type>`, so a filtered index can be linked to), and the
  font-aware reveal of the lithograph. The site works without it.
- `tools/render_previews.py` — re-renders `previews/*.png` from the real pages with headless
  Chrome, and `apple-touch-icon.png` / `favicon.ico` from `favicon.svg` (see the docstring for the
  two commands).
- `benchmarks/` — measurements taken for plates whose engine publishes no figure for a cell of the
  index: a record of the run in Markdown, its raw results (one JSON line per configuration, every
  round in it) and `bench_http.py`, the client that produced them against a running HeavyMetal
  daemon (standard library only). A plate links the record among its documents.
- `tools/audit_layout.py` — loads every built page (the index, the plates, the signposts with their
  redirect taken out, and `404.html`) in the same headless Chrome at 25 viewport widths (320–1920 px) and reports any text that leaves its box, runs into its neighbour, sits
  closer to it than the gap the layout keeps, or wraps where it should not; it also checks that the
  lithograph fits its stage and that every topology specimen sits in the middle of its frame.

## Rebuilding after a `vLLM-Moet` recipe update

```bash
python3 gen_ascii_plates.py        # only when the plates themselves change
python3 build_site.py --catalog /workspace/vllm-moet/recipes/catalog.json
```

The catalog supplies the facts (name, hardware, image, checkpoints, documents); the words on a plate
are this repo's, and so is its agent prompt: the page composes one four-step prompt for every
vLLM-Moet recipe, while the feed keeps the `agent_prompt` of the upstream catalog untouched. When the measurements of a recipe change, update its block in `RECIPE_META` to
match; a new recipe needs a block of its own and a place in `INDEX_ORDER`
([Order of the index](#order-of-the-index)). A recipe that leaves the catalog takes its plate with
it: drop its block and its place in `INDEX_ORDER`, and the build deletes its pages from `recipes/`.
The build prints every editorial problem and writes nothing until there are none.

Then check the layout of what was built, and after a visual change refresh the social card and the
recipe preview:

```bash
docker run -d --rm --name tpl-chrome -p 127.0.0.1:9222:9222 -v "$PWD":/site:ro chromedp/headless-shell:latest
python3 tools/audit_layout.py      # every page at 25 widths; exits 1 on any overflow, overlap, tight gap or stray wrap
python3 tools/render_previews.py   # only after a visual change
docker stop tpl-chrome
```

Without Docker any Chrome does the same job: start it with `--headless=new
--remote-debugging-port=9222` and pass both tools `--site-url "file://$PWD/"`. The Python packages
the scripts need are in `tools/requirements.txt` (`build_site.py` itself needs none).

Without a vLLM-Moet checkout the site can still be rebuilt from its own feed, because `catalog.json`
is the vLLM-Moet catalog followed by the local plates, and every local plate carries an `engine`:

```bash
python3 -c 'import json, sys; f = json.load(open("catalog.json", encoding="utf-8")); f["recipes"] = [r for r in f["recipes"] if "engine" not in r]; open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(f, indent=2, ensure_ascii=False) + "\n")' /tmp/upstream_catalog.json
python3 build_site.py --catalog /tmp/upstream_catalog.json
```

## Plates for engines outside vLLM-Moet

A plate is one model on one machine, whatever engine runs it. `catalog.local.json` holds the plates
that are not vLLM-Moet recipes — today the models of **HeavyMetal**
([kacper-daftcode/HeavyMetal](https://github.com/kacper-daftcode/HeavyMetal)), the native Metal 4.1
engine for Apple Silicon: `nemochonk-nano-m5max`, `qwen4-35b-hmq-m5max`, `dory2-4b-hmq-m5max` and
`edge0-8b-hmq-m5max`.
An engine never gets a plate of its own: when it gains a model, the model gets a plate, filed under
the model's name like every other (so Qwen4-35B-A3B on an RTX 5090 and on an M5 Max sit together in
the index, and so do the three machines of NemoChonk-Nano).

Such an entry sets `engine`, `repo_url`, `install` and `documents` instead of `docker`, and carries
its own `agent_prompt`, written for that one model. The plate then links to the documents the entry
names (paths in the engine's repo, or full addresses such as a model card) and shows a host manifest
for an engine built on the machine: the pull command, memory and disk of each profile of the model
(`host_requirements.profiles`), the system, the licences of the engine and of the weights
(`license`, `weights_license`), and the documents its figures were taken from
(`headline.measured_in`, the row *Measured in*: an engine's documents do not always agree with each
other, so the plate says which ones it quotes). A profile's `disk` is the free space its steps need,
not the size of the pack: at least the pack in decimal GB plus 1 GB for the clone and the build,
rounded up (the pack's own size stands in the *Hugging Face* row), and the prompt asks for the same
figure. Its `mac_ram` and `active_ram` describe what the prompt's own pull command registers: when
the engine's documents also describe a smaller profile that only another command writes
(Dory2.0-4B on a 16 GB Mac, through `hm init`), the plate says so in a note and does not promise
that memory. A smaller profile that the documents recommend and no command writes (NemoChonk-Nano
on a 64 GB Mac) keeps its line with its conditions in the label; the *Host notes* say it is set by
hand, and the prompt tells the agent to stop and say so.
To add one: an entry in `catalog.local.json`, its `RECIPE_META`
block and its place in `INDEX_ORDER` in `build_site.py`, a GPU type in `HW_FILTERS` when its
hardware is a new one ([Hardware filter](#hardware-filter)), and a topology specimen in
`gen_ascii_plates.py` when the machine is a new one (a specimen names the hardware, so the plates
of one machine share it).

The numbers on the HeavyMetal plates are the ones that repo publishes for release v0.4.0: the README
(*Measured Silicon Performance*, Apple M5 Max, 128 GB) and the model card for NemoChonk-Nano; the
same README table for Qwen4-35B-A3B, with `docs/ARCHITECTURE.md` for its weight format and the model
card of its 3-bit pack (`docs/PERFORMANCE_REVIEW.md` and the engineering report measure later builds
under other conditions and report higher speeds; the plate links them and says so); the
`thepiratelab/Dory2.0-4B-HMQ` model card and the v0.3.0 release notes for Dory2.0-4B; the README and
`docs/ARCHITECTURE.md` for Edge0-8B-A1B. Each plate names its sources in its manifest
(*Measured in*). What the daemon does by default (how many slots it opens, how long a context window
`hm pull` registers, from how much memory) is in none of those documents; it is read from the
release's source (`src/core/model_pull.cpp`, `src/core/config.cpp`), and a plate names such a default
where one of its figures depends on it. Where the repo publishes no figure, the plate shows none
([Editorial rules](#editorial-rules)) until one is measured: the multi-stream and sampled speeds of
Dory2.0-4B and the decode speed of Edge0-8B-A1B were measured for their plates on the plate's own
Mac over live HTTP, and the record of that run (method, every round, the client) is published in
`benchmarks/`, which the two plates link as *Benchmark*.

### Plates that move

A plate's address is public. When a plate is split or renamed, its old id goes into `REDIRECTS`
(`build_site.py`) with the plates that replace it, and the build leaves a signpost at the old
address: a page that sends the reader on at once and names the new plates for anyone it does not
carry along. The forward is a script in the page's head, not a meta refresh: a refresh waits for the
page and its fonts to load, and it would carry a reader without JavaScript to an index that cannot
be filtered for them, past the one page that says where the plate went. `recipes/heavymetal-m5max`,
the plate HeavyMetal had before its models got one each, is such a signpost; it opens the index
filtered to Apple Silicon. The build checks that every signpost points at plates that exist.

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
- **A figure nobody published stays empty.** When the documents a plate links to give no figure for
  a cell of the index (`stats.one` or `stats.many`), that entry is `None`: the row shows a dash, a
  line under the index says what the dash means, and the plate's four figures are other things that
  were measured. A figure is never estimated, and never taken from a log that is not published;
  one measured for a plate is published first, with its method and its raw results (`benchmarks/`).
- **Budgets.** Subtitle 44 characters; coords two lines of 30; a hardware line of the index 21
  (the two lines a catalog's hardware string splits into); index figure 13; plate figure:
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
- The index row has three layouts: five columns from 1181 px, four columns with the figures on a
  second line down to 821 px, and a stack below that, where the name column would be narrower than
  the longest model name. In the four-column layout the hardware column is exactly as wide as a
  hardware line may be (the 21-character budget), and the name takes the rest.
- Nothing in a row is sized for the text it happens to hold today. The numeral column is as wide as
  the widest numeral of the index: the build writes the numerals that may be the widest on every
  row (`data-fit`; which of them wins depends on the typeface) and CSS lays them under the row's own
  numeral as an invisible ruler, so XVIII or XXXVIII never reaches the name beside it. The hardware
  column has a ruler of its own, as long as a hardware line may be, so a browser that draws small
  text larger than asked widens the column instead of pushing the line into the next cell. The
  *Copy prompt* button keeps the width of its longest label the same way, so a row does not shift
  when it turns to *Copied*.

- The topology specimens are drawn by `gen_ascii_plates.py` and by nothing else: a specimen that
  exists only in `assets/plates.json` is lost the next time the plates are generated. The generator
  crops each drawing to its ink, because the page centres the block it is given, and
  `TOPOLOGY_ALT` (`build_site.py`) holds the sentence that says what each one shows to a reader who
  cannot see it.
- The label ink (`--ink-4`) is one tone lighter on a plate than on the page, since a plate's
  ground is lighter; the smallest text of the site stays at 4.5:1 there. No automated checker sees
  this (text over a gradient), so measure after a palette change.
- Never put a CSS `filter` (or a lingering CSS animation) on an ancestor of `.ascii-art`:
  Chromium then skips the `background-clip: text` paint and the plate disappears.
- The plate's type is sized from its container (`cqw`) and the viewport height, so the whole ship
  stays above the fold on laptops (on a short, wide window the title gives way to it). The frame
  itself is sized by nothing but its text: as wide as its longest row and as high as its rows, with
  the sparks placed in percent of it. Sized in `ch` and `em` it came apart wherever a browser draws
  small text larger than asked (a minimum font size in the settings; Android WebView, the in-app
  browser of most Android apps, has one of 8 px by default): `ch` follows the size really drawn,
  `em` the size asked for. `app.js` then only scales the oversized frame back onto its stage. To
  see that case, start Chrome with `--blink-settings=minimumFontSize=8` and run the audit against it.

![Recipe plate](previews/recipe_herobox_preview.png)

## License

Apache License 2.0.
