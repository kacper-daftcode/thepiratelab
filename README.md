# thepiratelab.com

Multi-silicon archival monograph & agent-first inference recipe portal across **NVIDIA CUDA
(Blackwell)**, **Apple Silicon (Metal)**, and **Intel** — powered by
[`vLLM-Moet`](https://github.com/kacper-daftcode/vLLM-Moet) and companion engines.

Live site: **https://thepiratelab.com**

## Architecture

Zero-dependency static HTML/CSS/JS hosted directly on GitHub Pages (`CNAME` + `.nojekyll`),
generated from multi-platform catalogs (`vLLM-Moet/recipes/catalog.json` +
`sources/extra_recipes.yaml` for Mac / Apple Silicon and Intel plates):

- `gen_ascii_plates.py` — generates the multi-tone shaded ASCII plates (`assets/plates.json`): the
  hero *Flying Dutchman* tall-ship lithograph and per-recipe hardware topology specimens.
- `build_site.py` — reads `recipes/catalog.json` + `assets/plates.json` and emits `index.html`,
  `catalog.json`, and all 10 recipe monograph plates (`recipes/<id>.html` + clean extensionless
  `recipes/<id>/index.html`).
- `assets/style.css` & `assets/app.js` — obsidian archival monograph styling, hardware plate
  filtering, and 1-click Copy Agent Prompt support.

## Rebuilding after a `vLLM-Moet` recipe update

```bash
python3 gen_ascii_plates.py
python3 build_site.py --catalog /workspace/vllm-moet/recipes/catalog.json
```

## License

Apache License 2.0.
