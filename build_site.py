#!/usr/bin/env python3
"""Static site generator for https://thepiratelab.com.

Reads vLLM-Moet's machine-readable `recipes/catalog.json` + generated multi-tone
ASCII plates (`assets/plates.json`) and emits:
  - index.html               (SILVA-style obsidian archival monograph + 10-plate index)
  - recipes/<id>.html        (dedicated Monograph Plate with Hero Box & 1-click Agent Prompt)
  - recipes/<id>/index.html  (clean URL alias so /recipes/<id> works on GitHub Pages)
  - catalog.json             (local mirror of recipes/catalog.json)

Usage:
  python3 gen_ascii_plates.py
  python3 build_site.py [--catalog /workspace/vllm-moet/recipes/catalog.json]
"""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
from typing import Any

import yaml

SITE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CATALOG = "/workspace/vllm-moet/recipes/catalog.json"
EXTRA_RECIPES_YAML = os.path.join(SITE_DIR, "sources", "extra_recipes.yaml")
PLATES_JSON = os.path.join(SITE_DIR, "assets", "plates.json")

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

FONTS_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '<link href="https://fonts.googleapis.com/css2?family=Cinzel:wght@400;500;600'
    '&family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500'
    '&family=IBM+Plex+Mono:wght@400;500'
    '&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap" rel="stylesheet">'
)

# Bespoke archival metadata & concise technical monograph notes per recipe id
RECIPE_META: dict[str, dict[str, Any]] = {
    "deepseek-v41-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "DeepSeek-V4.1-Flash · sm_120 native (-r39)",
        "coords": "SM_120 · TP4 · 512K CTX\nDSPARK K=7 · REBAR 128G",
        "topology": "4x-ring",
        "stats_short": [
            ("C=1 BRRR", "865 p50 / 887 p1"),
            ("Prefill", "37.1K tok/s"),
            ("GPU KV", "6.30M tok"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "865 tok/s", "887 p1 BRRR · 830.3 greedy"),
            ("Decode · C=8", "2,095 tok/s", "BRRR aggregate · 260/stream"),
            ("Fresh Prefill", "37.1K tok/s", "65K×8 36.4K (>2.0× stock)"),
            ("KV Capacity", "6.30M tok", "512K ctx + 64 GiB RAM + FS"),
        ],
        "notes": [
            "<code>sparse_mla_prefill_v46.cubin</code>: hand-scheduled SM120 SASS overlapping all 8 KV gathers inside <code>HMMA</code> shadows with <code>LDSM.16.M88.4</code> and zero hazards.",
            "L3 zero-MOV spliced <code>fc1</code>/<code>fc2</code> cubins + bit-exact cooperative 4-warp fused <code>wo_a</code> MXFP8 GEMV+quant (<code>-r39</code>, 172/172 layers active).",
            "<code>ce_comm_v2</code> ring collectives, GDDR7 VMM scale compression, 2 MiB host PTEs for Engram, and 1:1 128 GiB ReBAR BAR1.",
            "<strong>4.2× GPU KV</strong> vs official vLLM formats via native SM120 NVFP4 (<code>288 B</code>) + MXFP4 indexer (<code>68 B</code>) records; 100% greedy bit-exact from <code>-r33</code> through <code>-r39</code>.",
        ],
    },
    "deepseek-v41-hybrid-5090": {
        "hw_group": "rtx-5090",
        "binomial": "DeepSeek-V4.1-Flash · MoET GPU+CPU Hybrid",
        "coords": "SM_120 · AVX-512 · 512K CTX\n128–512 GB RAM / NVME TIERS",
        "topology": "hybrid-5090",
        "stats_short": [
            ("C=1 Short", "147 tok/s"),
            ("BRRR / Soak", "94 / 86.5"),
            ("Context", "512K bit-exact"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "147 tok/s", "94 BRRR · 84–86.5 mixed soak"),
            ("Decode · C=4–8", "166 tok/s", "BRRR aggregate on 4× 5090"),
            ("Fresh Prefill", "4.7K tok/s", "flat 8K–512K (PCIe-bound)"),
            ("Memory Tiers", "128–512 GB", "512K ctx · io_uring NVMe"),
        ],
        "notes": [
            "Dense weights, KV cache, and hot/LRU experts stay in 32 GB VRAM while every routed miss executes on <strong>AVX-512 MXFP4 CPU kernels inside the captured CUDA graph</strong>.",
            "<strong>Bit-identical</strong> to the all-resident GPU path: 0 mismatches across ~19K MoE calls per rank; HumanEval <code>160/164</code> and MATH-500 L5 <code>55/60</code> match native.",
            "<code>ENGRAM_MODE=nvme</code> streams Engram and cold experts via <code>io_uring</code>, scaling gracefully from 512 GB down to 128 GB hosts and 1–4× RTX 5090 or 1–2× PRO 6000.",
            "Built on the full <code>-r39</code> image stack; consumer RTX 5090 P2P unlocked with zero driver patches via <code>rtx-p2p</code>.",
        ],
    },
    "glm53-exl3-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "GLM-5.3 · 753B EXL3 3.08 bpw · 4-Card Lean",
        "coords": "SM_120 · TP4×PP1 · DCP=2\n750K CTX · EXL3ARENA 128M",
        "topology": "4x-ring",
        "stats_short": [
            ("C=1 / C=32", "118 / 646"),
            ("Prefill", "2.73K tok/s"),
            ("Context", "750K (839K KV)"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "118 tok/s", "25.3 ms/step · MTP3"),
            ("Decode · C=32", "646 tok/s", "137.0 ms/step · m8_l2ef"),
            ("Cold Prefill", "2.73K tok/s", "750K needle in 340.9 s (2.2K)"),
            ("GPU KV Pool", "838,912 tok", "750K ctx · +50% vs 3.24 bpw"),
        ],
        "notes": [
            "Per-expert sensitivity-mixed EXL3 MUL1 (<code>3.08 bpw</code>: 1,536 experts at <code>K=4</code> across 70 mixed layers) cuts <code>13.5 GiB</code> while <em>lowering</em> KL vs BF16 by <code>−7.54%</code> over <code>3.24 bpw</code>.",
            "<code>Exl3Arena</code> packs mixed-K trellis &amp; scale slices into exact 128 MiB power-of-2 slabs, reclaiming <code>1.14 GiB/card</code> from PyTorch allocator rounding and unlocking <strong>750K context on 4 cards</strong>.",
            "Warp-specialized 8+8 SASS prefill (<code>x4c-ws8-v3</code>, <code>HMMA Y=1</code>), <code>L2::evict_first</code> decode cubins (<code>m8_l2ef</code>), deterministic <code>x4c_out</code> gather (zero <code>atomicAdd</code>), and <code>DCP=2</code> replica-pair indexer split.",
            "NUMA-local single-mmap CPU KV offload auto-sizes to host RAM (60 KiB/tok at <code>DCP=2</code>); 3/3 exact chat needle @ 500K &amp; 750K with 0 preemptions and 0 Xids.",
        ],
    },
    "glm53-exl3-8xpro6000": {
        "hw_group": "8x-pro6000",
        "binomial": "GLM-5.3 · 753B EXL3 3.08 bpw · 8-Card Full",
        "coords": "SM_120 · TP4×PP2 · DCP=1\n1M CTX · 2.91M+4.53M KV",
        "topology": "8x-hypercube",
        "stats_short": [
            ("C=1 / C=32", "166 / 1,087"),
            ("Prefill", "6.0K tok/s"),
            ("KV Pool", "2.91M + 4.53M"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "166 tok/s", "18 ms/step · MTP3"),
            ("Decode · C=32", "1,087 tok/s", "up to 1,122 on m8_l2ef"),
            ("Cold Prefill", "6.0K tok/s", "5.73K @ 262K · 5.26K @ 500K"),
            ("GPU + CPU KV", "7.44M tok", "2.91M GPU + 4.53M RAM (1M)"),
        ],
        "notes": [
            "Same self-contained <code>glm53-exl3-r1</code> image and unified <code>thepiratelab/GLM-5.3-EXL3-3.08bpw</code> pack scaled across 8× PCIe cards (<code>TP4×PP2</code>, 41/37 partition, <code>DCP=1</code>).",
            "Single-mmap PCIe-NUMA offload via <code>sched_setaffinity</code> balances <code>270 + 270 GiB</code> across dual sockets under default Docker seccomp — <strong>+61.6% CPU KV</strong> (<code>4.53M</code> tokens) and <code>479K</code>-token reload in <code>1.55 s</code> (59× vs cold).",
            "<code>TQ_FAIR</code> time-slicing keeps active decoders smooth at <code>65 tok/s</code> (ITL p95 <code>46 ms</code>) right beside cold 131K prefills.",
            "Self-contained image bakes public <code>flying-dutchman@v1.5.0-glm53</code>, <code>libexl3_x4c_fast.so</code>, and all 8 <code>cubit</code>-verified SM120 cubins.",
        ],
    },
    "kimi-k31-hybrid-8xpro6000": {
        "hw_group": "8x-pro6000",
        "binomial": "Kimi-K3.1-Pro · 1T+ Hybrid r18 on PCIe SM120",
        "coords": "SM_120 · TP8 · HYPERCUBE\n1.45M GPU KV · GQA DSPARK",
        "topology": "8x-hypercube",
        "stats_short": [
            ("C=1 Code", "60.6 tok/s"),
            ("C=8 CB", "89.8 tok/s"),
            ("GPU KV", "1.45M tok"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "60.6 tok/s", "61.4 math · 69.3 verbatim"),
            ("Batch · C=8", "89.8 tok/s", "67.6 @ C=2 · FULL CG C=1..8"),
            ("DCP Collectives", "11.68×", "3-level Hypercube (−15.4 ms)"),
            ("GPU KV Pool", "1.45M tok", "2.76× @ 524K + Dual-NUMA NVMe"),
        ],
        "notes": [
            "Runs 1T+ <code>moonshotai/Kimi-K3.1-Pro</code> (896 experts, 93 layers) on 8× PCIe PRO 6000 via Plan M3d EXL3 + EWMA MXFP4 hybrid MoE + dual-socket AVX-512 &amp; PCIe UVA decode split.",
            "<strong>3-level Hypercube PCIe IPC DCP LSE Reduce-Scatter</strong> (<code>PIX→PHB→SYS</code>) replaces flat 8×8 BAR1 incast (<strong>11.68×</strong> at T=8, cutting xGMI traffic 4×) alongside 3-stage 4+4 PCIe IPC AllGather.",
            "1-launch fused SM120 EXL3 K=6 decode (<code>1,962→654</code> launches/step), <code>6→3</code> EXL3 MoE fusion, and <strong>400 B Trellis-4 MLA KV</strong> with offline <code>0 µs</code> pre-rotated <code>W_UK_T</code>/<code>W_UV</code>.",
            "<code>r18</code> wires the 5-layer GQA SW2048 <code>Inferact/Kimi-K3.1-Pro-DSpark</code> drafter (<code>k≤7</code>, +25.7% C=1, +2.73× GPU KV); OOC 6/6 exact (<code>615/615</code> &amp; <code>397/397</code>).",
        ],
    },
    "qwen4-35b-exl3-1x5090": {
        "hw_group": "rtx-5090",
        "binomial": "Qwen4-35B-A3B · EXL3 5.75-d7 + trellis-kv UVA",
        "coords": "SM_120 · 1× RTX 5090 32G\n1M CTX ON 64 GB RAM PC",
        "topology": "1x-5090-uva",
        "stats_short": [
            ("C=1 / C=8", "392 / 1,308"),
            ("1M Decode", "258 tok/s"),
            ("Context", "1M on 1× 32G"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "392 tok/s", "404 peak @ 600W · 368 @ 400W"),
            ("Decode · C=8", "1,308 tok/s", "1,321 peak · 958 @ C=4"),
            ("1M Prefill/Dec", "2.73K / 258", "366 s cold 1M · needle PASS"),
            ("KV Pool (1M)", "3.93M tok", "1.17M on 64 GB RAM PC"),
        ],
        "notes": [
            "<strong>4-bit L=12 <code>trellis-kv</code> QSA</strong> (<code>132 B/vec</code>, single-launch 36 KB fused-SMEM K+V Viterbi encoder) beats Qwen4's own QAT-trained NVFP4 KV by <strong>2.22× lower pure-KV KL</strong> (and −19% end-to-end KL vs FP8+NVFP4).",
            "<strong>Cold-RAM NUMA-local UVA</strong> attends directly over PCIe Gen5 x16 via 2-stage physical-block deduplication + <code>uint4</code> burst-gather — unlocking <strong>native 1M context at 258 tok/s on a single 32 GB GPU</strong>.",
            "Exact-mmap lossless BF16 PLE (<code>38.15 GiB</code>) bypasses PyTorch 64 GiB power-of-two rounding (−25.85 GiB), fitting full 1M context on a <strong>64 GB workstation</strong>.",
            "Direct <code>cubit</code> SM120 SASS <code>L2::evict_first</code> MoE + <code>HMMA.16816</code> K=7 dense + zero-reg <code>LDG.E.NA.128</code> BF16 warp-GEMV; self-contained image bakes <code>exllamav3</code> on Python 3.14.",
        ],
    },
    "qwen38-flash-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "Qwen3.8-Flash-Next-FP8 · 177B-A6B SM120",
        "coords": "SM_120 · TP4 · 256K CTX\n98.5 STEPS/S · BIT-EXACT",
        "topology": "4x-ring",
        "stats_short": [
            ("C=1 Code", "346 tok/s"),
            ("Step Rate", "98.5 / 65 stk"),
            ("GPU KV", "2.28M tok"),
        ],
        "hb_metrics": [
            ("Decode · Code", "346 tok/s", "243 prose · vs 228/137 stock"),
            ("Step Rate", "98.5 st/s", "10.15 ms/step (+52% vs stock)"),
            ("Cold Prefill", "13.2K tok/s", "32K–64K · 256K context"),
            ("GPU KV Pool", "2.28M tok", "8.7× @ 262K · GPU-resident PLE"),
        ],
        "notes": [
            "TP-shards the 51 GB n-gram PLE table directly onto the 4 GPUs, removing the <code>1.2 ms/step</code> <code>cuStreamWaitValue32</code> CPU-offload graph stall (+10% decode, +15% prefill).",
            "Unlocks vLLM's CuTe-DSL skinny GEMM (upstream gated to B300) with SM120-tuned plans for ~480 BF16 decode projections per step.",
            "Custom SM120 FP8 <code>[32,32]</code> block-scaled MoE GEMV with fused <code>silu·up</code> + UE8M0 quantization in the down pass — <strong>bit-exact</strong> vs Triton (0 differing elements).",
            "Pinned non-blocking PLE short-conv copies + tuned Triton prefill configs; every change sits behind a runtime kill switch.",
        ],
    },
    "ripple-65b-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "Ripple-65B Preview · Dense + DFlash2 SM120",
        "coords": "SM_120 · TP4 · 512K CTX\nDYN K=15/11/7 · UBATCH=2",
        "topology": "4x-ring",
        "stats_short": [
            ("C=1 Code", "740 tok/s"),
            ("C=32 Code", "5,800 tok/s"),
            ("GPU KV", "3.27M BF16"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "740 tok/s", "630 on stock NVFP4 · 71 st/s"),
            ("Decode · C=8", "3,350 tok/s", "3,050 NVFP4 · 48.4 steps/s"),
            ("Decode · C=32", "5,800 tok/s", "5,100 NVFP4 · DECODE_UBATCH=2"),
            ("GPU KV Pool", "3.27M tok", "512K ctx · BF16 KV"),
        ],
        "notes": [
            "PCIe P2P push all-reduce (shared with DeepSeek, bit-exact with NCCL) cuts 170 per-step all-reduces (+14% at C=8).",
            "Schedule-aware dynamic DFlash2 drafter (<code>k=15/11/7</code> by batch size) keeps <code>k=15</code> single-stream speed while gaining +6.5% at C=32.",
            "Two-microbatch TP decode (<code>DECODE_UBATCH=2</code>) overlaps half-batch all-reduces with GEMMs at 16–32 concurrent requests.",
            "Optional MXFP8 attention projection repacking + opt-in SM120 GDDR7 hardware VMM scale compression (<code>-r7</code>, 20/20 greedy bit-exact); GSM8K-200 <code>194/200</code>, needle 6/6 to 399K.",
        ],
    },
    "inkling2-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "Inkling-2-Small · 594B sm_100 → sm_120 Port",
        "coords": "SM_120 · TP4 EP · 65K CTX\nON-THE-FLY MXFP6 L40–47",
        "topology": "4x-ring",
        "stats_short": [
            ("C=1 Code", "490 tok/s"),
            ("C=32 Code", "4,200 tok/s"),
            ("Port", "sm_100 → sm_120"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "490 tok/s", "75 steps/s · DSpark k=7"),
            ("Decode · C=8", "1,840 tok/s", "620 prose aggregate"),
            ("Decode · C=32", "4,200 tok/s", "1,390 prose aggregate"),
            ("VRAM Fit", "86.9 GiB/GPU", "−5.7 GiB via L40–47 e2m3"),
        ],
        "notes": [
            "Stock day-0 vLLM image refuses to load on <code>sm_120</code> (TRT-LLM-gen, Gluon <code>tcgen05</code>, and CuTe DSL kernels are <code>sm_100</code>-only).",
            "Rebuilds block-scaled NVFP4/MXFP8/<code>e2m3</code> persistent expert GEMMs and sheared relative-position attention from scratch on <code>mma.sync</code>.",
            "On-the-fly 6-bit <code>e2m3</code> repacking for layers 40–47 saves <code>5.7 GiB/card</code> (76–79% weights exact; GSM8K-200 <code>194/200</code> vs <code>195/200</code> released), freeing room for 65K context + DSpark.",
            "Full vision tower + DSpark argmax TP + schedule-scoped CUDA graph capture included.",
        ],
    },
    "kimi-k31-8xb300": {
        "hw_group": "8x-b300",
        "binomial": "Kimi-K3.1-Pro · sm_103a 148-SM Unlock",
        "coords": "SM_103A · 8× B300 HGX\n1M CTX · 15.07M GPU KV",
        "topology": "8x-b300",
        "stats_short": [
            ("C=1 Code", "252 tok/s"),
            ("C=32 / C=64", "1,964 / 2,715"),
            ("GPU KV", "15.07M tok"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "252 tok/s", "+77% vs 143 stock · 259 prose"),
            ("Batch · C=32", "1,964 tok/s", "61.5/stream · p95 gap 50 ms"),
            ("Batch · C=64", "2,715 tok/s", "42.5/stream (+36% vs stock)"),
            ("GPU KV Pool", "15.07M tok", "1M ctx + NVMe disk tier"),
        ],
        "notes": [
            "Unlocks vLLM's <code>latency_specialized</code> fused CuTe DSL decode path on 148-SM HGX B300 (upstream grid table hardcoded 152-SM GB300 and refused to boot).",
            "Adds fused DSpark drafter SwiGLU &amp; single-launch context-KV kernels, TP-sharded rank-512 Markov head, and fused prep/resample chains.",
            "Fixes Kimi K3.1 Chat &amp; Responses API compatibility for Codex/agent clients (<code>developer</code> role + tool-result rejoining).",
            "Companion opt-in <code>sm_103a</code> Q11/Q12 HBM3e VMM compression &amp; <code>cubit_cr5</code> Mode B stall-tightening modules live in <code>tools/k3_b300/</code>.",
        ],
    },
}


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def render_shell(title: str, desc: str, body: str, *, depth: int = 0, active_nav: str = "plates") -> str:
    prefix = "../" * depth
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(desc)}">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="website">
<meta property="og:image" content="https://thepiratelab.com/previews/hero_plate_preview.png">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc(title)}">
<meta name="twitter:description" content="{esc(desc)}">
<meta name="twitter:image" content="https://thepiratelab.com/previews/hero_plate_preview.png">
{FONTS_HEAD}
<link rel="stylesheet" href="{prefix}assets/style.css">
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="{prefix}index.html">
      <span class="brand-mark">The Pirate Lab</span>
      <span class="brand-sub">Silicon Archive</span>
    </a>
    <nav class="nav-links" aria-label="Primary">
      <a href="{prefix}index.html#plates" class="{'active' if active_nav == 'plates' else ''}">Plates</a>
      <a href="{prefix}index.html#architecture">Architecture</a>
      <a href="https://github.com/kacper-daftcode/vLLM-Moet" target="_blank" rel="noopener">vLLM-Moet</a>
      <a href="https://blackwellsmatter.com" target="_blank" rel="noopener">Silicon Notes</a>
    </nav>
  </div>
</header>

<main class="wrap">
{body}
</main>

<footer class="site-footer">
  <span>THE PIRATE LAB · EDITION 01</span>
  <span>
    <a href="https://github.com/kacper-daftcode/vLLM-Moet" target="_blank" rel="noopener">GITHUB</a>
    &nbsp;·&nbsp;
    <a href="https://huggingface.co/thepiratelab" target="_blank" rel="noopener">HUGGINGFACE</a>
    &nbsp;·&nbsp;
    <a href="https://blackwellsmatter.com" target="_blank" rel="noopener">BLACKWELLSMATTER</a>
    &nbsp;·&nbsp;
    <a href="{prefix}catalog.json">CATALOG.JSON</a>
  </span>
</footer>

<script src="{prefix}assets/app.js"></script>
</body>
</html>
"""


def build_agent_prompt(rec: dict[str, Any]) -> str:
    """Build a crisp, self-contained, copy-paste prompt for coding agents."""
    hf_list = ", ".join(m["repo"] for m in rec["hf_models"])
    return (
        f"Deploy {rec['name']} on my {rec['hardware']} following the vLLM-Moet recipe "
        f"`{rec['recipe_doc']}` from https://github.com/kacper-daftcode/vLLM-Moet.\n"
        f"1. Clone or pull the latest vLLM-Moet repo and run `python3 tools/moet_preflight.py {rec['id']}` "
        f"to check free GPUs, PCIe P2P, RAM, and disk before downloading.\n"
        f"2. Pull the pre-built image `{rec['docker']['ghcr_image']}` "
        f"(fallback: build `{rec['docker']['dockerfile']}`).\n"
        f"3. Download `{hf_list}` from HuggingFace.\n"
        f"4. Launch `{rec['docker']['launcher']}` with the recipe's verified flags and pass "
        f"`python3 tools/moet_verify.py {rec['id']} --url <server-url>`."
    )


def build_index(catalog: dict[str, Any], plates: dict[str, Any]) -> str:
    recipes = catalog["recipes"]

    cards_html: list[str] = []
    p_counts = {"all": len(recipes), "cuda": 0, "mac": 0, "intel": 0}
    hw_counts = {"4x-pro6000": 0, "8x-pro6000": 0, "rtx-5090": 0, "8x-b300": 0}

    for idx, rec in enumerate(recipes):
        rid = rec["id"]
        meta = RECIPE_META[rid]
        platform = rec.get("platform", "cuda")
        p_counts[platform] = p_counts.get(platform, 0) + 1
        hw_g = meta["hw_group"]
        hw_counts[hw_g] = hw_counts.get(hw_g, 0) + 1
        roman = ROMAN[idx]
        prompt = build_agent_prompt(rec)
        plat_tag = {"cuda": "CUDA", "mac": "APPLE SILICON", "intel": "INTEL"}.get(platform, platform.upper())

        stats_html = "\n".join(
            f'<div><span class="stat-k">{esc(k)}</span><span class="stat-v">{esc(v)}</span></div>'
            for k, v in meta["stats_short"]
        )

        cards_html.append(f"""
      <article class="recipe-card" data-platform="{esc(platform)}" data-hw="{esc(hw_g)}">
        <div>
          <div class="card-meta">
            <span class="plate-num">PLATE {roman} &middot; {esc(plat_tag)}</span>
            <span class="hw-pill">{esc(rec['hardware'])}</span>
          </div>
          <h3 class="card-title"><a href="recipes/{esc(rid)}.html">{esc(rec['name'])}</a></h3>
          <p class="card-sub">{esc(meta['binomial'])}</p>
          <div class="card-stats">
            {stats_html}
          </div>
          <div class="card-quality">{esc(rec['headline']['quality_gate'])}</div>
        </div>
        <div class="card-foot">
          <button type="button" class="btn btn-brass btn-sm" data-copy-prompt="{esc(prompt)}">Copy Agent Prompt</button>
          <a class="open-link" href="recipes/{esc(rid)}.html">Open Plate &rarr;</a>
        </div>
      </article>""")

    body = f"""
  <!-- SILVA-inspired Framed Monograph Plate -->
  <section class="monograph-plate" aria-label="The Pirate Lab Monograph">
    <div class="plate-head">
      <div class="plate-title-group">
        <div class="plate-kicker">SILICON MONOGRAPH &middot; PLATE 00</div>
        <h1 class="plate-title">THE PIRATE LAB</h1>
        <p class="plate-binomial">Navis nigra &middot; CUDA &middot; Apple Silicon &middot; Intel.</p>
      </div>
      <div class="plate-coords">
        52&deg;13&prime;N &middot; 21&deg;00&prime;E<br>
        MULTI-SILICON FIELD ARCHIVE<br>
        CUDA &middot; METAL &middot; INTEL
      </div>
    </div>

    <div class="ascii-stage" aria-hidden="true">
      <pre class="ascii-art">{plates['hero_ship']}</pre>
    </div>

    <div class="plate-actions">
      <a class="btn btn-brass" href="#plates">Browse {len(recipes)} Recipe Plates &darr;</a>
      <a class="btn" href="https://github.com/kacper-daftcode/vLLM-Moet" target="_blank" rel="noopener">vLLM-Moet Repo</a>
      <a class="btn" href="catalog.json">catalog.json</a>
    </div>

    <div class="plate-colophon">
      <span>FLYING DUTCHMAN</span>
      <span>THE PIRATE LAB ARCHIVE</span>
      <span>EDITION 01</span>
    </div>
  </section>

  <!-- Recipe Plates Index -->
  <section class="section" id="plates">
    <div class="section-bar">
      <div>
        <h2 class="section-title">Field Recipes &mdash; Plates I&ndash;{ROMAN[len(recipes) - 1]}</h2>
      </div>
      <span class="section-note">One prompt per plate across CUDA, Apple Silicon (Metal), and Intel &mdash; paste into Cursor, Claude Code, or Codex.</span>
    </div>

    <div class="filter-row">
      <div class="filters" role="tablist" aria-label="Filter recipes by silicon platform">
        <button type="button" class="filter-btn active" data-platform-filter="all">All Silicon ({p_counts['all']})</button>
        <button type="button" class="filter-btn" data-platform-filter="cuda">NVIDIA / CUDA ({p_counts['cuda']})</button>
        <button type="button" class="filter-btn" data-platform-filter="mac">Apple Silicon / Mac ({p_counts['mac']})</button>
        <button type="button" class="filter-btn" data-platform-filter="intel">Intel ({p_counts['intel']})</button>
      </div>
      <span class="micro" id="visible-count">{p_counts['all']} plates shown</span>
    </div>

    <div class="subfilter-row">
      <div class="filters" aria-label="Filter by hardware profile">
        <button type="button" class="filter-btn sub active" data-hw-filter="all">All Hardware</button>
        <button type="button" class="filter-btn sub" data-hw-filter="4x-pro6000">4&times; PRO 6000 ({hw_counts['4x-pro6000']})</button>
        <button type="button" class="filter-btn sub" data-hw-filter="8x-pro6000">8&times; PRO 6000 ({hw_counts['8x-pro6000']})</button>
        <button type="button" class="filter-btn sub" data-hw-filter="rtx-5090">RTX 5090 ({hw_counts['rtx-5090']})</button>
        <button type="button" class="filter-btn sub" data-hw-filter="8x-b300">8&times; B300 ({hw_counts['8x-b300']})</button>
      </div>
    </div>

    <div class="plate-grid">
      {"".join(cards_html)}
    </div>

    <div class="empty-plate" id="empty-plate" role="status" aria-live="polite">
      <div class="micro">SILICON MONOGRAPH &middot; UPCOMING EDITION</div>
      <h3 id="empty-plate-title">In Field Preparation</h3>
      <p id="empty-plate-desc"></p>
    </div>
  </section>

  <!-- Under the Hood / Ecosystem -->
  <section class="section" id="architecture">
    <div class="section-bar">
      <h2 class="section-title">Under the Hood</h2>
      <span class="section-note">Bare-metal kernels, cross-silicon formats, and agent-native deployment across CUDA, Metal, and Intel.</span>
    </div>

    <div class="pillars-grid">
      <div class="pillar">
        <div class="pillar-num">01 &middot; Bare-Metal Kernels</div>
        <h3>Direct SASS, Metal &amp; Low-Level Compute</h3>
        <p>Hand-scheduled Blackwell SASS via <code>cubit</code> (303 SM120 cubins, <code>HMMA</code>-shadow KV gathers, <code>L2::evict_first</code>, 3-level Hypercube IPC), GPU-first Apple Silicon Metal MoE paths, and bare-metal Intel compute stacks.</p>
      </div>
      <div class="pillar">
        <div class="pillar-num">02 &middot; Cross-Silicon Formats</div>
        <h3><code>trellis-kv</code>, EXL3 &amp; Zero-Stall Offload</h3>
        <p>4-bit L=12 trellis-coded KV beating QAT NVFP4 by 2.22&times; in KL, progressive EXL3 packs via <code>flying-dutchman</code>, Cold-RAM UVA (1M ctx on one 32 GB GPU), and NUMA-local single-mmap multi-tier KV offload.</p>
      </div>
      <div class="pillar">
        <div class="pillar-num">03 &middot; Bit-Exact Hybrid Execution</div>
        <h3>Frontier Models on Real Hardware</h3>
        <p>In-graph GPU+CPU MoE (AVX-512 MXFP4 + <code>io_uring</code> NVMe streaming), unified-memory Apple Silicon execution, and <code>Exl3Arena</code> power-of-2 slabs fitting 500B&ndash;1T+ models where stock engines refuse to start.</p>
      </div>
      <div class="pillar">
        <div class="pillar-num">04 &middot; Agent-First Delivery</div>
        <h3>One Prompt &rarr; Preflight, Pull &amp; Verify</h3>
        <p>Every plate ships with deterministic runbooks, pre-built images or standalone binaries, unified <code>thepiratelab/*</code> HuggingFace packs, automated host pre-flight checks, and a post-deploy smoke gate.</p>
      </div>
    </div>

    <div class="eco-bar">
      <a class="eco-chip" href="https://github.com/kacper-daftcode/vLLM-Moet" target="_blank" rel="noopener">vLLM-Moet <span>Blackwell CUDA stacks</span></a>
      <a class="eco-chip" href="https://github.com/kacper-daftcode/cubit" target="_blank" rel="noopener">cubit <span>SM120/SM103a SASS assembler</span></a>
      <a class="eco-chip" href="https://github.com/kacper-daftcode/blackwell-isa" target="_blank" rel="noopener">blackwell-isa <span>ISA tables</span></a>
      <a class="eco-chip" href="https://github.com/kacper-daftcode/trellis-kv" target="_blank" rel="noopener">trellis-kv <span>4-bit KV format</span></a>
      <a class="eco-chip" href="https://github.com/kacper-daftcode/flying-dutchman" target="_blank" rel="noopener">flying-dutchman <span>EXL3 format &amp; ext</span></a>
      <a class="eco-chip" href="https://github.com/kacper-daftcode/rtx-p2p" target="_blank" rel="noopener">rtx-p2p <span>zero-patch 5090 P2P</span></a>
      <a class="eco-chip" href="https://github.com/kacper-daftcode/mercury" target="_blank" rel="noopener">mercury <span>949 ptxas knobs</span></a>
      <a class="eco-chip" href="https://blackwellsmatter.com" target="_blank" rel="noopener">blackwellsmatter.com <span>silicon notes</span></a>
    </div>
  </section>
"""
    return render_shell(
        "The Pirate Lab — Multi-Silicon Monograph & Agent Recipes (CUDA · Mac · Intel)",
        "Bare-metal inference recipes for frontier MoE & dense models across NVIDIA Blackwell (CUDA), Apple Silicon (Metal), and Intel — custom kernels, 4-bit trellis-kv, and one-prompt deployment for AI coding agents.",
        body,
        depth=0,
        active_nav="plates",
    )


def build_recipe_page(
    rec: dict[str, Any],
    idx: int,
    recipes: list[dict[str, Any]],
    plates: dict[str, Any],
    *,
    depth: int = 1,
) -> str:
    rid = rec["id"]
    meta = RECIPE_META[rid]
    roman = ROMAN[idx]
    prompt = build_agent_prompt(rec)
    repo_base = "https://github.com/kacper-daftcode/vLLM-Moet/blob/main"
    prefix = "../" * depth

    hb_html = "\n".join(
        f"""
      <div class="hb-metric">
        <span class="hb-label">{esc(lbl)}</span>
        <span class="hb-value">{esc(val)}</span>
        <span class="hb-sub">{esc(sub)}</span>
      </div>"""
        for lbl, val, sub in meta["hb_metrics"]
    )

    notes_html = "\n".join(f"<li>{n}</li>" for n in meta["notes"])
    hf_html = "<br>".join(
        f'<a href="https://huggingface.co/{esc(m["repo"])}" target="_blank" rel="noopener">{esc(m["repo"])}</a>'
        f' <span style="color:var(--stone)">({esc(m["size_gb"])} GB)</span>'
        for m in rec["hf_models"]
    )
    req = rec["host_requirements"]
    p2p_txt = "Required" if req.get("p2p_required") else "Not required (single GPU)"
    if req.get("rtx_p2p_note"):
        p2p_txt += f" · {req['rtx_p2p_note']}"

    topo_art = plates["topologies"][meta["topology"]]

    prev_rec = recipes[idx - 1] if idx > 0 else None
    next_rec = recipes[idx + 1] if idx + 1 < len(recipes) else None
    nav_left = (
        f'<a href="{prefix}recipes/{esc(prev_rec["id"])}.html">&larr; Plate {ROMAN[idx - 1]}: {esc(prev_rec["name"])}</a>'
        if prev_rec
        else f'<a href="{prefix}index.html#plates">&larr; All Plates</a>'
    )
    nav_right = (
        f'<a href="{prefix}recipes/{esc(next_rec["id"])}.html">Plate {ROMAN[idx + 1]}: {esc(next_rec["name"])} &rarr;</a>'
        if next_rec
        else f'<a href="{prefix}index.html#plates">Back to Archive &rarr;</a>'
    )

    body = f"""
  <div class="crumb">
    <a href="{prefix}index.html">The Pirate Lab</a> &nbsp;/&nbsp; <a href="{prefix}index.html#plates">Plates</a> &nbsp;/&nbsp; Plate {roman}
  </div>

  <!-- Framed Recipe Monograph Hero Box -->
  <section class="monograph-plate recipe-plate">
    <div class="plate-head">
      <div class="plate-title-group">
        <div class="plate-kicker">RECIPE MONOGRAPH &middot; PLATE {roman}</div>
        <h1 class="plate-title">{esc(rec['name'])}</h1>
        <p class="plate-binomial">{esc(meta['binomial'])}</p>
      </div>
      <div class="plate-coords">
        {esc(meta['coords']).replace(chr(10), '<br>')}
      </div>
    </div>

    <div class="herobox-metrics">
      {hb_html}
    </div>

    <!-- One-Click Agent Deployment Prompt -->
    <div class="prompt-folio">
      <div class="prompt-head">
        <span class="prompt-title">Agent Deployment Prompt &middot; Paste into Cursor / Claude Code / Codex</span>
        <button type="button" class="btn btn-brass btn-sm" data-copy-prompt="1" data-copy-target="agent-prompt-text">Copy Prompt</button>
      </div>
      <pre class="prompt-body" id="agent-prompt-text">{esc(prompt)}</pre>
      <div class="prompt-foot">
        <span>PRE-FLIGHT: <code>python3 tools/moet_preflight.py {esc(rid)}</code></span>
        <span>VERIFY: <code>python3 tools/moet_verify.py {esc(rid)} --url &lt;url&gt;</code></span>
      </div>
    </div>

    <div class="plate-actions">
      <a class="btn" href="{repo_base}/{esc(rec['recipe_doc'])}" target="_blank" rel="noopener">Agent Runbook (.md)</a>
      <a class="btn" href="{repo_base}/{esc(rec['reference_doc'])}" target="_blank" rel="noopener">Technical Reference</a>
      <a class="btn" href="{repo_base}/{esc(rec['latest_benchmark'])}" target="_blank" rel="noopener">Silicon Benchmark Record</a>
    </div>

    <div class="plate-colophon">
      <span>{esc(rec['arch'].upper())}</span>
      <span>QUALITY GATE: {esc(rec['headline']['quality_gate'])}</span>
      <span>PLATE {roman}</span>
    </div>
  </section>

  <!-- Monograph Technical Notes + Spec Ledger -->
  <section class="detail-grid">
    <div class="ledger-box">
      <h2>What Makes This Plate Fast</h2>
      <ul class="notes-list">
        {notes_html}
      </ul>
      <div style="margin-top:20px;">
        <div class="micro" style="margin-bottom:8px;">Hardware Topology Specimen</div>
        <pre class="topo-art" aria-hidden="true">{topo_art}</pre>
      </div>
    </div>

    <div class="ledger-box">
      <h2>Artifact &amp; Host Manifest</h2>
      <table class="spec-table">
        <tr><th>Hardware</th><td>{esc(rec['hardware'])}</td></tr>
        <tr><th>GHCR Image</th><td><code>{esc(rec['docker']['ghcr_image'])}</code></td></tr>
        <tr><th>Dockerfile</th><td><a href="{repo_base}/{esc(rec['docker']['dockerfile'])}" target="_blank" rel="noopener">{esc(rec['docker']['dockerfile'])}</a></td></tr>
        <tr><th>Launcher</th><td><a href="{repo_base}/{esc(rec['docker']['launcher'])}" target="_blank" rel="noopener">{esc(rec['docker']['launcher'])}</a></td></tr>
        <tr><th>HuggingFace</th><td>{hf_html}</td></tr>
        <tr><th>Host RAM</th><td>{esc(req['min_ram_gb'])} GiB min &middot; {esc(req['recommended_ram_gb'])} GiB recommended</td></tr>
        <tr><th>Free Disk</th><td>&ge; {esc(req['disk_gb'])} GB</td></tr>
        <tr><th>PCIe P2P</th><td>{esc(p2p_txt)}</td></tr>
        <tr><th>Driver</th><td>{esc(req.get('driver_min', '590.x+'))}</td></tr>
      </table>
    </div>
  </section>

  <nav class="plate-nav" aria-label="Plate pagination">
    <div>{nav_left}</div>
    <div>{nav_right}</div>
  </nav>
"""
    return render_shell(
        f"Plate {roman}: {rec['name']} — The Pirate Lab",
        f"{rec['name']} on {rec['hardware']}: {rec['headline']['decode_c1']}. Copy-paste agent deployment prompt backed by vLLM-Moet.",
        body,
        depth=depth,
        active_nav="plates",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build thepiratelab.com static site from catalog.json")
    ap.add_argument("--catalog", default=DEFAULT_CATALOG, help="Path to vLLM-Moet recipes/catalog.json")
    args = ap.parse_args()

    with open(args.catalog, encoding="utf-8") as fh:
        catalog = json.load(fh)
    for r in catalog.get("recipes", []):
        r.setdefault("platform", "cuda")
    if os.path.exists(EXTRA_RECIPES_YAML):
        with open(EXTRA_RECIPES_YAML, encoding="utf-8") as fh:
            extra = yaml.safe_load(fh) or {}
        for r in extra.get("recipes") or []:
            r.setdefault("platform", "cuda")
            catalog["recipes"].append(r)
    with open(PLATES_JSON, encoding="utf-8") as fh:
        plates = json.load(fh)

    # Emit merged multi-silicon catalog.json at site root
    with open(os.path.join(SITE_DIR, "catalog.json"), "w", encoding="utf-8") as fh:
        json.dump(catalog, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # Emit index.html
    index_html = build_index(catalog, plates)
    with open(os.path.join(SITE_DIR, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(index_html)

    # Emit recipes/<id>.html AND recipes/<id>/index.html (clean extensionless URLs on GitHub Pages)
    recipes = catalog["recipes"]
    for idx, rec in enumerate(recipes):
        rid = rec["id"]
        page_flat = build_recipe_page(rec, idx, recipes, plates, depth=1)
        with open(os.path.join(SITE_DIR, "recipes", f"{rid}.html"), "w", encoding="utf-8") as fh:
            fh.write(page_flat)

        clean_dir = os.path.join(SITE_DIR, "recipes", rid)
        os.makedirs(clean_dir, exist_ok=True)
        page_clean = build_recipe_page(rec, idx, recipes, plates, depth=2)
        with open(os.path.join(clean_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write(page_clean)

    print(f"Built thepiratelab.com in {SITE_DIR}: index.html + {len(recipes)} recipe plates (flat + clean URLs)")


if __name__ == "__main__":
    main()
