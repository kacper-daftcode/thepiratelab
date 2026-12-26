#!/usr/bin/env python3
"""Static site generator for https://thepiratelab.com.

Reads the machine-readable recipe catalog of vLLM-Moet (`recipes/catalog.json`), the
site's own `catalog.local.json` (plates for engines that live outside vLLM-Moet) and the
generated ASCII plates (`assets/plates.json`), and emits:
  - index.html               (hero monograph plate + index of recipe plates)
  - recipes/<id>.html        (recipe monograph plate with the one-click agent prompt)
  - recipes/<id>/index.html  (clean URL alias so /recipes/<id> works on GitHub Pages)
  - catalog.json             (the feed: the vLLM-Moet catalog followed by the local plates)

The catalogs supply the facts; the words of each plate are in RECIPE_META below and the order of
the index in INDEX_ORDER. Both are checked (README.md, "Editorial rules" and "Order of the index")
before anything is written.

Usage:
  python3 gen_ascii_plates.py
  python3 build_site.py [--catalog /workspace/vllm-moet/recipes/catalog.json]
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
from typing import Any

SITE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CATALOG = "/workspace/vllm-moet/recipes/catalog.json"
LOCAL_CATALOG = os.path.join(SITE_DIR, "catalog.local.json")
PLATES_JSON = os.path.join(SITE_DIR, "assets", "plates.json")
MOET_REPO = "https://github.com/kacper-daftcode/vLLM-Moet"
CONTACT_EMAIL = "captain@piratelab.ai"  # shown in the footer of every page

FONTS_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    # only the faces a page selects (nothing is set in the body face's italic, nor in the display
    # face's medium italic); the body face keeps its optical-size axis, which the lead paragraph
    # of the hero is drawn with above 16 px
    '<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400'
    '&family=IBM+Plex+Mono:wght@400;500'
    '&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap" rel="stylesheet">'
)

# The editorial layer: what each plate says about itself. All of it is public copy, so it follows
# the house style in README.md ("Editorial rules") and is checked by lint_editorial() below: the
# build stops rather than publish a plate that breaks it.
#
#   subtitle      the italic line under the model name: what this plate is, in a few words
#   coords        two lines of tracked metadata for the head of the plate
#   topology      key of "topologies" in assets/plates.json (the specimen figure)
#   summary       one sentence for <meta name="description"> and link previews
#   stats         the three figures of the index row, the same three on every plate: decode speed
#                 on one stream, on N streams as (N, value), and the context window
#   hb_metrics    the four figures at the head of the plate: (label, value, annotation); the two
#                 decode figures of `stats` must be among them
#   notes         "What makes this plate fast": four short paragraphs (inline HTML)
#   quality_gate  the one-line quality record under the prompt (falls back to the catalog's)
#   name          only where the catalog's recipe name breaks the house style: the name the agent
#                 prompt uses instead
RECIPE_META: dict[str, dict[str, Any]] = {
    "deepseek-v41-4xpro6000": {
        "subtitle": "Official checkpoint on native sm_120",
        "coords": "SM_120 · TP4 · 512K CTX\nDSPARK K=7 · REBAR 128G",
        "topology": "4x-ring",
        "summary": "DeepSeek-V4.1-Flash on 4× RTX PRO 6000: 859 tok/s on one stream, 2,184 tok/s on eight and 512K context. One prompt deploys the native sm_120 stack.",
        "stats": {"one": "859 tok/s", "many": (8, "2,184 tok/s"), "context": "512K"},
        "hb_metrics": [
            ("1 stream", "859 tok/s", "5-run median · best 895"),
            ("8 streams", "2,184 tok/s", "2,160 at 16K, 2,078 at 65K"),
            ("Prefill", "36.8K tok/s", "20K prompt · 36.3K at 65K"),
            ("GPU KV cache", "6.30M tok", "4.2× the official formats"),
        ],
        "notes": [
            "The official full-precision <code>deepseek-ai/DeepSeek-V4.1-Flash-1214</code> checkpoint, measured with Fraser Price's unmodified public BRRR bench (sampled code generation, 425 W power limit): <strong>859 tok/s</strong> on one stream and <strong>2,184 tok/s</strong> across eight.",
            "<code>sparse_mla_prefill_v46.cubin</code> is hand-scheduled SM120 SASS that hides all 8 KV gathers inside <code>HMMA</code> shadows (<code>LDSM.16.M88.4</code>, zero hazards); <code>cubit</code>-scheduled <code>fc1</code>/<code>fc2</code> expert kernels and a cooperative 4-warp fused <code>wo_a</code> MXFP8 GEMV + quantizer run bit-exact on all 172 layers.",
            "<code>ce_comm_v2</code> ring collectives and a two-shot PCIe P2P all-reduce carry the tensor-parallel traffic; GDDR7 hardware VMM compression, 2 MiB host pages for the Engram table and a 1:1 128 GiB resizable BAR clear the memory path.",
            "<strong>4.2× the GPU KV capacity</strong> of the official vLLM formats (<code>6.30M</code> tokens) from native SM120 NVFP4 KV records (<code>288 B</code>) and an MXFP4 indexer (<code>68 B</code>), with host-RAM and disk tiers behind it.",
        ],
        "quality_gate": "GSM8K-200 198/200 (99.0%) · needle-in-a-haystack 6/6 up to 400K · greedy decoding deterministic 4/4",
    },
    "deepseek-v41-hybrid-5090": {
        "subtitle": "MoET GPU + CPU hybrid",
        "coords": "SM_120 · AVX-512 · 512K CTX\n128–512 GB RAM · NVME TIERS",
        "topology": "hybrid-5090",
        "summary": "DeepSeek-V4.1-Flash on 1–4× RTX 5090: a bit-exact GPU + CPU hybrid MoE that serves 512K context from 32 GB cards at up to 147 tok/s. One-prompt agent deployment.",
        "stats": {"one": "94–147 tok/s", "many": (8, "166 tok/s"), "context": "512K"},
        "hb_metrics": [
            ("1 stream", "94–147 tok/s", "code bench – short prompts"),
            ("8 streams", "166 tok/s", "155 tok/s at 4 streams"),
            ("Prefill", "4.7K tok/s", "flat from 8K to 512K"),
            ("Host RAM", "128–512 GB", "NVMe tiers below 512 GB"),
        ],
        "notes": [
            "Dense weights, KV cache, and hot/LRU experts stay in 32 GB VRAM while every routed miss executes on <strong>AVX-512 MXFP4 CPU kernels inside the captured CUDA graph</strong>.",
            "<strong>Bit-identical</strong> to the all-resident GPU path: 0 mismatches across ~19K MoE calls per rank; HumanEval <code>160/164</code> and MATH-500 level 5 <code>55/60</code> match native.",
            "<code>ENGRAM_MODE=nvme</code> streams Engram and cold experts via <code>io_uring</code>, scaling gracefully from 512 GB down to 128 GB hosts and 1–4× RTX 5090 or 1–2× PRO 6000.",
            "Built on the native DeepSeek stack and measured on the <code>Flash-1017</code> release (<code>Flash-1214</code> is a drop-in checkpoint with the identical weight layout); consumer RTX 5090 PCIe P2P is unlocked without driver patches by <code>rtx-p2p</code>.",
        ],
        "quality_gate": "Bit-exact against the all-GPU path (0 mismatches) · HumanEval 160/164 · MATH-500 level 5 55/60",
    },
    "glm54-nvfp4-8xpro6000": {
        "subtitle": "753B · 106-slot looped MoE · NVFP4",
        "coords": "SM_120 · TP8 / PP2 CUT=42\n1.08M–2.11M PURE VRAM KV",
        "topology": "8x-hypercube",
        "summary": "GLM-5.4 (753B, 106 slots) on 8× RTX PRO 6000: 1.08M–2.11M pure-VRAM KV, 111–150 tok/s on one stream (171 at K=7), 1,010 tok/s on 32, 6.54K prefill.",
        "stats": {"one": "111–150 tok/s", "many": (32, "1,010 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "111–150 tok/s", "18.6 ms/step · 171 at K=7"),
            ("32 streams", "1,010 tok/s", "947 decode · 3.13× stock"),
            ("Prefill", "6.54K tok/s", "PP2 cut=42 · 5.81K TP8"),
            ("GPU KV cache", "2.11M tok", "PP2 cut=42 · 1.08M TP8"),
        ],
        "notes": [
            "End-to-end FP16 NVFP4 dual-bank MLA (<code>glm54_dualbank_mla_sm120</code>) pins <code>Q</code> in 18 registers (<code>20.5 KiB</code> SMEM, 4 CTAs/SM), cutting 9K-context attention to <code>8.67 µs</code> (4.63× faster than BF16 dequant and faster than FP8 FlashInfer) while freeing <code>836 MiB/card</code> via a shared Split-K workspace.",
            "Fused <code>HRing + ResidualAdd + RMSNorm</code> obeys SM120's one-PCIe-aperture egress law with 7 hops, zero <code>CCTL.IVALL</code>, and overlapped AllGather + RMSNorm (<code>11.08 µs</code> live at 4 tokens, zero separate <code>fused_add_rms_norm</code> calls across all 106 layers), while DFlash2 aux-tap dedup halves 32-stream ITL p95 to <code>74.1 ms</code>.",
            "Zero-copy hybrid NVFP4 MoE shares identical <code>[w3, w1]</code> weights and swizzled block scales with zero extra VRAM (<code>B12X</code> decode + <code>FlashInfer CUTLASS</code> 4K prefill), paired with an early-PDL router, online FP8 DFlash2 + <code>lm_head</code>, and post-compile <code>sasskit</code> <code>L2::evict_first</code> MXFP8 (<code>1.92×</code> faster 48 MiB KV L2 re-reads).",
            "<strong>Re-entrant Loop-PP2 (<code>cut=42</code>, <code>MODE=pp2_reent</code>)</strong> runs TP4 intra-NUMA × PP2 via a 4-phase cyclic V1 runner (2-phase FULL + Breakable PIECEWISE CUDA graphs): <strong>zero duplicated physical layers</strong> (S0 55.07 GiB vs S1 55.02 GiB), zero cross-NUMA AllReduces, <strong><code>2,109,237</code> pure-VRAM KV tokens</strong>, and <strong><code>6,540 tok/s</code> cold prefill</strong> (2.23× stock at 262K).",
        ],
        "quality_gate": "6/6 parity · 3/3 needle @ 984K (TP8) · 6/6 needle @ 2× >1M (2,049,355 tok, 0 preemptions, pure VRAM) · bit-exact HRingNorm & L2-evict MXFP8",
    },
    "glm53-exl3-4xpro6000": {
        "subtitle": "753B · EXL3 3.08 bpw · four cards",
        "coords": "SM_120 · TP4×PP1 · DCP=2\n750K CTX · EXL3ARENA 128M",
        "topology": "4x-ring",
        "summary": "GLM-5.3 (753B) on 4× RTX PRO 6000: an EXL3 3.08 bpw pack with 750K context, 118 tok/s on one stream and 646 tok/s on 32. One-prompt agent deployment.",
        "stats": {"one": "118 tok/s", "many": (32, "646 tok/s"), "context": "750K"},
        "hb_metrics": [
            ("1 stream", "118 tok/s", "25.3 ms per step"),
            ("32 streams", "646 tok/s", "340–360 tok/s at 8 streams"),
            ("Prefill", "2.73K tok/s", "64K prompt · 2.20K at 750K"),
            ("GPU KV cache", "838,912 tok", "750K context on four cards"),
        ],
        "notes": [
            "Per-expert sensitivity-mixed EXL3 MUL1 (<code>3.08 bpw</code>: 1,536 experts at <code>K=4</code> across 70 mixed layers) cuts <code>13.5 GiB</code> and still lowers KL against BF16 by <code>7.54%</code> relative to the <code>3.24 bpw</code> pack.",
            "<code>Exl3Arena</code> packs mixed-K trellis &amp; scale slices into exact 128 MiB power-of-2 slabs, reclaiming <code>1.14 GiB/card</code> from PyTorch allocator rounding and unlocking <strong>750K context on 4 cards</strong>.",
            "Warp-specialized 8+8 SASS prefill (<code>x4c-ws8-v3</code>, <code>HMMA Y=1</code>), <code>L2::evict_first</code> decode cubins (<code>m8_l2ef</code>), a deterministic zero-spill <code>x4c_out</code> gather (no <code>atomicAdd</code>), and a <code>DCP=2</code> replica-pair indexer split.",
            "NUMA-local single-mmap CPU KV offload auto-sizes to host RAM (60 KiB/tok at <code>DCP=2</code>); exact needle retrieval 3/3 at both 500K and 750K.",
        ],
        "quality_gate": "Needle-in-a-haystack 3/3 at 500K and 750K · 7.54% lower KL than the 3.24 bpw pack",
    },
    "glm53-exl3-8xpro6000": {
        "subtitle": "753B · EXL3 3.08 bpw · eight cards",
        "coords": "SM_120 · TP4×PP2 · DCP=1\n1M CTX · 2.91M+4.53M KV",
        "topology": "8x-hypercube",
        "summary": "GLM-5.3 (753B) on 8× RTX PRO 6000: 1M context, 166 tok/s on one stream and 1,087 tok/s on 32, with 7.44M tokens of GPU + host KV cache. One-prompt agent deployment.",
        "stats": {"one": "166 tok/s", "many": (32, "1,087 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "166 tok/s", "18 ms per step"),
            ("32 streams", "1,087 tok/s", "512 tok/s at 8 streams"),
            ("Prefill", "6.0K tok/s", "5.26K tok/s at 500K"),
            ("KV cache", "7.44M tok", "2.91M GPU + 4.53M host RAM"),
        ],
        "notes": [
            "The same self-contained image and unified <code>thepiratelab/GLM-5.3-EXL3-3.08bpw</code> pack as the 4-card plate, scaled across 8× PCIe cards (<code>TP4×PP2</code>, 41/37 layer partition, <code>DCP=1</code>).",
            "Single-mmap PCIe-NUMA offload via <code>sched_setaffinity</code> balances <code>270 + 270 GiB</code> across dual sockets under default Docker seccomp — <strong>+61.6% CPU KV</strong> (<code>4.53M</code> tokens) and <code>479K</code>-token reload in <code>1.55 s</code> (59× vs cold).",
            "<code>TQ_FAIR</code> time-slicing keeps active decoders smooth at <code>65 tok/s</code> (ITL p95 <code>46 ms</code>) right beside cold 131K prefills.",
            "The image is self-contained: public <code>flying-dutchman@v1.5.0-glm53</code>, the zero-spill <code>libexl3_x4c_fast.so</code> gather library and all 8 <code>cubit</code>-verified SM120 cubins are baked in.",
        ],
        "quality_gate": "Needle-in-a-haystack 3/3 at 229K (41.7 s) · 7.54% lower KL than the 3.24 bpw pack",
    },
    "kimi-k31-hybrid-8xpro6000": {
        "name": "Kimi-K3.1-Pro (Hybrid + DSpark)",
        "subtitle": "1T+ hybrid MoE over PCIe",
        "coords": "SM_120 · TP8 · 524K CTX\nHYPERCUBE · 1.45M GPU KV",
        "topology": "8x-hypercube",
        "summary": "Kimi-K3.1-Pro (1T+ parameters) on 8× RTX PRO 6000 over plain PCIe: a GPU + CPU hybrid MoE with 1.45M tokens of GPU KV cache and 60.6 tok/s. One-prompt agent deployment.",
        "stats": {"one": "60.6 tok/s", "many": (8, "89.8 tok/s"), "context": "524K"},
        "hb_metrics": [
            ("1 stream", "60.6 tok/s", "code · 69.3 on verbatim"),
            ("8 streams", "89.8 tok/s", "67.6 tok/s at 2 streams"),
            ("Collectives", "11.68×", "hypercube reduce-scatter"),
            ("GPU KV cache", "1.45M tok", "986K with vision enabled"),
        ],
        "notes": [
            "Runs the 1T+ parameter <code>moonshotai/Kimi-K3.1-Pro</code> (896 experts, 93 layers) on 8× PCIe RTX PRO 6000 with an EXL3 + MXFP4 hybrid MoE, split between the GPUs and an in-graph dual-socket AVX-512 CPU tier.",
            "A <strong>3-level hypercube reduce-scatter</strong> over PCIe (<code>PIX→PHB→SYS</code>) replaces the flat 8×8 BAR1 incast: <strong>11.68×</strong> faster with 4× less inter-socket traffic, alongside a 3-stage 4+4 all-gather.",
            "Single-launch fused EXL3 decode cuts kernel launches per step from <code>1,962</code> to <code>654</code>, with <code>6→3</code> MoE fusion and a <strong>400 B Trellis-4 MLA KV</strong> record whose <code>W_UK_T</code>/<code>W_UV</code> rotation is done offline (0 µs at runtime).",
            "The 5-layer <code>Inferact/Kimi-K3.1-Pro-DSpark</code> drafter (<code>k≤7</code>) adds <strong>+25.7%</strong> single-stream speed and 2.73× the GPU KV pool; MoonViT3d vision is on by default (<code>986K</code> KV tokens, a 1241×1754 page OCRs in <code>2.57 s</code>) and <code>LANGUAGE_ONLY=1</code> reclaims the full <code>1.45M</code>.",
        ],
        "quality_gate": "Output parity 6/6 exact on held-out prompts (615/615 and 397/397) · 0 bit differences",
    },
    "qwen4-35b-exl3-1x5090": {
        "subtitle": "EXL3 5.75-d7 · 4-bit trellis-kv",
        "coords": "SM_120 · COLD-RAM UVA\n1M CTX ON A 64 GB RAM PC",
        "topology": "1x-5090-uva",
        "summary": "Qwen4-35B-A3B on one RTX 5090: 392 tok/s on one stream, 1,308 tok/s on eight, and a native 1M-token context on a 32 GB card with 4-bit trellis-kv.",
        "stats": {"one": "392 tok/s", "many": (8, "1,308 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "392 tok/s", "600 W · 368 at 400 W"),
            ("8 streams", "1,308 tok/s", "958 tok/s at 4 streams"),
            ("At 1M context", "258 tok/s", "1M cold prefill in 366 s"),
            ("KV cache", "3.93M tok", "host RAM · 1.17M at 64 GB"),
        ],
        "notes": [
            "<strong>4-bit L=12 <code>trellis-kv</code> QSA</strong> (<code>132 B/vec</code>, single-launch 36 KB fused-SMEM K+V Viterbi encoder) reaches <strong>2.22× lower KV-only KL</strong> than Qwen4's own QAT-trained NVFP4 KV (and 19% lower end-to-end KL than FP8 + NVFP4).",
            "<strong>Cold-RAM NUMA-local UVA</strong> attends directly over PCIe Gen5 x16 via 2-stage physical-block deduplication + <code>uint4</code> burst-gather — unlocking <strong>native 1M context at 258 tok/s on a single 32 GB GPU</strong>.",
            "Exact-mmap lossless BF16 PLE (<code>38.15 GiB</code>) bypasses PyTorch 64 GiB power-of-two rounding (−25.85 GiB), fitting full 1M context on a <strong>64 GB workstation</strong>.",
            "Direct <code>cubit</code> SM120 SASS: <code>L2::evict_first</code> routed MoE, <code>HMMA.16816</code> fused EXL3 dense (<code>K=7</code>) and a zero-register <code>LDG.E.NA.128</code> BF16 warp-GEMV on 2 MiB host pages; the self-contained image bakes <code>exllamav3</code> on Python 3.14.",
        ],
        "quality_gate": "KL 0.01184, 19% below the official FP8 + NVFP4 KV stack (2.22× lower KV-only KL) · needle retrieval at 1M tokens",
    },
    "qwen38-flash-4xpro6000": {
        "subtitle": "177B-A6B · bit-exact sm_120 decode",
        "coords": "SM_120 · TP4 · 256K CTX\n98.5 STEPS/S · BIT-EXACT",
        "topology": "4x-ring",
        "summary": "Qwen3.8-Flash-Next-FP8 on 4× RTX PRO 6000: bit-exact sm_120 decode at 98.5 steps/s (65 on stock vLLM), 243–346 tok/s on one stream and 256K context.",
        "stats": {"one": "243–346 tok/s", "many": (8, "410–559 tok/s"), "context": "256K"},
        "hb_metrics": [
            ("1 stream", "243–346 tok/s", "prose – code, 98.5 steps/s"),
            ("8 streams", "410–559 tok/s", "4.3K – 200-token prompts"),
            ("Prefill", "13.2K tok/s", "cold 32K–64K prompts"),
            ("GPU KV cache", "2.28M tok", "256K context · PLE on GPU"),
        ],
        "notes": [
            "TP-shards the 51 GB n-gram PLE table directly onto the 4 GPUs, removing the <code>1.2 ms/step</code> <code>cuStreamWaitValue32</code> CPU-offload graph stall (+10% decode, +15% prefill).",
            "Unlocks vLLM's CuTe-DSL skinny GEMM (upstream gated to B300) with SM120-tuned plans for ~480 BF16 decode projections per step.",
            "Custom SM120 FP8 <code>[32,32]</code> block-scaled MoE GEMV with fused <code>silu·up</code> and UE8M0 quantization in the down pass, on <code>LDG.E.NA.128</code> + <code>L2::evict_first</code> kernels (<code>1.87 TB/s</code>) — <strong>bit-exact</strong> against Triton.",
            "Bit-exact PCIe P2P push all-reduce, <strong>15–31% faster than NCCL</strong>, with pinned non-blocking PLE copies; decode runs at <code>98.5 steps/s</code> against <code>65</code> on the stock nightly, and every change sits behind a runtime switch.",
        ],
        "quality_gate": "Bit-exact against the reference Triton FP8 MoE (0 differing elements) · needle retrieval at 27.6K and 91.9K",
    },
    "ripple-65b-4xpro6000": {
        "subtitle": "Dense 65B + DFlash2 drafter",
        "coords": "SM_120 · TP4 · 512K CTX\nDYN K=15/11/7 · UBATCH=2",
        "topology": "4x-ring",
        "summary": "Ripple-65B Preview with its DFlash2 drafter on 4× RTX PRO 6000: 740 tok/s on one stream, 5,800 tok/s on 32 and 512K context. One-prompt agent deployment.",
        "stats": {"one": "740 tok/s", "many": (32, "5,800 tok/s"), "context": "512K"},
        "hb_metrics": [
            ("1 stream", "740 tok/s", "630 on stock checkpoint"),
            ("8 streams", "3,350 tok/s", "3,050 on stock checkpoint"),
            ("32 streams", "5,800 tok/s", "5,100 on stock checkpoint"),
            ("GPU KV cache", "3.27M tok", "512K context · BF16 KV"),
        ],
        "notes": [
            "PCIe P2P push all-reduce (shared with DeepSeek, bit-exact with NCCL) speeds up the 170 all-reduces of each step (+14% at 8 streams).",
            "Schedule-aware dynamic DFlash2 drafter (<code>k=15/11/7</code> by batch size) keeps <code>k=15</code> single-stream speed while gaining +6.5% at 32 streams.",
            "Two-microbatch TP decode (<code>DECODE_UBATCH=2</code>) overlaps half-batch all-reduces with GEMMs at 16–32 concurrent requests.",
            "An optional MXFP8 repack of the attention projections lifts single-stream decode from <code>630</code> to <code>740 tok/s</code>; GDDR7 hardware VMM compression of the scale tables is lossless (20/20 greedy runs bit-exact).",
        ],
        "quality_gate": "GSM8K-200 194/200 · needle-in-a-haystack 6/6 up to 399K · all-reduce bit-exact with NCCL",
    },
    "inkling2-4xpro6000": {
        "subtitle": "594B MoE · sm_100 to sm_120 port",
        "coords": "SM_120 · TP4 EP · 65K CTX\nON-THE-FLY MXFP6 L40–47",
        "topology": "4x-ring",
        "summary": "Inkling-2-Small (594B MoE) on 4× RTX PRO 6000: a day-0 sm_100 to sm_120 port at 490 tok/s on one stream and 4,200 tok/s on 32. One-prompt agent deployment.",
        "stats": {"one": "490 tok/s", "many": (32, "4,200 tok/s"), "context": "65K"},
        "hb_metrics": [
            ("1 stream", "490 tok/s", "75 steps/s · DSpark k=7"),
            ("8 streams", "1,840 tok/s", "620 tok/s on prose"),
            ("32 streams", "4,200 tok/s", "1,390 tok/s on prose"),
            ("VRAM per GPU", "86.9 GiB", "5.7 GiB saved by repacking"),
        ],
        "notes": [
            "Stock day-0 vLLM image refuses to load on <code>sm_120</code> (TRT-LLM-gen, Gluon <code>tcgen05</code>, and CuTe DSL kernels are <code>sm_100</code>-only).",
            "Rebuilds block-scaled NVFP4/MXFP8/<code>e2m3</code> persistent expert GEMMs and sheared relative-position attention from scratch on <code>mma.sync</code>.",
            "On-the-fly 6-bit <code>e2m3</code> repacking for layers 40–47 saves <code>5.7 GiB/card</code> (76–79% weights exact; GSM8K-200 <code>194/200</code> vs <code>195/200</code> released), freeing room for 65K context + DSpark.",
            "Full vision tower + DSpark argmax TP + schedule-scoped CUDA graph capture included.",
        ],
        "quality_gate": "GSM8K-200 194/200 (195/200 with the released weights) · needle-in-a-haystack 4/4 at 58K",
    },
    "kimi-k31-8xb300": {
        "subtitle": "sm_103a · 148-SM decode unlock",
        "coords": "SM_103A · TP8 · DCP8\n1M CTX · 15.07M GPU KV",
        "topology": "8x-b300",
        "summary": "Kimi-K3.1-Pro on 8× B300 HGX: 252 tok/s on one stream (+77% over stock vLLM), 2,715 tok/s on 64 and 1M context. One-prompt agent deployment.",
        "stats": {"one": "252 tok/s", "many": (64, "2,715 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "252 tok/s", "+77% vs stock · 259 prose"),
            ("32 streams", "1,964 tok/s", "61.5 tok/s per stream"),
            ("64 streams", "2,715 tok/s", "42.5 each · +36% vs stock"),
            ("GPU KV cache", "15.07M tok", "1M context + NVMe tier"),
        ],
        "notes": [
            "Unlocks vLLM's <code>latency_specialized</code> fused CuTe DSL decode path on 148-SM HGX B300 (upstream grid table hardcoded 152-SM GB300 and refused to boot).",
            "Adds fused DSpark drafter SwiGLU &amp; single-launch context-KV kernels, TP-sharded rank-512 Markov head, and fused prep/resample chains.",
            "Fixes Kimi K3.1 Chat &amp; Responses API compatibility for Codex/agent clients (<code>developer</code> role + tool-result rejoining).",
            "A companion opt-in <code>sm_103a</code> toolkit (<code>tools/k3_b300/</code>) adds HBM3e hardware VMM compression, a safe <code>48 MiB</code> L2-persist cap (below the <code>63.25 MiB</code> half-L2 cliff), <code>cubit</code> scheduling and a 29-rule SASS auditor.",
        ],
        "quality_gate": "GSM8K-200 196/200 (stock 197/200) · prefix-cache hits and multi-turn acceptance identical to stock",
    },
    "nemochonk-flash-4xpro6000": {
        "nav_tag": "EXL3",
        "subtitle": "Mistral 5 Flash · EXL3 trunk, direct SASS",
        "coords": "SM_120 · TP4 · 1M CTX\nEXL3 7/6 BPW · 277 CUBINS",
        "topology": "4x-ring",
        "summary": "NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on 4× RTX PRO 6000: 348–488 tok/s on one stream and 770 tok/s on eight, with vision and a 1M context in a 3.61M-token KV pool.",
        "stats": {"one": "348–488 tok/s", "many": (8, "770 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "348–488 tok/s", "400 W cap · 153.7 steps/s"),
            ("8 streams", "770 tok/s", "687 at 4 · 886 on GSM8K"),
            ("Prefill", "8.49K tok/s", "cold 47K · 7.51K at 187K"),
            ("GPU KV cache", "3.61M tok", "3.44× a full 1M context"),
        ],
        "notes": [
            "Mistral's 422B-A24B hybrid with its MTP drafter and Pixtral vision tower, resident on four 96 GB cards at <code>56.78 GiB</code> each, every routed expert in the checkpoint's own MXFP4. Decode runs at <strong>153.7 steps/s</strong> (2.4× stock): <code>348–488 tok/s</code> on one stream (<code>304</code> sampled), <code>687</code> on four and <code>770</code> on eight (<code>886</code> on GSM8K).",
            "The dense trunk runs from an EXL3 pack at 7 bits per weight (6 for the vision tower, <code>lm_head</code> and the drafter's dense layers), calibrated on activation Hessians; nine FFN matrices that quantize poorly stay BF16. It measures <code>KL 0.00295</code> against the BF16 model and keeps <code>99/100</code> on GSM8K. With token embeddings in host RAM, the FP8 KV pool doubles to <code>3.61M</code> tokens: 3.44 full 1M contexts in VRAM.",
            "277 kernels are assembled directly in Blackwell SASS with <code>cubit</code> instead of compiled: EXL3 matrix products with <code>L2::evict_first</code> loads, split-K variants without atomics, fused MLP epilogues, a one-launch <code>lm_head</code>. <code>sasskit</code> then rewrites kernels inside five compiled libraries (ALU port balance, register reuse, L2 policy) and keeps a rewrite only if it is bit-identical and faster in an AB/BA run on silicon.",
            "Kernel work lifted the step rate from <code>110</code> to <code>153.7 steps/s</code> on the same trunk. The W4A8 MoE kernel lost its grid-wide barriers; the GDP layers, the sparse indexer with its remap, sampling and the PCIe P2P all-reduce were fused into fewer launches, each sized to share an SM with the MoE side stream beside it. The drafter proposes from a 4-bit EXL3 copy of <code>lm_head</code>. Measured at a 400 W cap with a memory clock offset of +5000.",
        ],
        "quality_gate": "GSM8K 99/100 (99.0%) · KL 0.00295 against BF16 · needle-in-a-haystack 3/3 up to 269K · Pixtral vision and tool calling pass",
    },
    "nemochonk-flash-bf16-4xpro6000": {
        "nav_tag": "BF16",
        "subtitle": "Mistral 5 Flash · official BF16 checkpoint",
        "coords": "SM_120 · TP4 · 1M CTX\nOFFICIAL BF16 · NO EXL3",
        "topology": "4x-ring",
        "summary": "NemoChonk-Flash-422B-A24B on 4× RTX PRO 6000 with the official untouched BF16 checkpoint: 242–355 tok/s on one stream, 772 tok/s on eight and 1M context.",
        "stats": {"one": "242–355 tok/s", "many": (8, "772 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "242–355 tok/s", "400 W cap · 116.2 steps/s"),
            ("8 streams", "772 tok/s", "571 at 4 · 825 on GSM8K"),
            ("Prefill", "8.62K tok/s", "cold 47K · 7.41K at 187K"),
            ("GPU KV cache", "1.75M tok", "1.67× a full 1M context"),
        ],
        "notes": [
            "Serves the official <code>mistralai/NemoChonk-Flash-422B-A24B-Preview</code> checkpoint untouched — no EXL3 sidecar download required — on four 96 GB cards at <code>68.19 GiB</code> each with Pixtral vision and MTP drafting. Decode hits <strong>116.2 steps/s</strong> (+81% over stock): <code>242–355 tok/s</code> on one stream (<code>244</code> sampled), <code>571</code> on four and <code>772</code> on eight.",
            "All 484 dense trunk, vision and target <code>lm_head</code> projections run in unquantized BF16, paired with bit-exact Zero-Plane 12+4 compression on hot decode projections and native MXFP4 routed experts. The drafter proposes from an on-the-fly NVFP4 copy of <code>lm_head</code> while the target verifies against the exact BF16 head, keeping target verification mathematically lossless.",
            "Shares the full SM120 kernel stack of the EXL3 Turbo plate: barrier-free W4A8 MoE, fused rank-3 Householder GDP pre/post launches, fused sparse indexer with remap, native FP8 sparse attention, one-launch sampling, <code>sasskit</code>-patched libraries and a fused PCIe P2P all-reduce + wide-residual update.",
            "Pinned host-RAM token embeddings (exact BF16) leave a <code>1.75M</code>-token FP8 KV pool in VRAM (1.67 full 1M contexts), and the topology-aware zero-SM copy-engine all-reduce (<code>CE-ALT</code>) drives cold prefill to <strong>8.62K tok/s</strong> at 47K tokens (<code>7.41K</code> at 187K). Measured at a 400 W cap with a memory clock offset of +5000.",
        ],
        "quality_gate": "100% official BF16 trunk · GSM8K 99/100 (99.0%) · needle-in-a-haystack 3/3 up to 269K · Pixtral vision and tool calling pass",
    },
    "nemochonk-flash-2xpro6000": {
        "subtitle": "Mistral 5 Flash · GPU pool + CPU spillover",
        "coords": "SM_120 · TP2 · 1M CTX\nAVX-512 VNNI · 256 GB RAM",
        "topology": "2x-pro6000-hybrid",
        "summary": "NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on 2× RTX PRO 6000: the 422B model with vision on two cards and a CPU tier, 172–237 tok/s on one stream and 379 on eight.",
        "stats": {"one": "172–237 tok/s", "many": (8, "379 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "172–237 tok/s", "400 W cap · 81.3 steps/s"),
            ("8 streams", "379 tok/s", "315 tok/s at 4 streams"),
            ("GPU hit rate", "99.6%", "14,208 of 18,944 experts"),
            ("At 1M context", "157–239 tok/s", "host-RAM KV · 291 at 4"),
        ],
        "notes": [
            "The 206 GiB of routed experts do not fit two 96 GB cards. The GPUs keep 14,208 of the 18,944 experts resident, between 320 and 480 per layer by measured demand, and serve <strong>99.63%</strong> of the expert calls from VRAM across 28.4M calls. The full model runs with its MTP drafter, Pixtral vision and every expert in the checkpoint's own MXFP4, at <code>86.9 GiB</code> per card.",
            "A miss does not stall the step. Rank 0 publishes the missing experts before the layer's attention runs, an AVX-512 VNNI tier computes them on the host while both GPUs run attention, shared experts and their resident experts, and the result joins rank 0's output before the P2P all-reduce: the sum is the full MoE. Against the GPU kernel the CPU tier agrees to one BF16 unit in the last place.",
            "The host holds the 206 GiB expert store once: rank 0 maps it and rank 1 reads its half on demand, so 256 GB of RAM is enough. Promotions into the resident pool are planned on rank 0 and applied on both ranks in lockstep, with no CUDA graph recaptured. The trunk is the EXL3 pack of the four-card plate, run by the same SASS kernels, at <code>KL 0.00311</code> against BF16 and <code>99/100</code> on GSM8K.",
            "One stream decodes at <strong>172–237 tok/s</strong> (up to <code>81.3 steps/s</code>, <code>169</code> sampled), four at <code>315</code> and eight at <strong>379 tok/s</strong>, with cold prefill reaching <code>2.11K tok/s</code> at 187K tokens (400 W cap, +5000 memory clock). <code>PROFILE=1m</code> keeps <code>1.36M</code> tokens of 4-bit <code>trellis-kv</code> in host RAM for a native 1M context at <strong>157–239 tok/s</strong> (<code>291</code> on four streams) and passes a 269K needle test.",
        ],
        "quality_gate": "GSM8K 99/100 (99.0%) · KL 0.00311 against BF16 (0.00331 at 1M) · needle 32K/134K (269K at 1M) · vision and tool calling pass",
    },
    "nemochonk-flash-4x5090": {
        "name": "NemoChonk-Flash-422B-A24B (MoET Hybrid EXL3 + CPU tier)",
        "subtitle": "Mistral 5 Flash · four-card GPU + CPU",
        "coords": "SM_120 · TP4 · 1M CTX\nAVX-512 VNNI · 256 GB RAM",
        "topology": "hybrid-5090",
        "summary": "NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on 4× RTX 5090: a 422B GPU + CPU hybrid with vision, 97–196 tok/s on one stream (196 on eight) and up to 1M context.",
        "stats": {"one": "97–196 tok/s", "many": (8, "195.7 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "97–196 tok/s", "600 W · 96–212 at 400 W"),
            ("8 streams", "195.7 tok/s", "124 at 4 · 178 at 400 W"),
            ("524K in VRAM", "96–177 tok/s", "586K 4-bit trellis-kv"),
            ("At 1M context", "91–172 tok/s", "host-RAM KV · 1.22M pool"),
        ],
        "notes": [
            "Serves the full 422B-A24B model with Pixtral vision, MTP drafting (<code>k=3</code>) and every routed expert in native MXFP4 across <strong>four 32 GB cards</strong> (<code>25.4 GiB/card</code>) and a 256 GB AVX-512 host. Together the four cards hold 7,400 of the 18,944 experts in VRAM with 4× the memory bandwidth of a single 96 GB card.",
            "Dual-stream hybrid overlap runs resident GPU experts on a side stream concurrently with attention and shared experts on a high-priority main stream while a zero-spill 8-bit <code>vpdpbusd</code> AVX-512 VNNI CPU tier computes cold misses from a single <code>206.4 GiB</code> RAM store in parallel. Sharded 4× H2D staging and async promotion buffers eliminate copy-stream host stalls.",
            "The default FP8 profile holds <code>271K</code> tokens for a 262K context: <strong>97–196 tok/s</strong> on one stream at 600 W (<code>108</code> sampled, <code>195.7 tok/s</code> across eight streams, <code>1,017 tok/s</code> cold prefill at 47K) and <strong>96–212 tok/s</strong> at a 400 W cap (<code>1,057 tok/s</code> at 187K), scoring <strong>99/100</strong> on GSM8K at <code>KL 0.00383</code> against BF16.",
            "<code>PROFILE=vram512k</code> fits 586K tokens of 4-bit <code>trellis-kv</code> in VRAM for a 524K context at <strong>96–177 tok/s</strong> (178 on eight streams, <code>KL 0.00498</code>). <code>PROFILE=1m</code> moves 1.22M tokens into host RAM for a native 1M context at <strong>91–172 tok/s</strong> (<code>KL 0.00442</code>). The 600 W figures use clock offsets of +300 (core) and +6000 (memory) over PCIe P2P via <code>rtx-p2p</code>.",
        ],
        "quality_gate": "GSM8K 99/100 (99.0%) · KL 0.00383 (0.00498 524K, 0.00442 1M) · needle 33K/131K/246K & 262K 4-bit · Pixtral vision & tools pass",
    },
    "nemochonk-flash-2x5090": {
        "name": "NemoChonk-Flash-422B-A24B (MoET Hybrid EXL3 + CPU tier)",
        "subtitle": "Mistral 5 Flash · two-card GPU + CPU",
        "coords": "SM_120 · TP2 · 1M CTX\nAVX-512 VNNI · 256 GB RAM",
        "topology": "2x-5090-hybrid",
        "summary": "NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on 2× RTX 5090: a 422B GPU + CPU hybrid with vision, 71–117 tok/s on one stream (107 on eight) and up to 1M context.",
        "stats": {"one": "71–117 tok/s", "many": (8, "106.8 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "71–117 tok/s", "600 W · 69–111 at 400 W"),
            ("8 streams", "106.8 tok/s", "80 at 4 · 102 at 600 W"),
            ("524K in VRAM", "66–105 tok/s", "579K 4-bit trellis-kv"),
            ("At 1M context", "67–101 tok/s", "host-RAM KV · 1.21M pool"),
        ],
        "notes": [
            "Serves the full 422B-A24B model with Pixtral vision, MTP drafting (<code>k=2</code>) and every routed expert in native MXFP4 across <strong>two 32 GB cards</strong> (<code>26.8 GiB/card</code>) and a 256 GB AVX-512 host. Lossless VRAM recovery (<code>~1.83 GiB/card</code>: early bit-exact BF16 gate release, shared K=6 <code>lm_head</code>, compact workspaces) fits 3,472 dynamic experts in 64 GiB total VRAM — outperforming a single 96 GB card across every benchmark.",
            "Dynamic-Aware DP placement (boosting MTP layer 36 to 200 slots) and global-budgeted EMA promotions (<code>GlobEMA</code>) cut H2D churn by ~6× while parallel 8-thread AVX-512 non-temporal gather preserves L3 cache. A single-barrier 30-core Zen 5 <code>vpdpbusd</code> CPU tier hits up to <strong>151 GB/s</strong> from the single <code>206.4 GiB</code> RAM store, overlapped with dual-stream GPU experts and 1-launch TP=2 P2P all-reduce.",
            "The default <code>PROFILE=vram256k</code> holds 296K tokens of 4-bit <code>trellis-kv</code> in VRAM for a 262K context: <strong>71–117 tok/s</strong> (peak <code>120.4</code>) on one stream at 600 W (<code>83.4</code> on four, <code>101.7</code> on eight) and <strong>69–111 tok/s</strong> at a 400 W cap (<code>106.8 tok/s</code> on eight streams, <code>953–999 tok/s</code> cold prefill at 47K–187K), scoring <strong>99/100</strong> on GSM8K at <code>KL 0.00510</code> against BF16.",
            "<code>PROFILE=fp8</code> serves 272K FP8 tokens at <strong>66–115 tok/s</strong> (<code>KL 0.00424</code>). <code>PROFILE=vram512k</code> fits 579K 4-bit tokens in VRAM for a 524K context at <strong>66–105 tok/s</strong> (peak 114, 97 on eight streams, <code>KL 0.00551</code>). <code>PROFILE=1m</code> puts 1.21M tokens in host RAM for a native 1M context at <strong>67–101 tok/s</strong> (peak 112, <code>KL 0.00473</code>). The 600 W figures use +300 core / +6000 memory offsets over PCIe P2P via <code>rtx-p2p</code>.",
        ],
        "quality_gate": "GSM8K 99/100 (99.0%) · KL 0.00424 FP8 (0.00510 262K, 0.00551 524K, 0.00473 1M) · needle 33K/131K/246K & 262K 4-bit · Pixtral vision & tools pass",
    },
    "nemochonk-flash-1xpro6000": {
        "subtitle": "Mistral 5 Flash · single-card GPU + CPU",
        "coords": "SM_120 · 1 GPU · 1M CTX\nAVX-512 VNNI · 256 GB RAM",
        "topology": "1x-pro6000-hybrid",
        "summary": "NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on one RTX PRO 6000: a 422B GPU + CPU hybrid with vision, 55–88 tok/s (92 FP8) and up to a native 1M context.",
        "stats": {"one": "55–88 tok/s", "many": (2, "59.1 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "55–88 tok/s", "524K VRAM · 92.3 on FP8"),
            ("2 streams", "59.1 tok/s", "37.8 per stream · 53 GSM8K"),
            ("GPU hit rate", "91.6%", "6,656 of 18,944 experts"),
            ("At 1M context", "55–90 tok/s", "host-RAM KV · 1.22M pool"),
        ],
        "notes": [
            "Serves the full 422B-A24B model with Pixtral vision, MTP drafting (<code>k=2</code>) and every routed expert in native MXFP4 from a <strong>single 96 GB card</strong> (<code>88.8 GiB</code>) and a 256 GB AVX-512 host. The GPU holds 6,656 of the 18,944 experts resident (120–272 per layer by measured demand) and hits <strong>91.6%</strong> of routed expert calls in VRAM across 20M calls.",
            "Cold experts execute on a 60-thread AVX-512 VNNI CPU tier from the single <code>206.4 GiB</code> host-RAM store while the GPU runs the layer's attention, shared experts and resident experts in parallel. The dense trunk is the same Hessian-calibrated EXL3 7/6-bpw pack and 277 <code>cubit</code> SASS kernels as the four-card plate, with token embeddings pinned in host RAM.",
            "The default <code>PROFILE=vram512k</code> keeps <code>574K</code> tokens of 4-bit <code>trellis-kv</code> in VRAM for a 524K context: <strong>55–88 tok/s</strong> on one stream (<code>34.0 steps/s</code>, <code>59</code> sampled), <strong>59.1 tok/s</strong> across two streams, and <code>710 tok/s</code> cold prefill at 47K tokens, at <code>KL 0.00440</code> against BF16 and <strong>99/100</strong> on GSM8K.",
            "<code>PROFILE=speed</code> switches to FP8 KV for a 262K context at up to <strong>92.3 tok/s</strong> (<code>737 tok/s</code> cold prefill, <code>KL 0.00341</code>). <code>PROFILE=1m</code> moves <code>trellis-kv</code> into <code>4.33 GiB</code> of NUMA-local host RAM for a native 1M context (<code>1.22M</code> tokens) at <strong>55–90 tok/s</strong> (<code>52.6</code> on two streams). Measured at a 400 W cap with a +5000 memory clock.",
        ],
        "quality_gate": "GSM8K 99/100 (99.0%) · KL 0.00440 (0.00341 FP8, 0.00401 1M) · needle 32K/134K · Pixtral vision and tool calling pass",
    },
    "nemochonk-nano-2x5090": {
        "subtitle": "Mistral 5 Nano · EXL3 trunk, with vision",
        "coords": "SM_120 · TP2 · 1M CTX\nEXL3 7/6 BPW · VISION ON",
        "topology": "2x-pair",
        "summary": "NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on 2× RTX 5090: the full model with vision on two cards, 554–748 tok/s on one stream and 1,253 tok/s on eight.",
        "stats": {"one": "554–748 tok/s", "many": (8, "1,253 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "554–748 tok/s", "600 W · 518–698 at 400 W"),
            ("8 streams", "1,253 tok/s", "947 tok/s at 4 streams"),
            ("Prefill", "17.5K tok/s", "cold 48K prompt · 600 W"),
            ("524K in VRAM", "452–586 tok/s", "546K 4-bit trellis-kv"),
        ],
        "notes": [
            "The full 95B model, its MTP drafter and the Pixtral vision tower stay resident on two 32 GB cards, with every routed expert in the checkpoint's own MXFP4. One stream decodes at <strong>554–748 tok/s</strong> (<code>299 steps/s</code>) at 600 W, and at <code>518–698 tok/s</code> with the power capped at 400 W, ahead of the model's BF16 preset on four RTX 5090s (<code>590 tok/s</code>).",
            "The dense trunk runs from a Hessian-calibrated EXL3 pack (7 bits for text, 6 for vision, <code>lm_head</code> and MTP, plus a 3-bit MTP draft head) via 135 <code>cubit</code> SM120 direct SASS cubins: one-launch <code>ol1_k6</code> target <code>lm_head</code>, co-resident <code>.regcount 48</code> fused-epilogue GEMMs and zero-SMEM 256-bit HMMA latent projections fusing <code>down_proj</code> straight into MXFP8.",
            "Three context profiles ship in the launcher. FP8, the default and fastest, holds <code>293K</code> tokens for a 262K context (<code>KL 0.00679</code>). <code>PROFILE=vram512k</code> keeps <code>546K</code> tokens of 4-bit <code>trellis-kv</code> in VRAM for a 524K context at <code>452–586 tok/s</code> (KL 0.00808). <code>PROFILE=1m</code> moves 1.38M tokens into host RAM for a native 1M context.",
            "On four streams the FP8 profile holds <code>947 tok/s</code> and on eight <code>1,253</code> (<code>1,195</code> with 4-bit KV), prefilling a cold 48K prompt at <code>17.5K tok/s</code> (<code>14.4K</code> at 400 W). The 600 W figures use clock offsets of +300 (core) and +6000 (memory). Both cards communicate over a single-launch PCIe P2P all-reduce unlocked by <code>rtx-p2p</code>.",
        ],
        "quality_gate": "GSM8K 98/100 (1,329 tok/s) · KL 0.00679 (0.00808 4-bit) · needle 33K/134K/252K & 268K 4-bit · Pixtral vision & tools pass",
    },
    "nemochonk-nano-1x5090": {
        "subtitle": "Mistral 5 Nano · GPU + CPU hybrid",
        "coords": "SM_120 · 1 GPU · 1M CTX\nAVX-512 VNNI · 64 GB RAM",
        "topology": "1x-5090-hybrid",
        "summary": "NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on one RTX 5090: a GPU + CPU hybrid with vision, 278–367 tok/s on one stream and 531K context in VRAM (1M in host RAM).",
        "stats": {"one": "278–367 tok/s", "many": (2, "256 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "278–367 tok/s", "600 W · 258–349 at 400 W"),
            ("2 streams", "256 tok/s", "aggregate on GSM8K-100"),
            ("524K in VRAM", "259–336 tok/s", "531K 4-bit trellis-kv"),
            ("Prefill", "6.59K tok/s", "4.66K with 4-bit cache"),
        ],
        "notes": [
            "The full 95B model, with Pixtral vision, MTP drafting and every routed expert in the checkpoint's own MXFP4, on one 32 GB card and a 64 GB AVX-512 host. The GPU keeps 6,380 to 6,960 of the 14,848 experts (<code>93.3%</code> hit rate); misses run on the CPU via 512-bit AVX-512 VNNI dual-block kernels from a <code>46.2 GiB</code> RAM store.",
            "A miss does not stall the step: the CPU computes cold experts in <code>67 µs</code> while the GPU runs the layer's attention and shared experts, keeping GPU wait at <code>10–25 µs</code>. Static DMA promotions replace cold slots on a side stream (<code>window 6</code>, <code>cap 2</code>) with zero CUDA graph recapture.",
            "The dense trunk runs from the EXL3 pack via 135 <code>cubit</code> SM120 direct SASS cubins — including fused <code>clamped_relu2</code> shared-expert GEMMs, 3-bit MTP draft head (<code>−100 MiB</code> VRAM) and host-RAM UVA token embeddings — freeing VRAM for more resident experts and context (<code>KL 0.00670</code>, <code>97.53%</code> top-1).",
            "Three profiles ship in the launcher. <code>PROFILE=speed</code> holds <code>240</code> mean slots per layer and a 156K FP8 cache for <strong>278–367 tok/s</strong> (<code>374</code> peak at 400 W). The default keeps <code>531K</code> tokens of 4-bit <code>trellis-kv</code> in VRAM at <code>259–336 tok/s</code>; <code>PROFILE=1m</code> puts <code>1.09M</code> tokens in host RAM. The 600 W runs use +300 core and +6000 memory offsets.",
        ],
        "quality_gate": "GSM8K 99/100 · KL 0.00670 against BF16 · needle 268K in VRAM & 1M in host RAM · Pixtral vision OCR and tool calling pass",
    },
    # --- plates from catalog.local.json (engines outside vLLM-Moet): one plate per model, like every
    #     other plate; their summary and quality gate live in that file ---
    "nemochonk-nano-m5max": {
        "subtitle": "Mistral 5 Nano · HeavyMetal, with vision",
        "coords": "METAL 4.1 · NAX · 1M CTX\n5B6B + MXFP4 · VISION ON",
        "topology": "m5max-unified",
        "stats": {"one": "130–150 tok/s", "many": (8, "294 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "130–150 tok/s", "MTP K=1–3 · 106.4 no MTP"),
            ("8 streams", "294 tok/s", "283 at 4 · max_slots 8"),
            ("Prefill", "2,047 tok/s", "1K · 1,702 at 16K WY NAX"),
            ("1M context", "2.06 GiB", "trellis-kv · 128–142 tok/s"),
        ],
        "notes": [
            "Runs the full 95B Mistral 5 Nano model, its MTP drafter and 30-layer Pixtral vision natively on Apple Silicon via HeavyMetal Engine 8 (84 custom Metal 4.1 GPU kernels, zero Python or Docker). All 512 routed experts per layer stay bit-exact in Mistral's official OCP MXFP4, while routed <code>w2</code> weights use bit-exact neuron-major <code>MXFP4_G32_T</code> transpose to unlock <strong>86.85% lossless zero-skipping</strong> at zero extra RAM.",
            "The dense trunk (32 Householder-GDP mixers, 8 DeepSeek Sparse Attention mixers, dense/shared projections and MTP) uses a Hessian-calibrated <code>5b6b</code> HMQ ABI v2 pack (<code>RHT128_LM5_G128</code> LDLQ + inline 6-bit sparse dense and shared <code>w2</code> + 6-bit <code>lm_head</code>), hitting <strong>KL 0.00836</strong> (96.23% top-1, 100% top-5) &mdash; beating the official MXFP8 reference (0.00967). BF16 <code>embed.bin</code> (1.50 GiB) stays on CPU <code>mmap</code>.",
            "One stream decodes at <strong>130.5–149.6 tok/s</strong> with lossless native MTP (<code>K=1–3</code>, <code>106.4 tok/s</code> without MTP; live HTTP at the default <code>K=2</code>: <code>91.6→132.0–147.3 tok/s</code>, 78.3% acceptance). Multi-slot continuous batching scales to <strong>283.4 tok/s</strong> on four streams, the default slot count, and <strong>293.7 tok/s</strong> on eight with <code>max_slots 8</code>, with cold WY NAX prefill at <code>2,047</code> (1K), <code>1,935</code> (4K) and <code>1,702 tok/s</code> (16K).",
            "Two paged KV engines ship out of the box. <code>hm pull</code> registers <code>Q8_0</code> with a 262,144-token window; 4-bit L=12 <code>trellis-kv</code> holds a native 1M context in <strong>2.06 GiB</strong> KV plus 1.16 GiB indexer once the model's config entry sets <code>kv_quant</code>, <code>max_seq</code> and <code>kv_pages</code> (<code>128.4–141.9 tok/s</code> with MTP on short prompts, KL 0.00935). Lossless BF16 <code>vision.hmq</code> (3.11 GiB) lazy-loads in 2.6 ms on the first image (20.2 ms at 224 px, 85.4 ms at 448 px); text-only RAM is 49.6 GiB with one slot, 0 GB when idle.",
        ],
    },
    "qwen4-35b-hmq-m5max": {
        "subtitle": "HeavyMetal · native Metal 4.1, HMQ v2",
        "coords": "METAL 4.1 · NAX · 40 GPU CORES\n1M CTX · HMQ V2 · MTP3 K=3",
        "topology": "m5max-unified",
        "stats": {"one": "120.4 tok/s", "many": (8, "151.0 tok/s"), "context": "1M"},
        "hb_metrics": [
            ("1 stream", "120.4 tok/s", "MTP3 K=3 · 62% accepted"),
            ("8 streams", "151.0 tok/s", "131.8 at 4 · max_slots 8"),
            ("Prefix cache", "55.3 ms", "100K cold NVMe restore"),
            ("1M context", "5.67 GiB", "4-bit trellis-kv, 22.72 dB"),
        ],
        "notes": [
            "<strong>HeavyMetal</strong> is a native engine for Apple Silicon: pure C++20, Objective-&#8288;C++20 and Metal 4.1, with <code>heavymetal.metallib</code> embedded in the <code>hm</code> binary &mdash; no Python, PyTorch or Docker. Qwen4's 40 layers (30 Gated DeltaNet layers and 10 sparse-attention layers over a routed MoE) run on hand-written kernels that choose their path by batch width: the dense kernels run a coalesced <code>uint4</code> register GEMV up to <code>M&nbsp;=&nbsp;8</code> and NAX <code>matmul2d</code> above it.",
            "Native MTP3 speculative decoding (<code>K=3</code>, 62% of the drafted tokens accepted) decodes one stream at <strong>120.4 tok/s</strong>, 1.49× the rate without drafting. Continuous batching carries <strong>131.8 tok/s</strong> across four streams, the slot count the daemon opens on this Mac, and <strong>151.0 tok/s</strong> across eight with <code>max_slots 8</code>. The engine drafts three tokens ahead for up to two streams, one for up to four, and none beyond.",
            "The checkpoint is progressive HMQ v2: a <code>20.83&nbsp;GiB</code> 4-bit base, an <code>8.61&nbsp;GiB</code> refinement to 6-bit/8-bit precision, and a <code>38.15&nbsp;GiB</code> BF16 PLE table that stays on CPU <code>mmap</code>. The daemon also serves the 4-bit base alone, as <code>qwen4-35b-a3b-lite</code>, from the same buffer (<code>+0&nbsp;B</code> of duplicate weights). The 6-bit/8-bit format measures <code>KL 0.01811</code> against BF16 over 21,395 tokens, 7.3% below official FP8 W8A16. A separate 3-bit pack (<code>26.7&nbsp;GiB</code>) fits Macs from 24 GB; on the M5 Max it decodes at 90–97 tok/s without MTP3.",
            "4-bit L=12 <code>trellis-kv</code> stores a 1M-token context in <strong>5.67 GiB</strong> (22.72 dB SQNR), and the ten sparse-attention layers read it in <code>0.305 ms</code> per token at 1M context. The two-tier prefix cache restores a 100K-token prefix from NVMe in <strong>55.3 ms</strong>. The 27-layer BF16 vision tower encodes a 448×448 image in <code>21.7 ms</code>. The daemon idles at <code>0&nbsp;GB</code> of GPU RAM and speaks the OpenAI API and Anthropic Messages on one port.",
        ],
    },
    "dory2-4b-hmq-m5max": {
        "subtitle": "HeavyMetal · looped 4B, depth set by effort",
        "coords": "METAL 4.1 · NAX · 40 GPU CORES\n262K CTX · HMQ 5B6B · K=1–4",
        "topology": "m5max-unified",
        "stats": {"one": "124.6 tok/s", "many": (4, "287.5 tok/s"), "context": "262K"},
        "hb_metrics": [
            ("1 stream", "124.6 tok/s", "greedy burst · 64 sampled"),
            ("4 streams", "287.5 tok/s", "greedy · 98 sampled"),
            ("Low effort", "178.5 tok/s", "1 loop · greedy GPU burst"),
            ("High effort", "100.4 tok/s", "3 loops · 95.3 at 4 loops"),
        ],
        "notes": [
            "<strong>Dory2.0-4B</strong> is a looped model: 14 input layers, 24 recurrent layers that run <code>K</code> times, and 14 output layers, mixing Householder gated-delta-product layers, grouped-query attention and a ReLU² MLP. HeavyMetal maps the <code>reasoning_effort</code> of each request to the loop count &mdash; one loop for low, two by default, three for high, four for <code>xhigh</code> &mdash; so one 3.36 GiB checkpoint trades speed for depth per request.",
            "At one and two loops the model decodes as a GPU-resident burst, which runs at temperature 0: <strong>178.5 tok/s</strong> at low effort, <strong>124.6 tok/s</strong> at the default depth, and <strong>287.5 tok/s</strong> across four such streams, the daemon's slot count. A request that samples is decoded token by token: <code>64 tok/s</code> on one stream, <code>98</code> on four. At three and four loops a one-loop pass drafts ahead and the full depth verifies every token (<code>loop_draft</code>): <strong>100.4</strong> and <strong>95.3 tok/s</strong> on short replies, <code>91</code> and <code>79</code> over 512 tokens. All over live HTTP.",
            "The pack is Hessian-calibrated HMQ <code>5b6b</code>. Recurrent mixers and loop adapters use a 5-bit Lloyd-Max code under a block-128 randomized Hadamard transform (<code>RHT128_LM5_G128</code>); the MLP <code>down_proj</code> is stored transposed in inline 6-bit, so the ReLU² activations, about 87% of them zero, skip their columns. Embeddings, norms and the loop conditioning stay BF16, and <code>weights.hmq</code> is checked against BLAKE3-256 on pull.",
            "The 262K-token context sits in a paged 8-bit KV cache (<code>Q8_0</code>). The daemon idles at <code>0&nbsp;GB</code> of GPU RAM and wakes the model in <strong>160 ms</strong> on the first request; fully provisioned, with 4,096 KV pages and the draft pool, it holds <code>13.79&nbsp;GiB</code>. <code>hm pull</code> registers this full profile on any Mac; <code>hm init --force</code> rewrites the whole config (all models, server settings) to fit the memory the Mac has. One port speaks the OpenAI API and Anthropic Messages, where <code>output_config.effort</code> sets the same depth.",
        ],
    },
    "edge0-8b-hmq-m5max": {
        "subtitle": "HeavyMetal · the low-latency 4-bit MoE",
        "coords": "METAL 4.1 · NAX · 40 GPU CORES\n131K CTX · 4-BIT HMQ · Q8 KV",
        "topology": "m5max-unified",
        "stats": {"one": "447 tok/s", "many": (16, "1,405 tok/s"), "context": "131K"},
        "hb_metrics": [
            ("1 stream", "447 tok/s", "sampled · 450 greedy"),
            ("16 streams", "1,405 tok/s", "1,136 at 8 · 786 at 4"),
            ("Messages API", "25.9 ms", "21.5 ms as an SSE stream"),
            ("Active memory", "~5–6 GiB", "runs on 16 GB Macs"),
        ],
        "notes": [
            "<strong>Edge0-8B-A1B</strong> is the fast path of the daemon: an 8B MoE with 1B active parameters, packed to 4 bits in <code>4.17&nbsp;GiB</code>. HeavyMetal runs its 24 layers natively on Metal 4.1 &mdash; 18 recurrent KDA layers and 6 latent-attention (MLA) layers over a routed MoE with a shared expert and LoRA adapters &mdash; with the ByteLevel BPE tokenizer in C++ and no Python, PyTorch or Docker underneath.",
            "Attention state lives in a paged 8-bit KV pool (<code>Q8_0</code>): <code>41&nbsp;KiB</code> per page and layer, <code>246&nbsp;KiB</code> for a 64-token page across the six MLA layers, 1.76× smaller than BF16. The pack's <code>config.json</code> sets a 131,072-token context. Prefill runs through a FlashMLA NAX kernel and decode in a single command buffer.",
            "Decode batches up to 32 slots and drafts ahead from n-grams, 4 to 10 tokens at a time, with the recurrent state kept in pooled snapshots for rollback. Over live HTTP one stream decodes at <strong>447 tok/s</strong> with the default sampling (450 greedy), and sixteen streams, the slot count the daemon opens on this Mac, carry <strong>1,405 tok/s</strong> together (786 on four, 1,136 on eight; 1,491 greedy). The README times a <code>/v1/messages</code> call to this model at <strong>25.9 ms</strong>, or 21.5 ms as an SSE stream.",
            "It is the model the daemon's router leans on for short, latency-bound work and in Eco mode on battery: autocomplete, quick chat, and <code>POST /v1/decide</code>, which answers a decision in one forward pass with no decoded tokens. Loaded, it takes about 5–6 GiB of unified memory and runs on Macs from 16 GB; idle, the daemon holds <code>0&nbsp;GB</code> of GPU RAM.",
        ],
    },
}

# The order of the index, and so the plate numbers: the lab's best results first. It is an
# editorial order, kept by hand (README.md, "Order of the index"), because no single figure ranks a
# 35B model on one card against a 1T+ model on eight. The plates of one model sit together, the
# faster configuration first; lint_order() checks that much, and that every plate has its place.
INDEX_ORDER = [
    "deepseek-v41-4xpro6000",      # the flagship
    "deepseek-v41-hybrid-5090",
    "nemochonk-flash-4xpro6000",   # Mistral 5: Flash, then Nano
    "nemochonk-flash-bf16-4xpro6000",
    "nemochonk-flash-2xpro6000",
    "nemochonk-flash-4x5090",
    "nemochonk-flash-2x5090",
    "nemochonk-flash-1xpro6000",
    "nemochonk-nano-2x5090",
    "nemochonk-nano-1x5090",
    "nemochonk-nano-m5max",       # the same model on Apple Silicon (HeavyMetal)
    "glm54-nvfp4-8xpro6000",        # the largest models: 753B/106-slot looped, then 753B, then 1T+
    "glm53-exl3-8xpro6000",
    "glm53-exl3-4xpro6000",
    "kimi-k31-8xb300",
    "kimi-k31-hybrid-8xpro6000",
    "qwen4-35b-exl3-1x5090",
    "qwen4-35b-hmq-m5max",        # the same model on Apple Silicon (HeavyMetal)
    "qwen38-flash-4xpro6000",
    "dory2-4b-hmq-m5max",         # HeavyMetal's own models on Apple Silicon
    "edge0-8b-hmq-m5max",
    "ripple-65b-4xpro6000",
    "inkling2-4xpro6000",
]


# One sentence per topology specimen (assets/plates.json): the figure is a drawing in characters, and
# this is what it says to a reader who cannot see it. lint_editorial() stops on a specimen without one.
TOPOLOGY_ALT = {
    "4x-ring": "Diagram: four SM120 GPUs joined in a ring by PCIe peer-to-peer links.",
    "2x-pair": "Diagram: two SM120 GPUs joined by one full-duplex PCIe peer-to-peer link.",
    "2x-pro6000-hybrid": "Diagram: two 96 GB GPUs hold the hot experts and exchange data over PCIe peer-to-peer; an AVX-512 VNNI CPU tier computes the cold experts from an MXFP4 store, and the misses join at rank 0.",
    "2x-5090-hybrid": "Diagram: two 32 GB GPUs hold the hot experts and exchange data over PCIe peer-to-peer; an AVX-512 VNNI CPU tier computes the cold experts from an MXFP4 store, and the misses join at rank 0.",
    "1x-pro6000-hybrid": "Diagram: one RTX PRO 6000 with 96 GB holds the hot experts and the EXL3 trunk; across PCIe 5 an AVX-512 VNNI CPU tier computes the cold experts from an MXFP4 store while the GPU works.",
    "1x-5090-hybrid": "Diagram: one RTX 5090 with 32 GB holds the hot experts and the EXL3 trunk; across PCIe 5 an AVX-512 VNNI CPU tier computes the cold experts from an MXFP4 store while the GPU works.",
    "1x-5090-uva": "Diagram: one RTX 5090 with 32 GB runs the EXL3 weights on cubit SASS kernels and, across PCIe 5, attends to a trellis-kv pool for a 1M-token context kept in host RAM.",
    "8x-hypercube": "Diagram: eight SM120 GPUs connected as a hypercube over PCIe in three levels: under one switch, across one host bridge, then across the system.",
    "hybrid-5090": "Diagram: RTX 5090 cards hold the hot experts beside an AVX-512 CPU tier that computes the cold ones inside the same bit-exact CUDA graph, over an NVMe store read with io_uring.",
    "8x-b300": "Diagram: eight B300 GPUs in two rows of four, joined through NVLink 5 and an NVSwitch.",
    "m5max-unified": "Diagram: an Apple M5 Max, 40 GPU cores on Metal 4.1, reads the weights through zero-copy buffers from 128 GB of unified memory, beside an NVMe prefix cache.",
}

ICONS = {
    "down": "M6 1.5v9M2.5 7 6 10.5 9.5 7",
    "right": "M1.5 6h9M7 2.5 10.5 6 7 9.5",
    "left": "M10.5 6h-9M5 2.5 1.5 6 5 9.5",
    "out": "M3 9l6-6M4.2 3H9v4.8",
    "copy": "M4.2 4.2h6.3v6.3H4.2zM1.5 7.8V1.5h6.3",
}


def icon(name: str) -> str:
    return (
        f'<svg class="ico" viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" focusable="false">'
        f'<path d="{ICONS[name]}" fill="none" stroke="currentColor" stroke-width="1.15" '
        f'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


BRAND_GLYPH = (
    '<svg class="brand-glyph" viewBox="0 0 32 32" width="20" height="20" aria-hidden="true" focusable="false">'
    '<path d="M16.9 5.2c5.2 2.6 6.9 8.2 5.6 14.1h-5.6z" fill="#ece6d8"/>'
    '<path d="M14.9 8.2c-3.9 2.4-5.4 6.5-5 11.1h5z" fill="#9ba88e"/>'
    '<path d="M15.9 4v16" stroke="#cdb583" stroke-width="1.1" stroke-linecap="round"/>'
    '<path d="M5.2 21.4h21.6l-2.9 5.1H8.2z" fill="#cdb583"/></svg>'
)


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def asset(prefix: str, name: str) -> str:
    """Asset URL with a content hash, so a deploy never pairs new HTML with stale cached CSS/JS."""
    with open(os.path.join(SITE_DIR, "assets", name), "rb") as fh:
        digest = hashlib.sha1(fh.read()).hexdigest()[:10]
    return f"{prefix}assets/{name}?v={digest}"


def roman(n: int) -> str:
    """Plate numeral: 4 -> 'IV', 13 -> 'XIII'."""
    out = ""
    for value, glyph in (
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
        (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ):
        while n >= value:
            out += glyph
            n -= value
    return out


# Advance widths of the roman glyphs in the numeral face of the index (Cormorant Garamond 400, in em,
# tracking included). They only rank numerals by width; the browser measures the one that wins.
NUMERAL_ADVANCE = {"I": 0.352, "V": 0.686, "X": 0.672, "L": 0.553, "C": 0.706, "D": 0.76, "M": 0.92}


def widest_numerals(n: int) -> list[str]:
    """The numerals of an index of n plates that may be its widest ('XVIII', 'XXIII' and 'XXIV' of 24).
    Every row carries them as an invisible ruler (data-fit, one per line), so the numeral column is
    as wide as the index needs, whatever its length. Which of them is the widest depends on the
    typeface the reader ends up with, so the browser measures all that come close."""
    numerals = [roman(i) for i in range(1, n + 1)]
    width = lambda numeral: sum(NUMERAL_ADVANCE[g] for g in numeral)
    top = max(map(width, numerals))
    return [numeral for numeral in numerals if width(numeral) >= top - 0.4]


def split_name(name: str) -> tuple[str, str]:
    """'GLM-5.3 (753B, EXL3 3.08 bpw)' -> ('GLM-5.3', '753B, EXL3 3.08 bpw')."""
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", name)
    return (m.group(1), m.group(2)) if m else (name, "")


def plate_title(rec: dict[str, Any]) -> str:
    """The model (or engine) name a plate is filed under: the catalog name without its bracket."""
    return split_name(rec["name"])[0]


def hardware_lines(hw: str) -> list[str]:
    """'4× RTX PRO 6000 (96 GB)' -> ['4× RTX PRO 6000', '96 GB']."""
    if " / " in hw:
        return hw.split(" / ")
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", hw)
    return [m.group(1), m.group(2)] if m else [hw]


def hardware_html(hw: str) -> str:
    """The hardware of a plate as two tidy non-wrapping lines."""
    lines = hardware_lines(hw)
    # (the space between the spans is what separates the lines where the stylesheet is not applied)
    out = f"<span>{keep_case(esc(lines[0]))}</span>"
    out += "".join(f' <span class="dim">{keep_case(esc(extra))}</span>' for extra in lines[1:])
    return out


def hardware_short(hw: str) -> str:
    """'1–4× RTX 5090 (32 GB) / 1–2× PRO 6000' -> '1–4× RTX 5090': the machine in one breath."""
    return split_name(hardware_lines(hw)[0])[0]


def dim_bracket(text: str) -> str:
    """'590.x (610.43.02 tested)' -> the bracket set in the dim ink, like every aside of the manifest."""
    head, aside = split_name(text)
    return f'{esc(head)} <span class="dim">({esc(aside)})</span>' if aside else esc(text)


def linkify(text: str) -> str:
    """Escape `text` for HTML, turning a bare URL into a link named by its last path segment
    (a short name, so the link is kept on one line)."""
    out, pos = [], 0
    for m in re.finditer(r"https?://[^\s)]+", text):
        url = m.group(0).rstrip(".,;")
        name = url.rstrip("/").rsplit("/", 1)[-1]
        out.append(esc(text[pos:m.start()]))
        out.append(f'<a class="nw" href="{esc(url)}" target="_blank" rel="noopener">{esc(name)}</a>')
        pos = m.start() + len(url)
    out.append(esc(text[pos:]))
    return "".join(out)


def plate_label(rec: dict[str, Any]) -> str:
    """'GLM-5.3 · 8× RTX PRO 6000': names a plate unambiguously, since a model can have several."""
    tag = RECIPE_META.get(rec["id"], {}).get("nav_tag")
    suffix = f" ({tag})" if tag else ""
    return f"{plate_title(rec)} · {hardware_short(rec['hardware'])}{suffix}"


def page_title(rec: dict[str, Any]) -> str:
    """'GLM-5.3 on 8× RTX PRO 6000', 'NemoChonk-Flash-422B-A24B on 4× RTX PRO 6000 (EXL3)': a plate's
    name wherever it stands alone (a browser tab, a link preview, the name of its copy button)."""
    return plate_label(rec).replace(" · ", " on ", 1)


def plate_label_html(rec: dict[str, Any]) -> str:
    """plate_label() for a narrow place: the hardware moves to the next line in one piece, so no
    '6000' or '5090' is left alone on a line."""
    model, _, hardware = plate_label(rec).partition(" · ")
    return f'{esc(model)} · <span class="nw">{esc(hardware)}</span>'


def plate_stats(meta: dict[str, Any]) -> list[tuple[str, str | None]]:
    """The three figures of an index row. Every plate reports the same three, so the rows compare.
    A speed that the plate's documents do not publish is None: the row shows a dash, never a guess."""
    stats = meta["stats"]
    many = (f"{stats['many'][0]} streams", stats["many"][1]) if stats["many"] else ("Multi-stream", None)
    return [("1 stream", stats["one"]), many, ("Context", stats["context"])]


def decode_speed(meta: dict[str, Any]) -> float:
    """A plate's single-stream decode speed in tok/s, a range by its low end (0 when it is not
    published). It compares two configurations of one model; across models it says little, so it
    does not rank the index."""
    one = meta["stats"]["one"]
    return float(re.match(r"[\d.,]+", one).group(0).replace(",", "")) if one else 0.0


def index_order(recipes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The plates in the order of the index (INDEX_ORDER), whatever order the catalogs keep."""
    by_id = {rec["id"]: rec for rec in recipes}
    return [by_id[rid] for rid in INDEX_ORDER]


def full_width(plate: dict[str, Any]) -> str:
    """The text of a plate with its first row padded to the full width: the generator trims trailing
    blanks, and the frame is sized by its longest row (.ascii-frame in style.css)."""
    first, _, rest = plate["text"].partition("\n")
    return first.ljust(plate["cols"]) + "\n" + rest


def art_frame(plate: dict[str, Any], size: str) -> str:
    sparks = "".join(
        f'<i class="spark spark--{esc(s["k"])}" style="--c:{s["c"]};--r:{s["r"]};--d:{s["d"]}s">{esc(s["ch"])}</i>'
        for s in plate["sparks"]
    )
    # NB: the HTML parser drops one newline right after <pre>; emit one so row 0 stays row 0.
    return (
        f'<div class="ascii-frame ascii-frame--{size}" style="--cols:{plate["cols"]};--rows:{plate["rows"]}">'
        f'<pre class="ascii-art" style="background-image:url(data:image/png;base64,{plate["map"]})">\n'
        f'{html.escape(full_width(plate), quote=False)}</pre>'
        f'<div class="ascii-sparks">{sparks}</div></div>'
    )


def render_shell(
    title: str,
    desc: str,
    body: str,
    *,
    depth: int = 0,
    canonical: str = "https://thepiratelab.com/",
    page: str = "home",
    head: str = "",
    absolute: bool = False,
    linked_data: list[dict[str, Any]] | None = None,
) -> str:
    prefix = "/" if absolute else "../" * depth   # a page served at any depth (404.html) links from the root
    # On the home page a section is a fragment: "index.html#plates" would load the page again for a
    # reader who came in at "/" and leave them at the address the canonical link does not name.
    home = "" if page == "home" else f"{prefix}index.html"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(desc)}">
<meta name="theme-color" content="#070907">
<meta name="color-scheme" content="dark">
<link rel="canonical" href="{esc(canonical)}">
{head}<link rel="icon" href="{prefix}favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="{prefix}apple-touch-icon.png">
<meta property="og:site_name" content="The Pirate Lab">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="{'article' if page == 'recipe' else 'website'}">
<meta property="og:locale" content="en_US">
<meta property="og:url" content="{esc(canonical)}">
<meta property="og:image" content="https://thepiratelab.com/previews/hero_plate_preview.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{SOCIAL_IMAGE_ALT}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc(title)}">
<meta name="twitter:description" content="{esc(desc)}">
<meta name="twitter:image" content="https://thepiratelab.com/previews/hero_plate_preview.png">
<meta name="twitter:image:alt" content="{SOCIAL_IMAGE_ALT}">
<link rel="alternate" type="application/json" title="The Pirate Lab recipe catalog" href="{prefix}catalog.json">{json_ld(linked_data)}
{FONTS_HEAD}
<script>document.documentElement.classList.add("js");setTimeout(function(){{document.documentElement.classList.add("plates-ready")}},2600);</script>
<link rel="stylesheet" href="{asset(prefix, 'style.css')}">
</head>
<body class="page-{esc(page)}">
<a class="skip-link" href="#main">Skip to content</a>

<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="{home or '#main'}" aria-label="The Pirate Lab, home">
      {BRAND_GLYPH}
      <span class="brand-mark">The Pirate Lab</span>
    </a>
    <nav class="nav-links" aria-label="Primary">
      <a href="{home}#plates"{' aria-current="true"' if page == 'recipe' else ''}>Plates</a>
      <a href="{home}#architecture">Black Magic</a>
      <a href="https://github.com/kacper-daftcode" target="_blank" rel="noopener">GitHub</a>
      <a href="https://huggingface.co/thepiratelab" target="_blank" rel="noopener">Hugging Face</a>
    </nav>
  </div>
</header>

<main class="wrap" id="main">
{body}
</main>

<p class="visually-hidden" role="status" id="copy-status"></p>

<footer class="site-footer">
  <div class="footer-inner">
    <p class="footer-brand">The Pirate Lab <span>Edition 01</span></p>
    <nav class="footer-links" aria-label="Footer">
      <a href="https://github.com/kacper-daftcode" target="_blank" rel="noopener">GitHub</a>
      <a href="https://huggingface.co/thepiratelab" target="_blank" rel="noopener">Hugging Face</a>
      <a href="{prefix}catalog.json">catalog.json</a>
      {EMAIL_OFF}<a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a>{EMAIL_ON}
    </nav>
    <p class="footer-colophon">Set in Cormorant Garamond, Newsreader &amp; IBM Plex Mono. Plates drawn in ASCII.</p>
  </div>
</footer>

<script src="{asset(prefix, 'app.js')}" defer onerror="document.documentElement.classList.remove('js')"></script>
</body>
</html>
"""


SOCIAL_IMAGE_ALT = "The Pirate Lab: an ASCII lithograph of the Flying Dutchman, a three-masted ship under full sail on a night sea."
SITE_URL = "https://thepiratelab.com/"


def json_ld(blocks: list[dict[str, Any]] | None) -> str:
    """Structured data for the head of a page (schema.org), one script element per block."""
    return "".join(
        '\n<script type="application/ld+json">'
        + json.dumps({"@context": "https://schema.org", **block}, ensure_ascii=False).replace("</", "<\\/")
        + "</script>"
        for block in blocks or []
    )


EMAIL_OFF, EMAIL_ON = "<!--email_off-->", "<!--/email_off-->"
# What the e-mail obfuscation of the CDN in front of the site (Cloudflare) takes for an address in
# the text of a page: a word, an at sign and a dotted word. The tag of an image is one
# ('flying-dutchman@v1.5.0-glm53'); a row of the lithograph ('%@00') is not.
ADDRESS_LIKE = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")
# A comment, a script or a style sheet, or a tag (a '>' inside a quoted attribute does not end it)
MARKUP = re.compile(r"""<!--.*?-->|<(script|style)\b.*?</\1\s*>|<(?:[^>"']|"[^"]*"|'[^']*')*>""", re.S)


def shield_addresses(page: str) -> str:
    """Keep the CDN from rewriting what reads like an e-mail address in the text of a page.

    It replaces such text with '[email protected]' and adds a blocking script that puts it back: a
    reader without JavaScript, or an agent reading the markup, gets the placeholder in place of
    an image tag or a command. Between the two comments it rewrites nothing, and it removes them.
    Only the text of the body is marked: the CDN leaves the head and the attributes alone (a
    comment inside <title> would be text), and what a page already marks, its footer, stays as
    it is. Nothing is added to the text, so what the copy button takes is unchanged."""
    start = page.find("<body")
    if start < 0:
        return page
    out, pos, marked = [page[:start]], start, False

    def text(upto: int) -> str:
        run = page[pos:upto]
        return run if marked else ADDRESS_LIKE.sub(lambda a: EMAIL_OFF + a.group(0) + EMAIL_ON, run)

    for m in MARKUP.finditer(page, start):
        out.append(text(m.start()))
        if m.group(0) == EMAIL_OFF:
            marked = True
        elif m.group(0) == EMAIL_ON:
            marked = False
        out.append(m.group(0))
        pos = m.end()
    out.append(text(len(page)))
    return "".join(out)


def build_agent_prompt(rec: dict[str, Any]) -> str:
    """Build a crisp, self-contained, copy-paste prompt for coding agents."""
    if rec.get("engine"):  # a plate from catalog.local.json carries its own prompt
        return rec["agent_prompt"]
    hf_list = ", ".join(f"`{m['repo']}`" for m in rec["hf_models"])   # each repo is its own identifier
    docker = rec["docker"]
    checks = ", ".join(["free GPUs", *(["PCIe P2P"] if rec["host_requirements"].get("p2p_required") else []), "RAM"])
    if docker.get("ghcr_published", True):
        img_step = (
            f"2. Pull the pre-built image `{docker['ghcr_image']}` "
            f"(fallback: build `{docker['dockerfile']}`)."
        )
    else:  # `ghcr_published: false` in the catalog: the recipe is built on the host
        img_step = (
            f"2. Build `{docker['dockerfile']}` locally as `{docker['local_tag']}` "
            f"(this recipe has no pre-built image)."
        )
    return (
        f"Deploy {RECIPE_META[rec['id']].get('name', rec['name'])} on my {rec['hardware']} following the vLLM-Moet recipe "
        f"`{rec['recipe_doc']}` from https://github.com/kacper-daftcode/vLLM-Moet.\n"
        f"1. Clone or pull the latest vLLM-Moet repo and run `python3 tools/moet_preflight.py {rec['id']}` "
        f"to check {checks} and disk before downloading.\n"
        f"{img_step}\n"
        f"3. Download {hf_list} from Hugging Face.\n"
        f"4. Run any one-time preparation the recipe lists (an expert store, kernel tables), then launch "
        f"`{docker['launcher']}` with the recipe's verified flags and pass "
        f"`python3 tools/moet_verify.py {rec['id']} --url <server-url>`."
    )


# The hardware filter of the index: one entry per GPU type and never a number of cards, so that
# every plate is found the same way. A plate is listed under every type its hardware line names
# ("1–4× RTX 5090 (32 GB) / 1–2× PRO 6000" under two of them); hw_groups() reads that from the
# catalogs. (key, label of the filter, the words of a hardware line that name the type)
HW_FILTERS = [
    ("rtx-pro-6000", "RTX PRO 6000", "PRO 6000"),
    ("rtx-5090", "RTX 5090", "RTX 5090"),
    ("b300", "B300", "B300"),
    ("apple-silicon", "Apple Silicon", "Apple"),
]


def hw_groups(rec: dict[str, Any]) -> list[str]:
    """The filters a plate is listed under: every GPU type its hardware line names."""
    return [key for key, _, words in HW_FILTERS if words in rec["hardware"]]

UNPUBLISHED = "no published figure yet"   # what the dash of an index row stands for


PRINCIPLES = [
    (
        "Bare-Metal Kernels",
        "Hand-tuned compute &amp; memory paths",
        "Hardware-native kernels, custom memory layouts and low-overhead collectives that bypass generic "
        "compiler compromises &mdash; verified bit-exact against reference math.",
    ),
    (
        "Sub-Byte Weights &amp; KV Cache",
        "Trellis quantization &amp; long context",
        "4-bit trellis-coded KV caches (<code>trellis-kv</code>), sensitivity-mixed EXL3 weight packs and "
        "zero-stall multi-tier memory offload that push 512K&ndash;1M contexts onto local hardware.",
    ),
    (
        "Hybrid Execution &amp; Quality Gates",
        "Frontier models on real machines",
        "Accelerator + host-memory scheduling, power-of-two slab allocators and strict empirical gates &mdash; "
        "KL divergence, needle-in-a-haystack, math &amp; code evals &mdash; before any plate ships.",
    ),
    (
        "Agent-First Delivery",
        "One prompt: preflight, deploy, verify",
        "Every plate ships with a self-contained agent prompt, unified <code>thepiratelab/*</code> Hugging Face "
        "packs, automated hardware pre-flight checks and a post-deploy verification gate.",
    ),
]


def build_index(recipes: list[dict[str, Any]], plates: dict[str, Any]) -> str:
    """The home page. `recipes` arrive in index order (see index_order)."""
    n = len(recipes)
    ruler = "&#10;".join(widest_numerals(n))
    hw_ruler = "0" * LIMITS["hardware line"]   # as wide as a hardware line may be, in the reader's own typeface
    counts: dict[str, int] = {key: 0 for key, _, _ in HW_FILTERS}

    rows_html: list[str] = []
    for idx, rec in enumerate(recipes):
        rid = rec["id"]
        meta = RECIPE_META[rid]
        groups = hw_groups(rec)
        for key in groups:
            counts[key] += 1
        numeral = roman(idx + 1)
        title = plate_title(rec)
        prompt = build_agent_prompt(rec)
        stats_html = "".join(
            f'<div class="row-stat"><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' if v
            else f'<div class="row-stat"><dt>{esc(k)}</dt><dd class="row-stat-none">'
                 f'<span aria-hidden="true">&mdash;</span><span class="visually-hidden">{UNPUBLISHED}</span></dd></div>'
            for k, v in plate_stats(meta)
        )
        rows_html.append(f"""
      <li class="plate-row" data-hw="{esc(' '.join(groups))}">
        <span class="row-num" data-fit="{ruler}" aria-hidden="true">{numeral}</span>
        <div class="row-name">
          <h3 class="row-title"><a href="recipes/{esc(rid)}.html"><span class="visually-hidden">Plate {idx + 1}: </span>{esc(title)}</a></h3>
          <p class="row-sub">{esc(meta['subtitle'])}</p>
        </div>
        <p class="row-hw" data-fit="{hw_ruler}">{hardware_html(rec['hardware'])}</p>
        <dl class="row-stats">{stats_html}</dl>
        <div class="row-actions">
          <button type="button" class="copy-btn" data-copy-prompt="{esc(prompt)}">{icon('copy')}<span data-copy-label>Copy prompt</span><span class="visually-hidden"> for {esc(page_title(rec))}</span></button>
          <span class="row-arrow" aria-hidden="true">{icon('right')}</span>
        </div>
      </li>""")

    def filter_btn(key: str, label: str, count: int, on: bool = False) -> str:
        """The count is a number of plates, and says so to a screen reader: 'RTX PRO 6000, 13 plates'
        (read bare it would run into the model number)."""
        return (
            f'<button type="button" class="filter-btn{" is-active" if on else ""}" data-filter="{key}" aria-pressed="{"true" if on else "false"}">'
            f'{esc(label)}<span class="visually-hidden">, {count} plate{"" if count == 1 else "s"}</span> <sup aria-hidden="true">{count}</sup></button>'
        )

    # what a dash in a row means, said once where the rows end (only when a row has one)
    ledger_key = (
        f'\n    <p class="ledger-key"><span aria-hidden="true">&mdash;</span> {UNPUBLISHED}: the plate\'s documents give no such figure, and none is estimated</p>'
        if any(v is None for rec in recipes for _, v in plate_stats(RECIPE_META[rec["id"]])) else ""
    )

    filters_html = filter_btn("all", "All", n, on=True) + "".join(
        filter_btn(key, label, counts[key])
        for key, label, _ in HW_FILTERS
        if counts[key]
    )

    principles_html = "".join(
        f"""
      <li class="principle">
        <span class="principle-num">{i:02d}</span>
        <p class="principle-kicker">{kicker}</p>
        <h3>{head}</h3>
        <p>{typeset(whole_chips(text))}</p>
      </li>"""
        for i, (kicker, head, text) in enumerate(PRINCIPLES, start=1)
    )

    hero, hero_sm = plates["hero"], plates["hero_sm"]
    body = f"""
  <section class="monograph-plate hero-plate" aria-labelledby="hero-title">
    <header class="plate-head">
      <div class="plate-title-group">
        <p class="plate-kicker">Silicon Monograph <span aria-hidden="true">&middot;</span> Plate 00</p>
        <h1 class="plate-title" id="hero-title">The Pirate Lab</h1>
        <p class="plate-binomial" lang="la">Navis nigra.</p>
      </div>
      <p class="plate-coords">52&deg;13&prime;N &middot; 21&deg;00&prime;E<br>Inference Field Study<br>{n} Plates &middot; Agent-Ready</p>
    </header>

    <div class="ascii-stage" role="img" aria-label="ASCII lithograph of the Flying Dutchman: a three-masted ship under full sail on a night sea, lanterns lit.">
      {art_frame(hero, "lg")}
      {art_frame(hero_sm, "sm")}
    </div>

    <div class="plate-caption">
      <p class="plate-lead">Bare-metal inference recipes for frontier models on your own silicon. Pick a plate, copy one prompt&nbsp;&mdash; your coding agent preflights, deploys and verifies the stack.</p>
      <nav class="plate-links" aria-label="Start here">
        <a class="link-cta" href="#plates">Index of plates {icon('down')}</a>
        <a href="https://huggingface.co/thepiratelab" target="_blank" rel="noopener">Hugging Face {icon('out')}</a>
        <a href="catalog.json">catalog.json {icon('out')}</a>
      </nav>
    </div>

    <footer class="plate-colophon">
      <span>Flying Dutchman</span>
      <span>The Pirate Lab Archive</span>
      <span>Edition 01</span>
    </footer>
  </section>

  <section class="section" id="plates" aria-labelledby="plates-title">
    <header class="section-head">
      <div>
        <p class="section-kicker">Index of Plates <span aria-hidden="true">&middot;</span> I&ndash;{roman(n)} <span aria-hidden="true">&middot;</span> <span class="nw">best first</span></p>
        <h2 class="section-title" id="plates-title">Field Recipes</h2>
      </div>
      <p class="section-note">Every plate is a measured, reproducible stack. Copy its prompt into Cursor, Claude Code or Codex and point the agent at your machine.</p>
    </header>

    <div class="filter-row">
      <div class="filters" role="group" aria-label="Filter plates by hardware">
        {filters_html}
      </div>
      <p class="filter-count" id="visible-count" aria-live="polite">{n} plates</p>
    </div>

    <ol class="plate-ledger" role="list" aria-label="Recipe plates">{"".join(rows_html)}
    </ol>{ledger_key}
  </section>

  <section class="section" id="architecture" aria-labelledby="magic-title">
    <header class="section-head">
      <div>
        <p class="section-kicker">Method</p>
        <h2 class="section-title" id="magic-title">Black Magic</h2>
      </div>
      <p class="section-note">What happens below the waterline of every plate in the archive.</p>
    </header>

    <ol class="principles">{principles_html}
    </ol>

    <ul class="resources" aria-label="Resources">
      <li><a href="https://huggingface.co/thepiratelab" target="_blank" rel="noopener"><span>Hugging Face</span><em>thepiratelab packs</em>{icon('out')}</a></li>
      <li><a href="https://github.com/kacper-daftcode" target="_blank" rel="noopener"><span>GitHub</span><em>open-source engines</em>{icon('out')}</a></li>
      <li><a href="https://github.com/kacper-daftcode/trellis-kv" target="_blank" rel="noopener"><span>trellis-kv</span><em>4-bit KV cache spec</em>{icon('out')}</a></li>
      <li><a href="catalog.json"><span>catalog.json</span><em>machine-readable feed</em>{icon('out')}</a></li>
    </ul>
  </section>
"""
    return render_shell(
        "The Pirate Lab — Silicon Monograph & Agent Recipes",
        "Bare-metal inference recipes for frontier models — hand-tuned kernels, sub-byte quantization, and one-prompt deployment for AI coding agents.",
        body,
        depth=0,
        canonical="https://thepiratelab.com/",
        page="home",
        linked_data=[
            {"@type": "WebSite", "name": "The Pirate Lab", "url": SITE_URL,
             "description": "Bare-metal inference recipes for frontier models, deployed by coding agents."},
            {"@type": "Organization", "name": "The Pirate Lab", "url": SITE_URL,
             "logo": f"{SITE_URL}favicon.svg",
             "sameAs": ["https://github.com/kacper-daftcode", "https://huggingface.co/thepiratelab"]},
            {"@type": "ItemList", "name": "Index of plates", "numberOfItems": n,
             "itemListElement": [
                 {"@type": "ListItem", "position": i, "name": page_title(rec),
                  "url": rec.get("blog_url") or f"{SITE_URL}recipes/{rec['id']}"}
                 for i, rec in enumerate(recipes, start=1)]},
        ],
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
    numeral = roman(idx + 1)
    prompt = build_agent_prompt(rec)
    engine = rec.get("engine")  # set on plates from catalog.local.json; None for a vLLM-Moet recipe
    repo_base = f"{rec.get('repo_url', MOET_REPO)}/blob/main"
    prefix = "../" * depth
    title = plate_title(rec)

    hb_html = "".join(
        f"""
      <div class="hb-metric">
        <dt class="hb-label">{esc(lbl)}</dt>
        <dd class="hb-value">{esc(val)}</dd>
        <dd class="hb-sub">{no_break(sub)}</dd>
      </div>"""
        for lbl, val, sub in meta["hb_metrics"]
    )

    notes_html = "\n".join(f"<li>{typeset(whole_chips(n))}</li>" for n in meta["notes"])
    hf_html = "".join(
        f'<span class="spec-item"><a href="https://huggingface.co/{esc(m["repo"])}" target="_blank" rel="noopener">{soft_breaks(esc(m["repo"]))}</a>'
        f' <span class="dim nw">({esc(m.get("size") or str(m["size_gb"]) + " GB")})</span></span>\n'
        for m in rec["hf_models"]
    )
    req = rec["host_requirements"]

    # What differs between a vLLM-Moet recipe (a container) and an engine built on the host:
    # the two commands under the prompt, the names of the source documents, the manifest.
    if engine:
        inst = rec["install"]
        checks = [(k, cmd) for k, cmd in inst["checks"]]
        # an engine's plate names its own source documents: (label, path in the repo or full address)
        docs = [(esc(label), target) for label, target in rec["documents"]]
        profiles = req["profiles"]

        def per_profile(value: Any) -> str:
            """One line per profile of the model (a checkpoint, or a way to load it); a profile is
            named in the dim ink only when the plate has more than one to tell apart."""
            lines = []
            shared = len({tuple(value(p)) for p in profiles}) == 1   # one pack, two ways to load it: said once
            for p in (profiles[:1] if shared else profiles):
                aside = "&nbsp;&middot; ".join(glue(esc(part)) for part in ([p["label"]] if len(profiles) > 1 and not shared else []) + value(p)[1:])
                lines.append('<span class="spec-item">' + value(p)[0] + (f' <span class="dim">({aside})</span>' if aside else "") + "</span>")
            return "\n".join(lines)   # (the line feed separates the entries where the stylesheet is not applied)

        # the engine and the checkpoint it runs are licensed apart
        if rec["weights_license"] == rec["license"]:
            licence = f'{esc(rec["license"])} <span class="dim">(engine and weights)</span>'
        else:
            licence = (f'{esc(rec["license"])} <span class="dim">(engine)</span><br>'
                       f'{esc(rec["weights_license"])} <span class="dim">(weights)</span>')
        manifest = [
            ("Hardware", hardware_cell(rec["hardware"])),
            ("Engine", f'<a href="{esc(rec["release_url"])}" target="_blank" rel="noopener">{esc(engine)} {esc(rec["engine_version"])}</a>'
                       f' <span class="dim">(build from <code>{esc(inst["branch"])}</code>)</span>'),
            ("Install", f'<code>{keep_flags(esc(inst["command"]))}</code>'),
            ("Pull", per_profile(lambda p: [f'<code>{keep_flags(esc(p["pull"]))}</code>'])),
            ("Hugging Face", hf_html),
            ("Memory", per_profile(lambda p: [glue(esc(p["mac_ram"])), f'{p["active_ram"]} active'])),
            ("Free disk", per_profile(lambda p: [glue(esc(p["disk"]))])),
            ("System", glue(f'{esc(inst["os"])} · {esc(inst["toolchain"])}')),
            ("Licence", licence),
            ("Measured in", glue(esc(rec["headline"]["measured_in"]))),
        ]
    else:
        p2p_txt = "Required" if req.get("p2p_required") else "Not required (single GPU)"
        if req.get("rtx_p2p_note"):
            p2p_txt += f" · {req['rtx_p2p_note']}"
        checks = [
            ("Pre-flight", f"python3 tools/moet_preflight.py {rid}"),
            ("Verify", f"python3 tools/moet_verify.py {rid} --url <server-url>"),
        ]
        docs = [("Agent runbook", rec["recipe_doc"]), ("Technical reference", rec["reference_doc"]),
                ("Benchmark record", rec["latest_benchmark"])]
        if rec["reference_doc"] == rec["latest_benchmark"]:  # one document, so one link
            docs[1:] = [("Reference &amp; benchmarks", rec["reference_doc"])]
        docker = rec["docker"]
        if docker.get("ghcr_published", True):
            image_row = ("GHCR image", f'<code>{soft_breaks(esc(docker["ghcr_image"]))}</code>')
        else:  # no pre-built image: the tag the Dockerfile is built as, not one that cannot be pulled
            image_row = ("Image", f'<code>{soft_breaks(esc(docker["local_tag"]))}</code> <span class="dim">(built&nbsp;locally)</span>')
        manifest = [
            ("Hardware", hardware_cell(rec["hardware"])),
            image_row,
            ("Dockerfile", f'<a href="{repo_base}/{esc(docker["dockerfile"])}" target="_blank" rel="noopener">{soft_breaks(esc(docker["dockerfile"]))}</a>'),
            ("Launcher", f'<a href="{repo_base}/{esc(docker["launcher"])}" target="_blank" rel="noopener">{soft_breaks(esc(docker["launcher"]))}</a>'),
            ("Hugging Face", hf_html),
            ("Host RAM", f'{esc(req["min_ram_gb"])} GB' if req["min_ram_gb"] == req["recommended_ram_gb"]
                         else f'{esc(req["min_ram_gb"])} GB min &middot; {esc(req["recommended_ram_gb"])} GB recommended'),
            ("Free disk", f'&ge; {esc(req["disk_gb"])} GB'),
            ("PCIe P2P", linkify(p2p_txt)),
            ("Driver", dim_bracket(req.get("driver_min", "590.x+"))),
        ]
        if req.get("rebar_recommended"):
            manifest.append(("Resizable BAR", long_tokens(esc(req["rebar_recommended"]))))
    if req.get("extra"):  # what else the host must have, or do: a CPU tier, an interconnect, a daemon's habits
        manifest.append(("Host notes", glue(esc(req["extra"]))))
    checks_html = "\n        ".join(f"<span><b>{esc(k)}</b> <code>{keep_flags(esc(cmd))}</code></span>" for k, cmd in checks)

    def doc_href(target: str) -> str:
        """A source document is a path in the plate's repo, or a full address (a model card)."""
        return esc(target) if re.match(r"https?://", target) else f"{repo_base}/{esc(target)}"

    docs_html = "\n      ".join(
        f'<a href="{doc_href(target)}" target="_blank" rel="noopener">{label} {icon("out")}</a>' for label, target in docs
    )
    manifest_html = "\n        ".join(f'<tr><th scope="row">{k}</th><td>{v}</td></tr>' for k, v in manifest)

    topo_art = plates["topologies"][meta["topology"]]
    def hardware_line(line: str) -> str:
        """'Apple M5 Max (128 GB unified memory)': where the head is too narrow for the whole line, the
        bracket moves to the next one in one piece instead of leaving its last word alone on it."""
        head, aside = split_name(line)
        return keep_case(f'{esc(head)} <span class="nw">({esc(aside)})</span>' if aside else esc(line))

    coords_html = "<br>".join([*(hardware_line(line) for line in rec["hardware"].split(" / ")),
                               *(esc(line) for line in meta["coords"].split("\n"))])

    prev_rec = recipes[idx - 1] if idx > 0 else None
    next_rec = recipes[idx + 1] if idx + 1 < len(recipes) else None
    nav_left = (
        f'<a href="{prefix}recipes/{esc(prev_rec["id"])}.html" rel="prev">{icon("left")}<span><small><span class="visually-hidden">Previous: plate {idx}, </span><span aria-hidden="true">Plate {roman(idx)}</span></small><span>{plate_label_html(prev_rec)}</span></span></a>'
        if prev_rec
        else f'<a href="{prefix}index.html#plates">{icon("left")}<span><small>Index</small>All plates</span></a>'
    )
    nav_right = (
        f'<a href="{prefix}recipes/{esc(next_rec["id"])}.html" rel="next"><span><small><span class="visually-hidden">Next: plate {idx + 2}, </span><span aria-hidden="true">Plate {roman(idx + 2)}</span></small><span>{plate_label_html(next_rec)}</span></span>{icon("right")}</a>'
        if next_rec
        else f'<a href="{prefix}index.html#plates"><span><small>Index</small>Back to the archive</span>{icon("right")}</a>'
    )

    body = f"""
  <nav class="crumb" aria-label="Breadcrumb">
    <a href="{prefix}index.html">The Pirate Lab</a><span aria-hidden="true">/</span><a href="{prefix}index.html#plates">Plates</a><span aria-hidden="true">/</span><span aria-current="page"><span aria-hidden="true">Plate {numeral}</span><span class="visually-hidden">Plate {idx + 1}</span></span>
  </nav>

  <section class="monograph-plate recipe-plate" aria-labelledby="plate-title">
    <header class="plate-head">
      <div class="plate-title-group">
        <p class="plate-kicker">Recipe Monograph <span aria-hidden="true">&middot;</span> Plate {numeral}</p>
        <h1 class="plate-title" id="plate-title">{esc(title)}</h1>
        <p class="plate-binomial">{esc(meta['subtitle'])}</p>
      </div>
      <p class="plate-coords">{coords_html}</p>
    </header>

    <dl class="herobox-metrics">{hb_html}
    </dl>

    <div class="prompt-folio">
      <div class="prompt-head">
        <div class="prompt-title"><h2>Agent deployment prompt</h2><p>Paste into Cursor, Claude Code or Codex</p></div>
        <button type="button" class="copy-btn copy-btn--solid" data-copy-prompt="1" data-copy-target="agent-prompt-text">{icon('copy')}<span data-copy-label>Copy prompt</span></button>
      </div>
      <pre class="prompt-body" id="agent-prompt-text">{keep_flags(url_breaks(esc(prompt)))}</pre>
      <div class="prompt-foot">
        {checks_html}
      </div>
    </div>

    <p class="quality-gate"><span>Quality gate</span>{no_break_figures(quality_gate(rec))}</p>

    <nav class="plate-links" aria-label="Source documents">
      {docs_html}
    </nav>

    <footer class="plate-colophon">
      <span>{esc(rec['arch'].upper())}</span>
      <span>The Pirate Lab Archive</span>
      <span>Plate {numeral}</span>
    </footer>
  </section>

  <div class="detail-grid">
    <article class="ledger-box">
      <h2>What makes this plate fast</h2>
      <ul class="notes-list" role="list">
        {notes_html}
      </ul>
      <figure class="specimen">
        <pre class="topo-art" role="img" aria-label="{esc(TOPOLOGY_ALT[meta['topology']])}"><span class="topo-block">{topo_art}</span></pre>
        <figcaption>Fig. {numeral} &mdash; hardware topology specimen</figcaption>
      </figure>
    </article>

    <aside class="ledger-box" aria-labelledby="manifest-title">
      <h2 id="manifest-title">Artifact &amp; host manifest</h2>
      <table class="spec-table" aria-labelledby="manifest-title">
        {manifest_html}
      </table>
    </aside>
  </div>

  <nav class="plate-nav" aria-label="Plate pagination">
    {nav_left}
    {nav_right}
  </nav>
"""
    return render_shell(
        f"{page_title(rec)}{f' with {engine}' if engine else ''} — The Pirate Lab",
        summary(rec),
        body,
        depth=depth,
        canonical=rec.get("blog_url") or f"https://thepiratelab.com/recipes/{rid}",
        page="recipe",
        linked_data=[{
            "@type": "BreadcrumbList",
            "itemListElement": [
                {"@type": "ListItem", "position": 1, "name": "The Pirate Lab", "item": SITE_URL},
                {"@type": "ListItem", "position": 2, "name": "Plates", "item": f"{SITE_URL}#plates"},
                {"@type": "ListItem", "position": 3, "name": page_title(rec),
                 "item": rec.get("blog_url") or f"{SITE_URL}recipes/{rid}"},
            ],
        }],
    )


# Plates that left the index but whose address was public. The old pages stay as signposts: they
# send the reader on at once (a script in the head: a meta refresh waits for the page and its fonts
# to load, and carries a reader without JavaScript to an index that cannot be filtered for them)
# and, for that reader, name the plates that took over. A signpost is build output like any plate
# page, so remove_stale_pages() leaves it alone and tools/audit_layout.py loads it with the script
# taken out.
#   title     the name the plate was filed under
#   why       one sentence for the reader who followed an old link
#   to        where the page sends the reader, relative to the site root
#   plates    the plates that replace it, by id
REDIRECTS: dict[str, dict[str, Any]] = {
    "heavymetal-m5max": {
        "title": "HeavyMetal",
        "why": "HeavyMetal is an engine, and a plate is one model on one machine: its models now have a plate each.",
        "to": "index.html?hw=apple-silicon#plates",
        "plates": ["nemochonk-nano-m5max", "qwen4-35b-hmq-m5max", "dory2-4b-hmq-m5max", "edge0-8b-hmq-m5max"],
    },
}


def signpost_target(move: dict[str, Any]) -> str:
    """The page a signpost sends the reader to, without its query and fragment."""
    return move["to"].split("#")[0].split("?")[0]


def signpost_canonical(move: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str:
    """The canonical address of the page a signpost points at: the home page, or a plate's own."""
    target = signpost_target(move)
    if target == "index.html":
        return SITE_URL
    rid = target[len("recipes/"):-len(".html")]
    return by_id[rid].get("blog_url") or f"{SITE_URL}recipes/{rid}"


def build_moved_page(old_id: str, recipes: list[dict[str, Any]], *, depth: int = 1) -> str:
    """The signpost left at the address of a plate that was split or renamed (see REDIRECTS)."""
    move = REDIRECTS[old_id]
    prefix = "../" * depth
    by_id = {rec["id"]: rec for rec in recipes}
    numeral = {rec["id"]: roman(i + 1) for i, rec in enumerate(recipes)}
    n = len(move["plates"])
    moved = "This plate now lives at a new address" if n == 1 else f"This plate is now {n} plates"
    cta = "Open them in the index" if n > 1 else ("Open it in the index" if signpost_target(move) == "index.html" else "Open the plate")
    links = "\n      ".join(
        f'<a href="{prefix}recipes/{esc(rid)}.html"><span>Plate {numeral[rid]} &middot; {plate_label_html(by_id[rid])}</span> {icon("right")}</a>'
        for rid in move["plates"]
    )
    body = f"""
  <nav class="crumb" aria-label="Breadcrumb">
    <a href="{prefix}index.html">The Pirate Lab</a><span aria-hidden="true">/</span><a href="{prefix}index.html#plates">Plates</a><span aria-hidden="true">/</span><span aria-current="page">Moved</span>
  </nav>

  <section class="monograph-plate recipe-plate moved-plate" aria-labelledby="plate-title">
    <header class="plate-head">
      <div class="plate-title-group">
        <p class="plate-kicker">Recipe Monograph <span aria-hidden="true">&middot;</span> Moved</p>
        <h1 class="plate-title" id="plate-title">{esc(move["title"])}</h1>
        <p class="plate-binomial">{moved}</p>
      </div>
    </header>

    <div class="plate-caption">
      <p class="plate-lead">{esc(move["why"])}</p>
    </div>

    <nav class="plate-links moved-links" aria-label="Where this plate went">
      {links}
      <a class="link-cta" href="{prefix}{esc(move["to"])}">{cta} {icon("right")}</a>
    </nav>

    <footer class="plate-colophon">
      <span>Signpost</span>
      <span>The Pirate Lab Archive</span>
      <span>Moved</span>
    </footer>
  </section>
"""
    return render_shell(
        f"{move['title']} has moved — The Pirate Lab",
        move["why"],
        body,
        depth=depth,
        canonical=signpost_canonical(move, by_id),
        page="signpost",
        # (no "noindex": with the canonical link it would tell a crawler two different things)
        head=f'<script>location.replace({json.dumps(prefix + move["to"]).replace("<", "\\u003c")})</script>\n',
    )


def build_not_found() -> str:
    """404.html: what GitHub Pages serves for any address that holds no page."""
    body = f"""
  <section class="monograph-plate recipe-plate moved-plate" aria-labelledby="plate-title">
    <header class="plate-head">
      <div class="plate-title-group">
        <p class="plate-kicker">Silicon Monograph <span aria-hidden="true">&middot;</span> 404</p>
        <h1 class="plate-title" id="plate-title">Off the chart</h1>
        <p class="plate-binomial" lang="la">Terra incognita.</p>
      </div>
    </header>

    <div class="plate-caption">
      <p class="plate-lead">No plate is filed at this address. It may have been renumbered or retired; the index lists every plate in the archive.</p>
    </div>

    <nav class="plate-links moved-links" aria-label="Ways back">
      <a class="link-cta" href="/index.html#plates">Index of plates {icon('right')}</a>
      <a href="/index.html">The Pirate Lab {icon('right')}</a>
    </nav>

    <footer class="plate-colophon">
      <span>Uncharted</span>
      <span>The Pirate Lab Archive</span>
      <span>404</span>
    </footer>
  </section>
"""
    return render_shell(
        "Page not found — The Pirate Lab",
        "No plate is filed at this address. The index lists every plate in the archive.",
        body,
        page="signpost",
        head='<meta name="robots" content="noindex">\n',
        absolute=True,
    )


def build_recipes_index() -> str:
    """recipes/index.html: the address left when a plate's id is trimmed from its URL. It is the index."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Index of plates — The Pirate Lab</title>
<link rel="canonical" href="https://thepiratelab.com/">
<meta http-equiv="refresh" content="0; url=../index.html#plates">
<meta name="color-scheme" content="dark">
<style>html{{background:#070907;color:#c9c2b1;font:16px/1.6 Georgia,serif}}body{{margin:15vh auto;max-width:32em;padding:0 16px}}a{{color:#ece6d8}}</style>
</head>
<body>
<p>The plates are listed in the <a href="../index.html#plates">index of plates</a>.</p>
</body>
</html>
"""


def build_sitemap(recipes: list[dict[str, Any]]) -> str:
    """sitemap.xml: the home page and every plate, at the address each declares canonical."""
    urls = ["https://thepiratelab.com/"] + [rec.get("blog_url") or f"https://thepiratelab.com/recipes/{rec['id']}" for rec in recipes]
    body = "".join(f"  <url><loc>{esc(url)}</loc></url>\n" for url in urls)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{body}</urlset>\n'


def build_llms_txt(recipes: list[dict[str, Any]]) -> str:
    """llms.txt: the site in plain text for the agents it is written for (llmstxt.org)."""
    lines = [
        "# The Pirate Lab",
        "",
        "> Bare-metal inference recipes for frontier models on your own silicon. Every plate is one model on one "
        "machine: a measured, reproducible stack with a self-contained prompt that a coding agent can follow to "
        "preflight, deploy and verify it.",
        "",
        "## Plates",
        "",
    ]
    for i, rec in enumerate(recipes, start=1):
        url = rec.get("blog_url") or f"{SITE_URL}recipes/{rec['id']}"
        lines.append(f"- [Plate {roman(i)}: {page_title(rec)}]({url}): {summary(rec)}")
    lines += [
        "",
        "## Machine-readable",
        "",
        f"- [catalog.json]({SITE_URL}catalog.json): every recipe with its hardware, images, checkpoints, host requirements and documents",
        f"- [sitemap.xml]({SITE_URL}sitemap.xml)",
        "",
    ]
    return "\n".join(lines)


ROBOTS_TXT = "User-agent: *\nAllow: /\n\nSitemap: https://thepiratelab.com/sitemap.xml\n"


def build_social_card(plates: dict[str, Any]) -> str:
    """1200x630 source page for the Open Graph image (previews/hero_plate_preview.png).

    Not linked from the site; screenshot it at 1200x630 after a design change.
    """
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="robots" content="noindex">
<title>The Pirate Lab — social card source</title>
{FONTS_HEAD}
<link rel="stylesheet" href="{asset('../', 'style.css')}">
<style>
  html, body {{ width: 1200px; height: 630px; overflow: hidden; background: #070907; }}
  .og-card {{
    position: absolute; inset: 0; border: 0; border-radius: 0;
    /* no paper grain here: it only bloats the PNG */
    background: radial-gradient(ellipse 78% 60% at 50% 46%, #131813 0%, #0c0f0c 62%, #090b09 100%);
    padding: 50px 64px 36px;
    display: grid; grid-template-columns: 380px minmax(0, 1fr); grid-template-rows: minmax(0, 1fr) auto;
    column-gap: 20px;
  }}
  .og-card::after {{ inset: 20px; }}
  .og-copy {{ align-self: center; }}
  .og-card .plate-kicker {{ margin-bottom: 20px; font-size: 13px; }}
  .og-card .plate-title {{ font-size: 88px; line-height: 0.92; letter-spacing: 0.04em; }}
  .og-card .plate-binomial {{ margin-top: 18px; font-size: 34px; }}
  .og-lead {{ margin: 22px 0 0; max-width: 350px; font-size: 21px; line-height: 1.45; color: var(--ink-2); }}
  .og-card .ascii-stage {{ align-self: center; margin: 0; }}
  .og-card .ascii-frame--lg {{ --art-max: 4.86px; display: block; }}
  .og-card .ascii-frame--sm {{ display: none; }}
  .og-card .plate-colophon {{ grid-column: 1 / -1; margin-top: 0; font-size: 12px; }}
</style>
</head>
<body>
<main class="monograph-plate og-card">
  <div class="og-copy">
    <p class="plate-kicker">Silicon Monograph &middot; Plate 00</p>
    <h1 class="plate-title">The<br>Pirate<br>Lab</h1>
    <p class="plate-binomial" lang="la">Navis nigra.</p>
    <p class="og-lead">Bare-metal inference recipes for frontier models, deployed by your coding agent.</p>
  </div>
  <div class="ascii-stage">{art_frame(plates["hero"], "lg")}</div>
  <footer class="plate-colophon">
    <span>Flying Dutchman</span>
    <span>thepiratelab.com</span>
    <span>Edition 01</span>
  </footer>
</main>
</body>
</html>
"""


# --- House style ---------------------------------------------------------------------------------
# Character budgets, set by the layout: each is what still fits its cell at the narrowest width
# where that cell is meant to sit on one line (the note and the summary budgets are editorial).
LIMITS = {
    "subtitle": 44,
    "coords line": 30,
    "index figure": 13,
    "hardware line": 21,
    "metric label": 13,
    "metric value": 13,
    "metric annotation": 26,
    "note": 500,
    "quality gate": 150,
    "measured in": 230,
}
SUMMARY_RANGE = (90, 170)  # one sentence that survives a search result and a link preview
NOTE_COUNT = 4
NOTE_CODE_CHIPS = 8        # a note with more <code> than this is a changelog, not an explanation

# What public copy never says, wherever it sits.
BANNED = [
    (re.compile(r"(?<![\w.])-?c?r\d+[a-z]?\b"), "an internal build revision (-r43, r18, cr7)"),
    (re.compile(r"\b(?:xids?|nvrm)\b", re.IGNORECASE), "driver-log bookkeeping (Xid, NVRM)"),
    (re.compile(r"\bC=\d"), "lab shorthand for concurrency (write '1 stream', '8 streams')"),
]
# Bench nicknames and clipped words: a note may name a benchmark, a figure or a label may not.
SHORTHAND = re.compile(r"\b(?:BRRR|NIAH|OOC|PF|CB|pk|isol|stk|agg|soak)\b")
THROUGHPUT = re.compile(r"[\d.,]+(?:–[\d.,]+)? tok/s")   # '859 tok/s', '251–291 tok/s' (en dash)
CONTEXT = re.compile(r"\d+(?:\.\d+)?[KM]")               # '512K', '1M'


def no_break(text: str) -> str:
    """Escape a figure's annotation for HTML so that it may wrap in a narrow cell, but not between a
    number and what it counts ('1.22M pool', '687 at 4'), and not inside a range or a compound
    ('449–541', '4-bit'): a word joiner follows their dash."""
    text = re.sub(r"(\d[KMB×%]?) (?=[A-Za-zµ])", r"\1&nbsp;", esc(text))
    text = re.sub(r" (·|–) ", r"&nbsp;\1 ", text)   # a separator ends a line, it does not start one
    return re.sub(r"(?<=\w)([-–])(?=\w)", r"\1&#8288;", text)


def no_break_figures(text: str) -> str:
    """The same for a line of prose (the quality gate): only a dash that touches a digit is glued
    ('K=1–4', '4-bit', 'top-1', 'MATH-500'), so long word compounds can still break."""
    return re.sub(r"(?<=\w)([-–])(?=\d)|(?<=\d)([-–])(?=\w)", lambda m: m.group(0) + "&#8288;", esc(text))


KEEP_CASE = re.compile(r"\b(?:[KMGT]iB|PCIe|HBM3e|NVMe|GbE)\b")
FLAG = re.compile(r"(?<![\w-])(--?[A-Za-z][\w.=-]*)")
UNITS = r"(?:[KMGT]iB|[KMGT]B|B|tok/s|steps/s|bpw|ms|µs|us|s|W|dB|px|GPUs?|cards?|streams?|layers|tokens|loops?|slots|experts)"


def keep_case(escaped: str) -> str:
    """'275 GiB HBM3e' inside an upper-cased label: the units keep the case that gives them meaning
    ('GIB' is not a unit, 'PCIE' not a bus)."""
    return KEEP_CASE.sub(lambda m: f'<span class="tt-none">{m.group(0)}</span>', escaped)


def keep_flags(escaped: str) -> str:
    """A command-line flag moves to the next line in one piece ('-std=metal4.1', '--test'): broken
    after its hyphen it reads as a dangling dash. Nothing is added to the text, so what the copy
    button takes is unchanged; a very long flag may still break on a phone."""
    return FLAG.sub(lambda m: f'<span class="nw">{m.group(1)}</span>' if len(m.group(1)) <= 24 else m.group(1), escaped)


def soft_breaks(escaped: str) -> str:
    """A path, an image tag or a repository name may break after a slash or a colon (browsers offer
    no break there by themselves, and cut such a string inside a word)."""
    return re.sub(r"(?<=[/:])(?=[^/\s])", "<wbr>", escaped)


def url_breaks(escaped: str) -> str:
    """A URL may break after a slash of its path ('http://localhost:8080/v1/chat/' + 'completions'):
    a browser offers no break there, and cuts a URL without a hyphen inside a word on a phone.
    Nothing is added to the text, so what the copy button takes is unchanged."""
    return re.sub(r"(https?://[^\s/`]+/)([^\s`]+)", lambda m: m.group(1) + "<wbr>" + m.group(2).replace("/", "/<wbr>"), escaped)


def long_tokens(escaped: str) -> str:
    """An identifier too long for a narrow manifest cell ('RmEnableLargePageSizeSysmemDefault=1')
    moves to the next line in one piece where it fits there, and breaks at a capital, not before
    its last character, where it does not."""
    return re.sub(r"\S{25,}", lambda m: '<span class="ib">' + re.sub(r"(?<=[a-z])(?=[A-Z])", "<wbr>", m.group(0)) + "</span>", escaped)


def glue(escaped: str) -> str:
    """Plain text of a manifest cell: a number stays with its unit, a comparison with its number, a
    range and a short bracket in one piece ('128 GB', '≥ 3.24', '1–2×', '(Metal 4.1)')."""
    text = re.sub(r"(\d[KMB×%+]?) (?=[A-Za-zµ])", r"\1&nbsp;", escaped)
    text = re.sub(r"([≥≤]) (?=\d)", r"\1&nbsp;", text)
    text = re.sub(r"(?<![\w./-])(\d[\d.,]*[KMB×%]?)([-–])(?=\d)", r"\1\2&#8288;", text)   # not inside 'Dory2.0-4B-HMQ'
    text = re.sub(r" (·) ", r"&nbsp;\1 ", text)   # a separator ends a line, it does not start one
    return re.sub(r"\(([^()<>]{1,16})\)", lambda m: "(" + m.group(1).replace(" ", "&nbsp;") + ")", text)


def hardware_cell(hw: str) -> str:
    """The hardware of a plate in its manifest: where a line names alternatives ('… / 1–2× PRO 6000'),
    each of them moves to the next line in one piece."""
    if " / " in hw:
        return " / ".join(f'<span class="nw">{glue(esc(part))}</span>' for part in hw.split(" / "))
    head, aside = split_name(hw)   # 'Apple M5 Max (128 GB unified memory)': the bracket stays whole, as in the head of the plate
    return f'{glue(esc(head))} <span class="ib">({glue(esc(aside))})</span>' if aside else glue(esc(hw))


def typeset(markup: str) -> str:
    """Inline HTML of a note or a principle: a number stays with its unit, a dash with the word
    before it, and a hyphen or dash that touches a figure does not end a line ('5-bit', '8K–9K'),
    outside the tags and outside <code>."""
    out: list[str] = []
    in_code = False
    for part in re.split(r"(<[^>]+>)", markup):
        if part.startswith("<"):
            in_code = part.startswith("<code") or (in_code and not part.startswith("</code"))
        elif not in_code:
            part = re.sub(rf"(\d[KMB×%]?) (?={UNITS}\b)", r"\1&nbsp;", part)
            part = re.sub(r" (&mdash;|—|&ndash;|–) ", r"&nbsp;\1 ", part)
            part = re.sub(r"(?<=\w)(-|–|&ndash;)(?=\d)|(?<=\d)(-|–|&ndash;)(?=\w)", lambda m: m.group(0) + "&#8288;", part)
        out.append(part)
    return "".join(out)


def whole_chips(markup: str) -> str:
    """A <code> span moves to the next line as one piece: a short one never breaks, a long one
    (a repo path that may not fit a phone) at least not at its spaces."""

    def chip(m: re.Match[str]) -> str:
        inner = m.group(1)
        if len(plain(inner)) <= 24:
            return f'<code class="nw">{inner}</code>'
        return "<code>" + inner.replace(" ", "&nbsp;") + "</code>"

    return re.sub(r"<code>(.*?)</code>", chip, markup)


def plain(markup: str) -> str:
    """The text a reader sees in a string of inline HTML."""
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def quality_gate(rec: dict[str, Any]) -> str:
    return RECIPE_META[rec["id"]].get("quality_gate") or rec["headline"]["quality_gate"]


def summary(rec: dict[str, Any]) -> str:
    return RECIPE_META[rec["id"]].get("summary") or rec.get("summary", "")


def lint_editorial(recipes: list[dict[str, Any]], plates: dict[str, Any]) -> list[str]:
    """Every way the public copy of the plates breaks the house style (README.md, 'Editorial rules')."""
    problems: list[str] = []

    for rec in recipes:
        rid = rec["id"]
        meta = RECIPE_META[rid]

        def flag(field: str, message: str) -> None:
            problems.append(f"{rid}: {field}: {message}")

        def check(field: str, text: str, limit: str | None = None, *, prose: bool = False) -> None:
            text = plain(text)
            if limit and len(text) > LIMITS[limit]:
                flag(field, f"{len(text)} characters, the {limit} budget is {LIMITS[limit]}: {text!r}")
            for pattern, what in BANNED:
                if hit := pattern.search(text):
                    flag(field, f"{hit.group(0)!r} is {what}: {text!r}")
            if not prose and (hit := SHORTHAND.search(text)):
                flag(field, f"{hit.group(0)!r} is lab shorthand, spell it out: {text!r}")

        if not hw_groups(rec):
            flag("hardware", f"{rec['hardware']!r} names no GPU type of HW_FILTERS; add its type there")
        for line in hardware_lines(rec["hardware"]):
            if len(line) > LIMITS["hardware line"]:
                flag("hardware", f"{len(line)} characters, a hardware line of the index holds {LIMITS['hardware line']}: {line!r}")
        if meta["topology"] not in plates["topologies"]:
            flag("topology", f"{meta['topology']!r} is not a specimen in assets/plates.json")
        if meta["topology"] not in TOPOLOGY_ALT:
            flag("topology", f"{meta['topology']!r} has no description in TOPOLOGY_ALT (what the figure shows, in one sentence)")

        check("name", meta.get("name", rec["name"]))
        check("subtitle", meta["subtitle"], "subtitle")
        coords = meta["coords"].split("\n")
        if len(coords) != 2:
            flag("coords", f"two lines expected, found {len(coords)}")
        for line in coords:
            check("coords", line, "coords line")

        stats = meta["stats"]
        # a speed the plate's documents do not publish is None (README.md, 'Editorial rules')
        speeds = [("one", stats["one"])] if stats["one"] else []
        if stats["many"]:
            streams, many = stats["many"]
            if not (isinstance(streams, int) and streams > 1 and isinstance(many, str)):
                flag("stats", f"'many' is None or (streams, figure) with streams > 1, found {stats['many']!r}")
            else:
                speeds.append(("many", many))
        for key, figure in speeds:
            check(f"stats.{key}", figure, "index figure")
            if not THROUGHPUT.fullmatch(figure):
                flag(f"stats.{key}", f"a decode speed reads '859 tok/s' or '251–291 tok/s', found {figure!r}")
        if not isinstance(stats["context"], str) or not CONTEXT.fullmatch(stats["context"]):
            flag("stats.context", f"a context window reads '512K' or '1M', found {stats['context']!r}")

        metrics = meta["hb_metrics"]
        if len(metrics) != 4:
            flag("hb_metrics", f"four figures expected, found {len(metrics)}")
        for label, value, note in metrics:
            check(f"hb_metrics[{label}] label", label, "metric label")
            check(f"hb_metrics[{label}] value", value, "metric value")
            check(f"hb_metrics[{label}] annotation", note, "metric annotation")
        on_plate = {value for _, value, _ in metrics}
        for key, figure in speeds:
            if figure not in on_plate:
                flag(f"stats.{key}", f"{figure!r} is in the index but not among the figures of the plate (hb_metrics)")

        if len(meta["notes"]) != NOTE_COUNT:
            flag("notes", f"{NOTE_COUNT} notes expected, found {len(meta['notes'])}")
        for i, note in enumerate(meta["notes"], start=1):
            check(f"notes[{i}]", note, "note", prose=True)
            if (chips := note.count("<code>")) > NOTE_CODE_CHIPS:
                flag(f"notes[{i}]", f"{chips} <code> spans, more than {NOTE_CODE_CHIPS} reads as a changelog")

        check("quality_gate", quality_gate(rec), "quality gate")
        if rec.get("engine"):
            check("measured_in", rec["headline"]["measured_in"], "measured in", prose=True)
        text = summary(rec)
        check("summary", text)
        if not SUMMARY_RANGE[0] <= len(text) <= SUMMARY_RANGE[1]:
            flag("summary", f"{len(text)} characters, a summary runs {SUMMARY_RANGE[0]}–{SUMMARY_RANGE[1]}: {text!r}")

    return problems


# What a page reads from its catalog entry. A plate that lacks one of these would otherwise stop the
# build with a KeyError half-way through rendering the site.
CATALOG_KEYS = ("name", "hardware", "arch", "recipe_doc", "reference_doc", "latest_benchmark", "hf_models", "host_requirements")
MOET_KEYS = ("docker.dockerfile", "docker.launcher", "host_requirements.min_ram_gb", "host_requirements.recommended_ram_gb",
             "host_requirements.disk_gb")
ENGINE_KEYS = ("engine_version", "repo_url", "release_url", "license", "weights_license", "agent_prompt", "documents",
               "install.branch", "install.command", "install.checks", "install.os", "install.toolchain",
               "host_requirements.profiles")
PROFILE_KEYS = ("label", "pull", "mac_ram", "active_ram", "disk")


def lint_catalog(recipes: list[dict[str, Any]]) -> list[str]:
    """Every way a catalog entry cannot be turned into a plate, or would silently replace another."""
    problems: list[str] = []
    seen: set[str] = set()
    for rec in recipes:
        rid = str(rec.get("id"))
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", rid):
            problems.append(f"{rid}: id: lower-case letters, digits and single hyphens only (it is a file name and an address)")
        if rid in seen:
            problems.append(f"{rid}: id: two plates of the catalogs carry it")
        if rid == "index":
            problems.append("index: id: reserved (recipes/index.html is the address of the index)")
        if not rec.get("engine"):   # which image key a page reads depends on whether an image is published
            docker = rec.get("docker") or {}
            need = "ghcr_image" if docker.get("ghcr_published", True) else "local_tag"
            if not docker.get(need):
                problems.append(f"{rid}: docker.{need}: missing in the catalog")
        elif not (rec.get("headline") or {}).get("measured_in"):
            problems.append(f"{rid}: headline.measured_in: a plate of an engine names the documents its figures come from")
        if len(hardware_lines(str(rec.get("hardware", "")))) > 2:
            problems.append(f"{rid}: hardware: at most two lines ('A (B)' or 'A / B'), found {rec.get('hardware')!r}")
        seen.add(rid)
        address = f"https://thepiratelab.com/recipes/{rid}"
        if rec.get("blog_url", address) != address:
            problems.append(f"{rid}: blog_url: {rec['blog_url']!r} is not the address of this plate, {address}")
        for path in CATALOG_KEYS + (ENGINE_KEYS if rec.get("engine") else MOET_KEYS):
            node: Any = rec
            for key in path.split("."):
                node = node.get(key) if isinstance(node, dict) else None
            if node in (None, "", [], {}):
                problems.append(f"{rid}: {path}: missing in the catalog")
        for i, model in enumerate(rec.get("hf_models") or []):
            if not isinstance(model, dict) or not model.get("repo") or not (model.get("size") or model.get("size_gb")):
                problems.append(f"{rid}: hf_models[{i}]: a pack needs its repo and its size")
        if rec.get("engine"):
            for i, profile in enumerate((rec.get("host_requirements") or {}).get("profiles") or []):
                if missing := [k for k in PROFILE_KEYS if not profile.get(k)]:
                    problems.append(f"{rid}: host_requirements.profiles[{i}]: missing {', '.join(missing)}")
            if any(len(check) != 2 for check in (rec.get("install") or {}).get("checks") or []):
                problems.append(f"{rid}: install.checks: each check is [label, command]")
            if any(len(doc) != 2 for doc in rec.get("documents") or []):
                problems.append(f"{rid}: documents: each document is [label, path in the repo or full address]")
        if not (RECIPE_META.get(rid, {}).get("quality_gate") or (rec.get("headline") or {}).get("quality_gate")):
            problems.append(f"{rid}: quality gate: neither RECIPE_META nor headline.quality_gate of the catalog has one")
    for rid in RECIPE_META:
        if rid not in seen:
            problems.append(f"{rid}: RECIPE_META: a block without a plate in the catalogs; drop it")
    return problems


def lint_order(recipes: list[dict[str, Any]]) -> list[str]:
    """Every way INDEX_ORDER and the catalogs disagree (README.md, 'Order of the index')."""
    problems: list[str] = []
    by_id = {rec["id"]: rec for rec in recipes}
    for rid in by_id:
        if rid not in INDEX_ORDER:
            problems.append(f"{rid}: INDEX_ORDER: the plate has no place in the index yet; give it one")
    for rid in dict.fromkeys(INDEX_ORDER):
        if rid not in by_id:
            problems.append(f"{rid}: INDEX_ORDER: no such plate in the catalogs")
        if INDEX_ORDER.count(rid) > 1:
            problems.append(f"{rid}: INDEX_ORDER: listed {INDEX_ORDER.count(rid)} times")
    if problems:
        return problems

    # The plates of one model sit together, the faster configuration first.
    last: dict[str, int] = {}
    for pos, rid in enumerate(INDEX_ORDER):
        title = plate_title(by_id[rid])
        if title in last:
            above = INDEX_ORDER[last[title]]
            if last[title] != pos - 1:
                problems.append(f"{rid}: INDEX_ORDER: the plates of {title} do not sit together ({above} is {pos - last[title]} rows up)")
            elif not all(THROUGHPUT.fullmatch(RECIPE_META[x]["stats"]["one"] or "0 tok/s") for x in (above, rid)):
                pass  # not a decode speed: lint_editorial says so
            elif decode_speed(RECIPE_META[above]) < decode_speed(RECIPE_META[rid]):
                problems.append(f"{rid}: INDEX_ORDER: faster on one stream than {above}, the plate of {title} above it; swap the two")
        last[title] = pos
    return problems


def lint_titles(recipes: list[dict[str, Any]]) -> list[str]:
    """Two plates never share a name: it is their browser tab, their link preview and the name of
    their copy button. Plates of one model on one machine are told apart by nav_tag (RECIPE_META)."""
    problems: list[str] = []
    seen: dict[str, str] = {}
    for rec in recipes:
        name = page_title(rec)
        if name in seen:
            problems.append(f"{rec['id']}: page title {name!r} is also the title of {seen[name]}; give both a nav_tag")
        seen.setdefault(name, rec["id"])
    return problems


def lint_redirects(recipes: list[dict[str, Any]]) -> list[str]:
    """Every way a signpost (REDIRECTS) points nowhere."""
    problems: list[str] = []
    ids = {rec["id"] for rec in recipes}
    for old_id, move in REDIRECTS.items():
        if old_id in ids:
            problems.append(f"{old_id}: REDIRECTS: the plate is back in the catalogs; drop its signpost")
        if not move["plates"]:
            problems.append(f"{old_id}: REDIRECTS: a signpost names at least one plate that replaces it")
        for rid in move["plates"]:
            if rid not in ids:
                problems.append(f"{old_id}: REDIRECTS: {rid!r} is not a plate of the catalogs")
        # the target is a page this build writes (not whatever the last build left on disk)
        if signpost_target(move) not in {"index.html"} | {f"recipes/{rid}.html" for rid in ids}:
            problems.append(f"{old_id}: REDIRECTS: {move['to']!r} is not a page this build writes (index.html or recipes/<id>.html)")
        if (m := re.search(r"[?&]hw=([\w-]+)", move["to"])) and m.group(1) not in {key for key, _, _ in HW_FILTERS}:
            problems.append(f"{old_id}: REDIRECTS: {m.group(1)!r} is not a hardware filter (HW_FILTERS)")
    return problems


def remove_stale_pages(live: set[str]) -> list[str]:
    """Delete the pages of plates that are no longer in the catalogs: recipes/ holds build output only."""
    root = os.path.join(SITE_DIR, "recipes")
    stale: list[str] = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and name not in live:
            if os.listdir(path) not in ([], ["index.html"]):
                raise SystemExit(f"recipes/{name}/ is not a plate of the catalogs and holds more than a built page; remove it by hand")
            stale.append(name)
        elif os.path.isfile(path) and name.endswith(".html") and name[: -len(".html")] not in live:
            stale.append(name)
    for name in stale:
        path = os.path.join(root, name)
        if os.path.isdir(path):
            for page in os.listdir(path):
                os.remove(os.path.join(path, page))
            os.rmdir(path)
        else:
            os.remove(path)
    return stale


def main() -> None:
    ap = argparse.ArgumentParser(description="Build thepiratelab.com static site from catalog.json")
    ap.add_argument("--catalog", default=DEFAULT_CATALOG, help="Path to vLLM-Moet recipes/catalog.json")
    args = ap.parse_args()

    with open(args.catalog, encoding="utf-8") as fh:
        catalog = json.load(fh)
    with open(LOCAL_CATALOG, encoding="utf-8") as fh:
        local = json.load(fh)
    with open(PLATES_JSON, encoding="utf-8") as fh:
        plates = json.load(fh)

    # The vLLM-Moet recipes come first, then the plates of the other engines (catalog.local.json).
    catalog["recipes"] = catalog["recipes"] + local["recipes"]
    if problems := lint_catalog(catalog["recipes"]):
        raise SystemExit(f"{len(problems)} problem(s) in the catalogs; nothing was written:\n  " + "\n  ".join(problems))
    unknown = [rec["id"] for rec in catalog["recipes"] if rec["id"] not in RECIPE_META]
    if unknown:
        raise SystemExit(f"no RECIPE_META entry for: {unknown}")

    # Nothing is written until the public copy passes the house style and every plate has its place.
    problems = (lint_editorial(catalog["recipes"], plates) + lint_order(catalog["recipes"])
                + lint_titles(catalog["recipes"]) + lint_redirects(catalog["recipes"]))
    if problems:
        raise SystemExit(
            f"{len(problems)} editorial problem(s); nothing was written "
            "(see README.md, 'Editorial rules' and 'Order of the index'):\n  " + "\n  ".join(problems)
        )

    # The site lists the plates in its own order, whatever order the catalogs keep (see index_order)
    recipes = index_order(catalog["recipes"])

    # Every file of the site is rendered before the first one is written: a page that cannot be
    # rendered stops the build with the site on disk untouched.
    files = {
        # The feed, for direct API / blog access. It is written the way the vLLM-Moet file is (2-space
        # indent, UTF-8), so that part of it stays byte-for-byte what upstream publishes.
        "catalog.json": json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
        "index.html": build_index(recipes, plates),
        # What a static host needs beside the pages: the page for an address that holds none, the
        # address left when a plate's id is trimmed from its URL, and the map of what there is to crawl
        "404.html": build_not_found(),
        "recipes/index.html": build_recipes_index(),
        "sitemap.xml": build_sitemap(recipes),
        "robots.txt": ROBOTS_TXT,
        "llms.txt": build_llms_txt(recipes),
        "previews/og.html": build_social_card(plates),   # source page of the social preview image
    }
    # recipes/<id>.html AND recipes/<id>/index.html (clean extensionless URLs on GitHub Pages)
    for idx, rec in enumerate(recipes):
        files[f"recipes/{rec['id']}.html"] = build_recipe_page(rec, idx, recipes, plates, depth=1)
        files[f"recipes/{rec['id']}/index.html"] = build_recipe_page(rec, idx, recipes, plates, depth=2)
    # Signposts at the addresses of plates that were split or renamed
    for old_id in REDIRECTS:
        files[f"recipes/{old_id}.html"] = build_moved_page(old_id, recipes, depth=1)
        files[f"recipes/{old_id}/index.html"] = build_moved_page(old_id, recipes, depth=2)
    # An image tag or a remote in the text of a plate reads like an e-mail address to the CDN
    for rel in files:
        if rel.endswith(".html"):
            files[rel] = shield_addresses(files[rel])

    # A plate that left the catalogs leaves the site with them, unless it left a signpost (REDIRECTS)
    for name in remove_stale_pages({rec["id"] for rec in catalog["recipes"]} | set(REDIRECTS) | {"index"}):
        print(f"Removed recipes/{name}: no such plate in the catalogs")
    for rel, text in files.items():
        path = os.path.join(SITE_DIR, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)

    print(f"Built thepiratelab.com in {SITE_DIR}: index.html + {len(recipes)} recipe plates (flat + clean URLs)")


if __name__ == "__main__":
    main()
