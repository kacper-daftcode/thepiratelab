#!/usr/bin/env python3
"""Static site generator for https://thepiratelab.com.

Reads the machine-readable recipe catalog of vLLM-Moet (`recipes/catalog.json`), the
site's own `catalog.local.json` (plates for engines that live outside vLLM-Moet) and the
generated ASCII plates (`assets/plates.json`), and emits:
  - index.html               (hero monograph plate + index of recipe plates)
  - recipes/<id>.html        (recipe monograph plate with the one-click agent prompt)
  - recipes/<id>/index.html  (clean URL alias so /recipes/<id> works on GitHub Pages)
  - catalog.json             (the feed: the vLLM-Moet catalog followed by the local plates)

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

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

FONTS_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500'
    '&family=IBM+Plex+Mono:wght@400;500'
    '&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap" rel="stylesheet">'
)

# Bespoke archival metadata & concise technical monograph notes per recipe id
RECIPE_META: dict[str, dict[str, Any]] = {
    "deepseek-v41-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "DeepSeek-V4.1-Flash-1214 · sm_120 native (-r43)",
        "coords": "SM_120 · TP4 · 512K CTX\nDSPARK K=7 · REBAR 128G",
        "topology": "4x-ring",
        "stats_short": [
            ("C=1 BRRR", "859 p50 / 895–907 p1"),
            ("C=8 BRRR", "2,184 tok/s"),
            ("GSM8K-200", "198/200 (99.0%)"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "859 tok/s", "895 p1 BRRR (907 isol) · 811 greedy"),
            ("Decode · C=8", "2,184 tok/s", "BRRR 2K · 2,160 @ 16K · 2,078 @ 65K"),
            ("Fresh Prefill", "36.8K tok/s", "37.1K pk @ 20K · 36.3K @ 65K×8"),
            ("KV Capacity", "6.30M tok", "512K ctx + 64 GiB RAM + FS"),
        ],
        "notes": [
            "Certified on <code>deepseek-ai/DeepSeek-V4.1-Flash-1214</code> (510 GB, 48 updated shards; <strong>GSM8K-200 <code>198/200</code> = 99.0%</strong>, 6/6 needle PASS to 400K, 4/4 greedy deterministic, <code>0</code> new Xids) — pushing C=8 BRRR to <strong>2,184 / 2,160 / 2,078 tok/s</strong> (+3.5&ndash;4.2% vs <code>-r39</code>) and C=8 greedy <code>code_fib</code> to <strong>1,196.8 tok/s</strong> (+10.0%, ITL p50 <code>4.41 ms</code>).",
            "<code>sparse_mla_prefill_v46.cubin</code>: hand-scheduled SM120 SASS overlapping all 8 KV gathers inside <code>HMMA</code> shadows with <code>LDSM.16.M88.4</code> and zero hazards, paired with repaired <code>-r43</code> native <code>cubit</code> <code>CUBIT_WAIT_POLICY=1</code> 0-<code>CCTL.IVALL</code> <code>fc1</code>/<code>fc2</code>/<code>fz</code> schedules (0 <code>__raw__</code>, fail-closed splice guards, <code>−3.7..−7.4%</code> vs <code>-r42</code>) and bit-exact cooperative 4-warp fused <code>wo_a</code> MXFP8 GEMV+quant (<code>v3c</code>, 172/172 layers active).",
            "<code>ce_comm_v2</code> ring collectives, default Wave-2 <code>twoshot</code> TP4 P2P AR (relaxed GPU/sys spin-polls, FIFO Ticket Lock, +2.76% batch C=4&ndash;16, opt-in <code>M_MAX=256</code> +2.00% steady C=32), GDDR7 VMM scale compression (fail-closed anti-P2P guard), 2 MiB host PTEs for Engram, opt-in step 63 Zero-Plane <code>12+4</code> (default OFF), <code>CUDA_DEVICE_MAX_CONNECTIONS=32</code>, and 1:1 128 GiB ReBAR BAR1.",
            "<strong>4.2× GPU KV</strong> vs official vLLM formats via native SM120 NVFP4 (<code>288 B</code>) + MXFP4 indexer (<code>68 B</code>) records; <code>+2.18%</code> clock-normalized C=1 step rate (<code>0.05212 steps/s/MHz</code>) and <code>+2.87%/MHz</code> C=8 vs <code>-r39</code>.",
        ],
    },
    "deepseek-v41-hybrid-5090": {
        "hw_group": "rtx-5090",
        "binomial": "DeepSeek-V4.1-Flash-1214 · MoET GPU+CPU Hybrid",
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
            "Warp-specialized 8+8 SASS prefill (<code>x4c-ws8-v3</code>, <code>HMMA Y=1</code>), <code>L2::evict_first</code> decode cubins (<code>m8_l2ef</code>), zero-spill deterministic <code>x4c_out</code> gather (<code>glm53-exl3-r2</code>: 0 <code>LDL</code>/<code>STL</code>, zero <code>atomicAdd</code>, UDP <code>FastDiv</code>), and <code>DCP=2</code> replica-pair indexer split.",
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
            "Same self-contained <code>glm53-exl3-r2</code> image and unified <code>thepiratelab/GLM-5.3-EXL3-3.08bpw</code> pack scaled across 8× PCIe cards (<code>TP4×PP2</code>, 41/37 partition, <code>DCP=1</code>).",
            "Single-mmap PCIe-NUMA offload via <code>sched_setaffinity</code> balances <code>270 + 270 GiB</code> across dual sockets under default Docker seccomp — <strong>+61.6% CPU KV</strong> (<code>4.53M</code> tokens) and <code>479K</code>-token reload in <code>1.55 s</code> (59× vs cold).",
            "<code>TQ_FAIR</code> time-slicing keeps active decoders smooth at <code>65 tok/s</code> (ITL p95 <code>46 ms</code>) right beside cold 131K prefills.",
            "Self-contained image bakes public <code>flying-dutchman@v1.5.0-glm53</code>, zero-spill <code>libexl3_x4c_fast.so</code> (UDP <code>FastDiv</code>, <code>CUDA_DEVICE_MAX_CONNECTIONS=32</code>), and all 8 <code>cubit</code>-verified SM120 cubins.",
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
            ("GPU KV Pool", "1.45M tok", "2.76× text (986K w/ ViT) + NVMe"),
        ],
        "notes": [
            "Runs 1T+ <code>moonshotai/Kimi-K3.1-Pro</code> (896 experts, 93 layers) on 8× PCIe PRO 6000 via Plan M3d EXL3 + EWMA MXFP4 hybrid MoE + dual-socket AVX-512 &amp; PCIe UVA decode split.",
            "<strong>3-level Hypercube PCIe IPC DCP LSE Reduce-Scatter</strong> (<code>PIX→PHB→SYS</code>) replaces flat 8×8 BAR1 incast (<strong>11.68×</strong> at T=8, cutting xGMI traffic 4×) alongside 3-stage 4+4 PCIe IPC AllGather.",
            "1-launch fused SM120 EXL3 K=6 decode (<code>1,962→654</code> launches/step), <code>6→3</code> EXL3 MoE fusion, and <strong>400 B Trellis-4 MLA KV</strong> with offline <code>0 µs</code> pre-rotated <code>W_UK_T</code>/<code>W_UV</code>.",
            "<code>r18</code> wires the 5-layer GQA SW2048 <code>Inferact/Kimi-K3.1-Pro-DSpark</code> drafter (<code>k≤7</code>, +25.7% C=1, +2.73× GPU KV) and enables MoonViT3d vision by default (<code>LANGUAGE_ONLY=0</code>: <code>986K</code> KV, 1241×1754 OCR in <code>2.57 s</code>; <code>LANGUAGE_ONLY=1</code> reclaims <code>1.45M</code> KV); OOC 6/6 exact (<code>615/615</code> &amp; <code>397/397</code>).",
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
            "Direct <code>cubit</code> SM120 SASS <code>L2::evict_first</code> MoE + <code>HMMA.16816</code> K=7 dense (<code>-r2</code> rebuilt on <code>cubit cr7</code> with <code>K7_HOIST_UR=1</code>, 0 bit diffs) + default <code>HOST_2M_PTE=uvm</code> 2 MiB host PTEs + zero-reg <code>LDG.E.NA.128</code> BF16 warp-GEMV; self-contained image bakes <code>exllamav3</code> on Python 3.14.",
        ],
    },
    "qwen38-flash-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "Qwen3.8-Flash-Next-FP8 · 177B-A6B SM120 (-r2)",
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
            "Custom SM120 FP8 <code>[32,32]</code> block-scaled MoE GEMV with fused <code>silu·up</code> + UE8M0 quantization in the down pass — upgraded in <code>-r2</code> with V2 <code>LDG.E.NA.128</code> + <code>L2::evict_first</code> kernels (<code>w13</code> −17.8% @ M=4, 1.87 TB/s, <strong>bit-exact</strong> vs Triton).",
            "Bit-exact TP4 PCIe P2P push all-reduce (<code>H=2560</code>, PDL+XOR, −15%..−31% vs NCCL; +3.7%..+16.9% live <code>-r2</code> E2E A/B vs <code>-r1</code>) + pinned non-blocking PLE copies + runtime kill switches.",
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
            "Optional MXFP8 attention projection repacking + SM120 GDDR7 hardware VMM scale compression (<code>-r7</code>: 54/54 grants/GPU, 20/20 greedy bit-exact); local <code>-r8</code> source builds add Wave-2 <code>twoshot</code> TP4 AR (+5.64% core C=1&ndash;8, +8.6% C=8, 60/60 waves, 20/20 bit-exact) + anti-P2P VMM guard; GSM8K-200 <code>194/200</code>, needle 6/6 to 399K.",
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
            "Companion opt-in <code>sm_103a</code> toolkit in <code>tools/k3_b300/</code> &amp; <code>docs/sm103a-microarch.md</code>: Q11/Q12 HBM3e VMM compression, safe <code>48 MiB</code> L2 persist cap (below the <code>63.25 MiB</code> 8/16-way half-L2 cliff), <code>cubit</code> Mode A/B scheduling, and 29-rule SASS auditor.",
        ],
    },
    "nemochonk-flash-4xpro6000": {
        "hw_group": "4x-pro6000",
        "binomial": "NemoChonk-Flash-422B-A24B · Mistral 5 sm_120 Native (-r8)",
        "coords": "SM_120 · TP4 · 1M CTX (1.70× VRAM)\n40 GDP + 12 DSA + 36 MXFP4 MOE",
        "topology": "4x-ring",
        "stats_short": [
            ("C=1 Decode", "251–307 tok/s"),
            ("C=8 / PF", "656 / 8.58K"),
            ("GSM8K", "99/100 (99.0%)"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "251–291 tok/s", "95.4 steps/s (k=3) · 306.5 pk (k=4)"),
            ("Decode · C=8", "655.8 tok/s", "481–496 @ C=4 · 699 GSM8K agg"),
            ("Cold Prefill", "8.58K tok/s", "0-SM CE-ALT on x8+3×x16 PCIe5"),
            ("GPU KV Pool", "1.79M tok", "1M ctx · 1.70× full 1M in VRAM"),
        ],
        "notes": [
            "Day-0 port of Mistral 5 Flash (422B-A24B: 40 rank-3 Householder GDP + 12 DSA sparse-MQA + 36 MXFP4 latent MoE + 3-stream Wide Residual + Pixtral vision + MTP, 100% BF16 trunk) to 4× RTX PRO 6000 (<code>sm_120</code>), hitting <strong>95% of achievable GDDR7 memory bandwidth</strong> (<code>95.4 steps/s</code>, <code>10.48 ms/step</code>, <strong>+48.8%</strong> vs stock SM120).",
            "Five native <code>sm_120a</code> CUDA engines: W4A8 <code>mma.sync kind::mxf8f6f4</code> MoE V2 with fused <code>clamped_relu2</code>+MXFP8 quant &amp; VMM scale compression; fused rank-3 Householder FP32 GDP decode (<code>3.8×</code>) + <code>w_decay_beta</code> (<code>11.5×</code>) &amp; <code>moe.gate</code> <code>cublasGemmEx</code> (<code>6.0×</code>); multi-width (<code>H=5632/1536</code>) Wave-2 PDL P2P AR + fused P2P AR+Wide-Residual (<code>2.21×</code>, bit-exact <code>M=1,4</code>) + <code>4.6 µs</code> single-CTA P2P local-argmax All-Gather; Zero-Plane <code>12+4</code> BF16 on trunk &amp; target <code>lm_head</code>; and <strong>100% lossless</strong> <code>draft_lm_head_quantization=&quot;nvfp4&quot;</code> (<code>124.9 µs</code>, <code>2.70×</code> vs ZPlane) verified by exact BF16 target.",
            "Topology-aware 0-SM asymmetric Copy-Engine All-Reduce (<code>CE-ALT</code>, <code>1.21×</code> standalone vs NCCL) overlapped with <code>late_fork</code> Shortcut MoE, <code>shared_experts</code>, and <code>routed_epilogue</code> pushes cold prefill to <strong>8.58K tok/s</strong> even over asymmetric <code>1× x8 + 3× x16</code> PCIe Gen5.",
            "Certified across all gates: <strong>GSM8K <code>99/100</code> (99.0%)</strong> on both BF16 and NVFP4 draft (identical single miss), <strong>3/3 NIAH to 250K</strong>, Tool Calling &amp; Pixtral Vision PASS, <strong><code>47/47</code> sections (<code>25,544/25,544</code> insns) PASS <code>cubit roundtrip-strict</code></strong>, surgical <code>sasskit</code>/<code>physopt</code> 5-SO patch (<code>473</code> sites, <code>0</code> rollbacks, <code>0</code> bit diffs), and <code>0</code> NVRM Xids.",
        ],
    },
    # --- plates from catalog.local.json (engines outside vLLM-Moet) ---
    "heavymetal-m5max": {
        "hw_group": "apple-silicon",
        "binomial": "HeavyMetal · Qwen4-35B-A3B + Edge0-8B-A1B on native Metal 4.1",
        "coords": "METAL 4.1 · NAX · 40 GPU CORES\n1M CTX · HMQ V2 FULL + LITE",
        "topology": "m5max-unified",
        "stats_short": [
            ("C=1 / C=8", "120.4 / 151.0"),
            ("100K Restore", "55.3 ms"),
            ("Context", "1M in 5.67 GiB"),
        ],
        "hb_metrics": [
            ("Decode · C=1", "120.4 tok/s", "Qwen4-35B-A3B · MTP3 K=3"),
            ("Batch · C=8", "151.0 tok/s", "131.8 @ C=4 · aggregate"),
            ("Prefix Restore", "55.3 ms", "100K tok · NVMe L2 cache"),
            ("KV · 1M Context", "5.67 GiB", "4-bit trellis-kv · 22.72 dB"),
        ],
        "notes": [
            "<strong>No runtime dependencies</strong>: C++20 / Objective-C++20 and Metal 4.1 only &mdash; no Python, PyTorch or Docker &mdash; with <code>heavymetal.metallib</code> embedded in the <code>hm</code> binary. Each engine picks its path by batch width: coalesced <code>uint4</code> register GEMV for <code>M&nbsp;≤&nbsp;4</code>, NAX <code>matmul2d</code> from the measured crossover at <code>M&nbsp;=&nbsp;8</code>.",
            "<strong>Progressive HMQ v2</strong> splits Qwen4-35B-A3B into a 4-bit base (<code>~20.8&nbsp;GiB</code>) and a low-bit delta (<code>~8.6&nbsp;GiB</code>), so the Full (6b/8b) and Lite (4-bit) profiles are served from the same buffer with <code>+0&nbsp;B</code> of duplicated RAM &mdash; and a 64 GB Mac can skip the delta. The <code>38.15&nbsp;GiB</code> lossless BF16 PLE table stays on a CPU <code>mmap</code>, outside the GPU working set.",
            "<strong>4-bit L=12 <code>trellis-kv</code></strong> (<code>132&nbsp;B/vec</code>, a 128-state Viterbi encoder inside <code>18,608&nbsp;B</code> of threadgroup memory) holds 1M context tokens in <code>5.67&nbsp;GiB</code> at <code>22.72&nbsp;dB</code> SQNR; the ten sparse-attention layers read it in <code>0.305&nbsp;ms</code> per token at 1M context. A two-tier prefix cache restores a 100K-token prefix from NVMe in <code>55.3&nbsp;ms</code>.",
            "<strong>A laptop-native daemon</strong>: starts at <code>0&nbsp;GB</code> GPU RAM, wakes on the first request and unloads after <code>300&nbsp;s</code> idle (<code>60&nbsp;s</code> on battery). One port speaks OpenAI and Anthropic Messages, so Claude Code works against it out of the box; it enforces JSON Schema outputs and answers <code>POST /v1/decide</code> &mdash; three decisions in <code>36.4&nbsp;ms</code>, zero generated tokens. <code>Edge0-8B-A1B</code>, a <code>4.17&nbsp;GiB</code> 4-bit pack, covers Macs from 16 GB.",
        ],
    },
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


def split_name(name: str) -> tuple[str, str]:
    """'GLM-5.3 (753B, EXL3 3.08 bpw)' -> ('GLM-5.3', '753B, EXL3 3.08 bpw')."""
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", name)
    return (m.group(1), m.group(2)) if m else (name, "")


def descriptor(rec: dict[str, Any], meta: dict[str, Any]) -> str:
    """The plate's 'binomial' without the repeated model name."""
    title, detail = split_name(rec["name"])
    text = meta["binomial"]
    prefix = f"{title} · "
    if text.startswith(prefix):
        text = text[len(prefix):]
    return text or detail


def hardware_html(hw: str) -> str:
    """'4× RTX PRO 6000 (96 GB)' -> two tidy non-wrapping lines."""
    if " / " in hw:
        lines = hw.split(" / ")
    else:
        m = re.match(r"^(.*?)\s*\((.*)\)\s*$", hw)
        lines = [m.group(1), m.group(2)] if m else [hw]
    out = f"<span>{esc(lines[0])}</span>"
    out += "".join(f'<span class="dim">{esc(extra)}</span>' for extra in lines[1:])
    return out


def art_frame(plate: dict[str, Any], size: str) -> str:
    sparks = "".join(
        f'<i class="spark spark--{esc(s["k"])}" style="--c:{s["c"]};--r:{s["r"]};--d:{s["d"]}s">{esc(s["ch"])}</i>'
        for s in plate["sparks"]
    )
    # NB: the HTML parser drops one newline right after <pre>; emit one so row 0 stays row 0.
    return (
        f'<div class="ascii-frame ascii-frame--{size}" style="--cols:{plate["cols"]};--rows:{plate["rows"]}">'
        f'<pre class="ascii-art" style="background-image:url(data:image/png;base64,{plate["map"]})">\n'
        f'{html.escape(plate["text"], quote=False)}</pre>'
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
) -> str:
    prefix = "../" * depth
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
<link rel="icon" href="{prefix}favicon.svg" type="image/svg+xml">
<meta property="og:site_name" content="The Pirate Lab">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{esc(canonical)}">
<meta property="og:image" content="https://thepiratelab.com/previews/hero_plate_preview.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc(title)}">
<meta name="twitter:description" content="{esc(desc)}">
<meta name="twitter:image" content="https://thepiratelab.com/previews/hero_plate_preview.png">
{FONTS_HEAD}
<script>document.documentElement.classList.add("js");setTimeout(function(){{document.documentElement.classList.add("plates-ready")}},2600);</script>
<link rel="stylesheet" href="{asset(prefix, 'style.css')}">
</head>
<body class="page-{esc(page)}">
<a class="skip-link" href="#main">Skip to content</a>

<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="{prefix}index.html" aria-label="The Pirate Lab, home">
      {BRAND_GLYPH}
      <span class="brand-mark">The Pirate Lab</span>
    </a>
    <nav class="nav-links" aria-label="Primary">
      <a href="{prefix}index.html#plates"{' aria-current="true"' if page == 'recipe' else ''}>Plates</a>
      <a href="{prefix}index.html#architecture">Black Magic</a>
      <a href="https://github.com/kacper-daftcode" target="_blank" rel="noopener">GitHub</a>
      <a href="https://huggingface.co/thepiratelab" target="_blank" rel="noopener">Hugging Face</a>
    </nav>
  </div>
</header>

<main class="wrap" id="main">
{body}
</main>

<footer class="site-footer">
  <div class="footer-inner">
    <p class="footer-brand">The Pirate Lab <span>Edition 01</span></p>
    <nav class="footer-links" aria-label="Footer">
      <a href="https://github.com/kacper-daftcode" target="_blank" rel="noopener">GitHub</a>
      <a href="https://huggingface.co/thepiratelab" target="_blank" rel="noopener">Hugging Face</a>
      <a href="{prefix}catalog.json">catalog.json</a>
      <a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a>
    </nav>
    <p class="footer-colophon">Set in Cormorant Garamond, Newsreader &amp; IBM Plex Mono. Plates drawn in ASCII.</p>
  </div>
</footer>

<script src="{asset(prefix, 'app.js')}" defer></script>
</body>
</html>
"""


def build_agent_prompt(rec: dict[str, Any]) -> str:
    """Build a crisp, self-contained, copy-paste prompt for coding agents."""
    if rec.get("engine"):  # a plate from catalog.local.json carries its own prompt
        return rec["agent_prompt"]
    hf_list = ", ".join(m["repo"] for m in rec["hf_models"])
    docker = rec["docker"]
    if docker.get("ghcr_published", True):
        img_step = (
            f"2. Pull the pre-built image `{docker['ghcr_image']}` "
            f"(fallback: build `{docker['dockerfile']}`)."
        )
    else:
        img_step = (
            f"2. Build `{docker['dockerfile']}` locally "
            f"(pre-built `{docker['ghcr_image']}` is pending upload)."
        )
    return (
        f"Deploy {rec['name']} on my {rec['hardware']} following the vLLM-Moet recipe "
        f"`{rec['recipe_doc']}` from https://github.com/kacper-daftcode/vLLM-Moet.\n"
        f"1. Clone or pull the latest vLLM-Moet repo and run `python3 tools/moet_preflight.py {rec['id']}` "
        f"to check free GPUs, PCIe P2P, RAM, and disk before downloading.\n"
        f"{img_step}\n"
        f"3. Download `{hf_list}` from HuggingFace.\n"
        f"4. Launch `{docker['launcher']}` with the recipe's verified flags and pass "
        f"`python3 tools/moet_verify.py {rec['id']} --url <server-url>`."
    )


HW_FILTERS = [
    ("4x-pro6000", "4× PRO 6000"),
    ("8x-pro6000", "8× PRO 6000"),
    ("rtx-5090", "RTX 5090"),
    ("8x-b300", "8× B300"),
    ("apple-silicon", "Apple Silicon"),
]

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


def build_index(catalog: dict[str, Any], plates: dict[str, Any]) -> str:
    recipes = catalog["recipes"]
    n = len(recipes)
    counts: dict[str, int] = {key: 0 for key, _ in HW_FILTERS}

    rows_html: list[str] = []
    for idx, rec in enumerate(recipes):
        rid = rec["id"]
        meta = RECIPE_META[rid]
        hw_g = meta["hw_group"]
        counts[hw_g] = counts.get(hw_g, 0) + 1
        roman = ROMAN[idx]
        title, _detail = split_name(rec["name"])
        prompt = build_agent_prompt(rec)
        stats_html = "".join(
            f'<div class="row-stat"><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k, v in meta["stats_short"]
        )
        rows_html.append(f"""
      <li class="plate-row" data-hw="{esc(hw_g)}">
        <span class="row-num" aria-hidden="true">{roman}</span>
        <div class="row-name">
          <h3 class="row-title"><a href="recipes/{esc(rid)}.html"><span class="visually-hidden">Plate {roman}: </span>{esc(title)}</a></h3>
          <p class="row-sub">{esc(descriptor(rec, meta))}</p>
        </div>
        <p class="row-hw">{hardware_html(rec['hardware'])}</p>
        <dl class="row-stats">{stats_html}</dl>
        <div class="row-actions">
          <button type="button" class="copy-btn" data-copy-prompt="{esc(prompt)}">{icon('copy')}<span data-copy-label aria-live="polite">Copy prompt</span><span class="visually-hidden"> for {esc(rec['name'])} on {esc(rec['hardware'])}</span></button>
          <span class="row-arrow" aria-hidden="true">{icon('right')}</span>
        </div>
      </li>""")

    filters_html = f'<button type="button" class="filter-btn is-active" data-filter="all" aria-pressed="true">All <sup>{n}</sup></button>' + "".join(
        f'<button type="button" class="filter-btn" data-filter="{key}" aria-pressed="false">{esc(label)} <sup>{counts[key]}</sup></button>'
        for key, label in HW_FILTERS
        if counts.get(key)
    )

    principles_html = "".join(
        f"""
      <li class="principle">
        <span class="principle-num">{i:02d}</span>
        <p class="principle-kicker">{kicker}</p>
        <h3>{head}</h3>
        <p>{text}</p>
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
        <p class="plate-binomial">Navis nigra.</p>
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
        <p class="section-kicker">Index of Plates <span aria-hidden="true">&middot;</span> I&ndash;{ROMAN[n - 1]}</p>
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

    <ol class="plate-ledger" aria-label="Recipe plates">{"".join(rows_html)}
    </ol>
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
    engine = rec.get("engine")  # set on plates from catalog.local.json; None for a vLLM-Moet recipe
    repo_base = f"{rec.get('repo_url', MOET_REPO)}/blob/main"
    prefix = "../" * depth
    title, _detail = split_name(rec["name"])

    hb_html = "".join(
        f"""
      <div class="hb-metric">
        <dt class="hb-label">{esc(lbl)}</dt>
        <dd class="hb-value">{esc(val)}</dd>
        <dd class="hb-sub">{esc(sub)}</dd>
      </div>"""
        for lbl, val, sub in meta["hb_metrics"]
    )

    notes_html = "\n".join(f"<li>{n}</li>" for n in meta["notes"])
    hf_html = "<br>".join(
        f'<a href="https://huggingface.co/{esc(m["repo"])}" target="_blank" rel="noopener">{esc(m["repo"])}</a>'
        f' <span class="dim">({esc(m.get("size") or str(m["size_gb"]) + " GB")})</span>'
        for m in rec["hf_models"]
    )
    req = rec["host_requirements"]

    # What differs between a vLLM-Moet recipe (a container) and an engine built on the host:
    # the two commands under the prompt, the names of the source documents, the manifest.
    if engine:
        inst = rec["install"]
        checks = [(k, cmd) for k, cmd in inst["checks"]]
        doc_labels = ("Quick start", "Architecture", "Engineering report")

        def per_profile(key: str) -> str:
            return "<br>".join(f'{esc(p[key])} <span class="dim">({esc(p["label"])})</span>' for p in req["profiles"])

        manifest = [
            ("Hardware", esc(rec["hardware"])),
            ("Engine", f'<a href="{esc(rec["release_url"])}" target="_blank" rel="noopener">{esc(engine)} {esc(rec["engine_version"])}</a>'
                       f' <span class="dim">(build from <code>{esc(inst["branch"])}</code>)</span>'),
            ("Install", f'<code>{esc(inst["command"])}</code>'),
            ("Hugging Face", hf_html),
            ("Memory", per_profile("mac_ram")),
            ("Free disk", per_profile("disk")),
            ("System", f'{esc(inst["os"])} &middot; {esc(inst["toolchain"])}'),
            ("Licence", esc(rec["license"])),
        ]
    else:
        p2p_txt = "Required" if req.get("p2p_required") else "Not required (single GPU)"
        if req.get("rtx_p2p_note"):
            p2p_txt += f" · {req['rtx_p2p_note']}"
        checks = [
            ("Pre-flight", f"python3 tools/moet_preflight.py {rid}"),
            ("Verify", f"python3 tools/moet_verify.py {rid} --url <url>"),
        ]
        doc_labels = ("Agent runbook", "Technical reference", "Benchmark record")
        docker = rec["docker"]
        ghcr_cell = f'<code>{esc(docker["ghcr_image"])}</code>'
        if not docker.get("ghcr_published", True):
            ghcr_cell += ' <span class="dim">(pending upload &mdash; build locally)</span>'
        manifest = [
            ("Hardware", esc(rec["hardware"])),
            ("GHCR image", ghcr_cell),
            ("Dockerfile", f'<a href="{repo_base}/{esc(docker["dockerfile"])}" target="_blank" rel="noopener">{esc(docker["dockerfile"])}</a>'),
            ("Launcher", f'<a href="{repo_base}/{esc(docker["launcher"])}" target="_blank" rel="noopener">{esc(docker["launcher"])}</a>'),
            ("Hugging Face", hf_html),
            ("Host RAM", f'{esc(req["min_ram_gb"])} GiB min &middot; {esc(req["recommended_ram_gb"])} GiB recommended'),
            ("Free disk", f'&ge; {esc(req["disk_gb"])} GB'),
            ("PCIe P2P", esc(p2p_txt)),
            ("Driver", esc(req.get("driver_min", "590.x+"))),
        ]
    checks_html = "\n        ".join(f"<span><b>{esc(k)}</b> <code>{esc(cmd)}</code></span>" for k, cmd in checks)
    docs_html = "\n      ".join(
        f'<a href="{repo_base}/{esc(rec[key])}" target="_blank" rel="noopener">{label} {icon("out")}</a>'
        for label, key in zip(doc_labels, ("recipe_doc", "reference_doc", "latest_benchmark"))
    )
    manifest_html = "\n        ".join(f'<tr><th scope="row">{k}</th><td>{v}</td></tr>' for k, v in manifest)

    topo_art = plates["topologies"][meta["topology"]]
    coords_html = "<br>".join(esc(line) for line in [rec["hardware"], *meta["coords"].split("\n")])

    prev_rec = recipes[idx - 1] if idx > 0 else None
    next_rec = recipes[idx + 1] if idx + 1 < len(recipes) else None
    nav_left = (
        f'<a href="{prefix}recipes/{esc(prev_rec["id"])}.html">{icon("left")}<span><small>Plate {ROMAN[idx - 1]}</small>{esc(prev_rec["name"])}</span></a>'
        if prev_rec
        else f'<a href="{prefix}index.html#plates">{icon("left")}<span><small>Index</small>All plates</span></a>'
    )
    nav_right = (
        f'<a href="{prefix}recipes/{esc(next_rec["id"])}.html"><span><small>Plate {ROMAN[idx + 1]}</small>{esc(next_rec["name"])}</span>{icon("right")}</a>'
        if next_rec
        else f'<a href="{prefix}index.html#plates"><span><small>Index</small>Back to the archive</span>{icon("right")}</a>'
    )

    body = f"""
  <nav class="crumb" aria-label="Breadcrumb">
    <a href="{prefix}index.html">The Pirate Lab</a><span aria-hidden="true">/</span><a href="{prefix}index.html#plates">Plates</a><span aria-hidden="true">/</span><span aria-current="page">Plate {roman}</span>
  </nav>

  <section class="monograph-plate recipe-plate" aria-labelledby="plate-title">
    <header class="plate-head">
      <div class="plate-title-group">
        <p class="plate-kicker">Recipe Monograph <span aria-hidden="true">&middot;</span> Plate {roman}</p>
        <h1 class="plate-title" id="plate-title">{esc(title)}</h1>
        <p class="plate-binomial">{esc(descriptor(rec, meta))}</p>
      </div>
      <p class="plate-coords">{coords_html}</p>
    </header>

    <dl class="herobox-metrics">{hb_html}
    </dl>

    <div class="prompt-folio">
      <div class="prompt-head">
        <p class="prompt-title">Agent deployment prompt <span>Paste into Cursor, Claude Code or Codex</span></p>
        <button type="button" class="copy-btn copy-btn--solid" data-copy-prompt="1" data-copy-target="agent-prompt-text">{icon('copy')}<span data-copy-label aria-live="polite">Copy prompt</span></button>
      </div>
      <pre class="prompt-body" id="agent-prompt-text" tabindex="0">{esc(prompt)}</pre>
      <div class="prompt-foot">
        {checks_html}
      </div>
    </div>

    <p class="quality-gate"><span>Quality gate</span>{esc(rec['headline']['quality_gate'])}</p>

    <nav class="plate-links" aria-label="Source documents">
      {docs_html}
    </nav>

    <footer class="plate-colophon">
      <span>{esc(rec['arch'].upper())}</span>
      <span>The Pirate Lab Archive</span>
      <span>Plate {roman}</span>
    </footer>
  </section>

  <section class="detail-grid">
    <article class="ledger-box">
      <h2>What makes this plate fast</h2>
      <ul class="notes-list">
        {notes_html}
      </ul>
      <figure class="specimen">
        <pre class="topo-art" aria-hidden="true">{topo_art}</pre>
        <figcaption>Fig. {roman} &mdash; hardware topology specimen</figcaption>
      </figure>
    </article>

    <aside class="ledger-box" aria-label="Artifact and host manifest">
      <h2>Artifact &amp; host manifest</h2>
      <table class="spec-table">
        {manifest_html}
      </table>
    </aside>
  </section>

  <nav class="plate-nav" aria-label="Plate pagination">
    {nav_left}
    {nav_right}
  </nav>
"""
    return render_shell(
        f"Plate {roman}: {rec['name']} — The Pirate Lab",
        rec.get("summary")
        or f"{rec['name']} on {rec['hardware']}: {rec['headline']['decode_c1']}. Copy-paste agent deployment prompt backed by vLLM-Moet.",
        body,
        depth=depth,
        canonical=rec.get("blog_url") or f"https://thepiratelab.com/recipes/{rid}",
        page="recipe",
    )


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
    <p class="plate-binomial">Navis nigra.</p>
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
    clash = {rec["id"] for rec in catalog["recipes"]} & {rec["id"] for rec in local["recipes"]}
    if clash:
        raise SystemExit(f"catalog.local.json repeats ids of the vLLM-Moet catalog: {sorted(clash)}")
    catalog["recipes"] = catalog["recipes"] + local["recipes"]
    unknown = [rec["id"] for rec in catalog["recipes"] if rec["id"] not in RECIPE_META]
    if unknown:
        raise SystemExit(f"no RECIPE_META entry for: {unknown}")

    # The feed at the site root, for direct API / blog access. It is written the way the vLLM-Moet
    # file is (2-space indent, UTF-8), so that part of it stays byte-for-byte what upstream publishes.
    with open(os.path.join(SITE_DIR, "catalog.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")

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

    # Source page for the social preview image
    os.makedirs(os.path.join(SITE_DIR, "previews"), exist_ok=True)
    with open(os.path.join(SITE_DIR, "previews", "og.html"), "w", encoding="utf-8") as fh:
        fh.write(build_social_card(plates))

    print(f"Built thepiratelab.com in {SITE_DIR}: index.html + {len(recipes)} recipe plates (flat + clean URLs)")


if __name__ == "__main__":
    main()
