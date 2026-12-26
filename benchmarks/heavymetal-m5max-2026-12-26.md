# HeavyMetal on an Apple M5 Max: Dory2.0-4B and Edge0-8B-A1B over live HTTP (26 December 2026)

Decode speed of the two models the HeavyMetal documents give no multi-stream figure for
(Dory2.0-4B) or no decode figure at all (Edge0-8B-A1B), measured for their plates on
[thepiratelab.com](https://thepiratelab.com). Raw results: `heavymetal-m5max-2026-12-26.jsonl`
(one line per configuration, every round in it); the client: `bench_http.py`, in this directory.

## Setup

- **Machine:** Apple M5 Max, 128 GB unified memory, 40 GPU cores, macOS 27.2.1. On battery, macOS
  power mode *High Power*, Low Power Mode off. Every measured round started with the daemon
  reporting a nominal thermal state.
- **Engine:** HeavyMetal 0.4.0, the daemon as installed by `scripts/install.sh` (`hm serve` under
  its LaunchAgent), `hm doctor` clean, Metal working set 117.2 GiB.
- **Models, as the daemon has them registered:** `dory2-4b` (`thepiratelab/Dory2.0-4B-HMQ`, 5b6b,
  3.36 GiB: 4 slots, 262,144-token window, Q8_0 KV, `loop_draft` on, two loops by default) and
  `edge0-8b-a1b` (`thepiratelab/Edge0-8B-A1B-HMQ`, 4-bit, 4.17 GiB: 16 slots, 131,072-token window).
- **Requests:** `POST /v1/chat/completions`, streaming, one user prompt of 39 to 52 tokens per
  stream (sixteen different prompts, rotated so that no round repeats another), `max_tokens` 512
  for Dory2.0-4B and 1,024 for Edge0-8B-A1B; every reply ran to that length (one stopped a token
  short). *Greedy* is `"temperature": 0`; *default request* sends no sampling parameter, which the
  daemon decodes with its defaults (temperature 1.0, top-p 0.95, top-k 20).

## Method

One discarded warm-up round, then five measured rounds per configuration; the tables give the
median and the range of the five.

- **Per-stream rate:** the tokens generated after the first chunk, divided by the time from the first
  chunk to the last. Time to first token is excluded.
- **Aggregate rate of N streams:** the tokens all N streams generated inside the window in which all
  of them were decoding (from the last stream's first chunk to the first stream's last chunk),
  divided by the length of that window. The window covered 96–100% of a round, and less with four
  Edge0-8B-A1B streams (53–95%): a stream whose text repeats is drafted far ahead by the n-gram
  drafter and finishes well before the others (one greedy stream ran at 362 tok/s beside three at
  about 200), which is also where the upper ends of the Edge0 ranges come from.
- Token counts are the daemon's own (`usage.completion_tokens`). Nearly every token arrives as a
  chunk of its own (96–100% of them); a chunk's share of the tokens is taken as its share of the
  stream's characters.
- A round counted only if no other client used the daemon while it ran (the daemon's
  `active_slots` and request counter were watched); none had to be discarded in these tables.
- Cross-check: the daemon logs a rate for every request (`tok_s=`). Summed over the streams of a
  round, those rates agree with the figures below (for example 16 Edge0 streams: 1,350–1,496 tok/s
  in the log against 1,405 and 1,491 here).

## Dory2.0-4B

Default depth (two loops), 512-token replies.

| Streams | Greedy, aggregate tok/s | range | Default request, aggregate tok/s | range |
|---:|---:|---:|---:|---:|
| 1 | **123.7** | 123.2–124.3 | **63.7** | 63.5–65.5 |
| 2 | **186.9** | 186.7–188.2 | **82.5** | 81.4–83.2 |
| 4 | **287.5** | 281.7–289.6 | **98.2** | 98.1–98.5 |

The model card's 124.6 tok/s for one greedy stream is reproduced (123.7). The one- and two-loop
burst runs only at temperature 0 and with one stream decoding; a request that samples, and every
stream of a batch, is decoded token by token.

One greedy stream at the other depths:

| Effort (loops) | 512-token replies, tok/s | range | 64-token replies, tok/s | range | Model card |
|---|---:|---:|---:|---:|---:|
| low (1) | **175.7** | 166.3–177.8 | | | 178.5 |
| high (3, `loop_draft`) | **90.7** | 88.8–94.6 | **100.1** | 97.5–106.4 | 100.4 |
| xhigh (4, `loop_draft`) | **79.2** | 71.5–82.4 | **90.8** | 85.7–99.7 | 95.3 |

The `loop_draft` figures of the model card are those of short replies; over 512 tokens the rate is
about a tenth lower at three loops and a sixth lower at four.

## Edge0-8B-A1B

1,024-token replies.

| Streams | Default request, aggregate tok/s | range | Greedy, aggregate tok/s | range |
|---:|---:|---:|---:|---:|
| 1 | **447.4** | 434.7–451.0 | **450.1** | 445.1–503.2 |
| 4 | **785.9** | 767.9–804.1 | **815.3** | 780.3–910.5 |
| 8 | **1,135.6** | 1,081.3–1,156.7 | **1,059.0** | 1,039.9–1,169.7 |
| 16 | **1,405.2** | 1,390.6–1,505.7 | **1,490.6** | 1,356.9–1,503.6 |

Sixteen is the slot count the daemon opens for this model on this Mac. With only this model loaded
and sixteen streams just served, the daemon held 7.33 GiB of GPU memory.

## Repeating it

```sh
python3 bench_http.py --model dory2-4b --streams 1,2,4 --cool --extra '{"temperature": 0}' --out results.jsonl
python3 bench_http.py --model dory2-4b --streams 1,2,4 --cool --out results.jsonl
python3 bench_http.py --model edge0-8b-a1b --streams 1,4,8,16 --max-tokens 1024 --cool --extra '{"temperature": 0}' --out results.jsonl
python3 bench_http.py --model edge0-8b-a1b --streams 1,4,8,16 --max-tokens 1024 --cool --out results.jsonl
```

`--cool` waits for a nominal thermal state before every round. The script needs a running daemon
(`hm service install`) and nothing but the Python standard library.
