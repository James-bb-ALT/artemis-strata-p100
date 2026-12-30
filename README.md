# Artemis-Strata (`artemis-strata-p100`)

**Lossless Pure-Q4 `128K` decode & prefill CUDA optimizations for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on a single NVIDIA Tesla P100 (`sm_60`, `150 W` power cap).**

Running a 95B-A7B MoE model on a 2016 Pascal datacenter GPU (16 GB HBM2, **no DP4A, no Tensor Cores**, 150 W cap) paired with quad-channel DDR4 ECC (`60.4 GB/s` AVX2 stream read) is heavily constrained by VRAM capacity (~22% of experts fit on GPU) and FP16 compute/PCIe Gen3 x16 bandwidth. **Artemis-Strata** layers 10 additive, flag-gated CUDA/C++ optimizations (`exp/03`–`exp/18`) on top of `P100-Strata-Special-Kernels` (`7d98917`) and `Niko1221/Strata` (`60ae5d1`) while maintaining **strict Pure-Q4 fidelity**:

- **`STRATA_NC_TRUNK_Q4=0`** — zero lossy 4-bit re-quantization of `Q8_0` trunk weights (`Q8_0 → Q8_P` is lossless repacking).
- **Untouched GGUF weights** — verified via SHA-256 (`artifacts/weights.sha256`).
- **Full `128K` elastic context** (`--ctx 131072 --elastic 1 --kv-init 4096`) — virtually zero short-context cost (`-0.31%` avg vs `64K`).
- **Zero reasoning truncation** — chat template, tool calling, and reasoning effort preserved intact.
- **Single-GPU `150 W` envelope** — GTX 1650 (4 GB) completely excluded from Mistral inference.

---

## Headline Verified Results

### 1. Decode — 5× Alternating Pure-Q4 A/B (`final_pureq4_20261230-141805`)
Greedy (`temp=0.0`, `seed=42`, `--ctx 65536`, `STRATA_NC_TRUNK_Q4=0`), comparing legacy Dec29 baseline (`SLICE=512, d=2, eprof=0, 128K draft vocab`) vs `exp/15` (`eefac48`):

| Category | `N` | Baseline A (tok/s) | **Artemis-Strata B (tok/s)** | **TG Δ%** | **PP Δ%** | Pass |
|---|---:|---:|---:|---:|---:|---|
| **`code_new`** | 10 | 51.23 | **72.50** | **`+41.52%`** | -1.41% | — |
| **`prose`** | 5 | 46.73 | **65.58** | **`+40.34%`** | -1.65% | — |
| **`reasoning`** | 5 | 55.26 | **74.96** | **`+35.65%`** | -2.71% | — |
| **`pt_br`** | 5 | 53.65 | **71.84** | **`+33.90%`** | -1.20% | — |
| **`code_edit`** | 5 | 61.66 | **80.11** | **`+29.92%`** | +0.10% | — |
| **`tool_call`** | 5 | 69.85 | **77.77** | **`+11.34%`** | -2.53% | **5/5** |
| **`ctx_32k`** (`pp=46,230`) | 2 | 69.68 | **75.22** | **`+7.95%`** | **`+46.56%`** | **2/2** |
| **`ctx_4k`** (`pp=5,797`) | 5 | 76.21 | **77.84** | **`+2.14%`** | **`+47.72%`** | **5/5** |

Sampled `temp=1.0` (seeds `42+137`): `code_edit 77.66` | `code_new 72.89` | `reasoning 74.23` | `pt_br 70.72` | `prose 67.20` | `tool_call 76.22 (2/2)` | `ctx_4k 78.75 (2/2)`.

### 2. Prefill-Only Optimization — Alternating A/B (`pf_final_ab_20261230-175552`)
Stacking `exp/16`–`exp/18` (`15eedb0`) on top of `exp/15` (`--ctx 131072 --elastic 1`, **`0` extra VRAM**, **zero decode regression** — `T ≤ 15` untouched):

| Context | Actual `pp` | `exp/15` Baseline (TTFT) | **`exp/18` Final (TTFT)** | **PP Δ%** | **Δ TTFT** | 3-Needle |
|---|---:|---:|---:|---:|---:|---|
| **`4K`** | 4,035 | 608.55 (6.70s) | **620.70 (6.57s)** | **`+2.00%`** | `-0.13s` | **2/2 (3/3)** |
| **`32K`** | 32,860 | 584.90 (56.28s) | **618.80 (53.20s)** | **`+5.80%`** | **`-3.08s`** | **2/2 (3/3)** |
| **`64K`** | 64,235 | 550.70 (116.95s) | **596.80 (107.94s)** | **`+8.37%`** | **`-9.01s`** | **2/2 (3/3)** |
| **`124K`** | 124,510 | 494.40 (252.38s) | **554.00 (225.29s)** | **`+12.06%`** | **`-27.09s`** | **1/1 (3/3)** |

> Compared to the original `SLICE=512` baseline (`347–374 tok/s`), prefill improved **`+60%` to `+78%`** across `4K–64K`.
> In the `3×` alternating decode check during `pf_final_ab`, zero regression was confirmed (`code_edit 77.70→80.64`, `code_new 74.39→76.66`, `prose 67.64→71.87`, `pt_br 72.70→75.10`, `reasoning 76.53→81.70`, `tool_call 77.29→82.78`; `A1_dec` started cooler due to boost/thermal variance, so we report this strictly as **zero regression**).

### 3. `128K` Elastic Context & Quality Gates (`G0–G6`)
- **`64K` vs `128K` (`ctx_64k_128k_20261230-150234`):** `114/512 → 113/512` VRAM slots (`-1` slot/MoE, `+0.01 GiB` static), **`-0.31%`** average delta on short workloads (`79.06 → 78.81 tok/s`). At `124,575` tokens: `64.05 tok/s` sustained decode, conversation-cache park in `843.6 ms` (`1.47 GB` host RAM).
- **Gate G2 (90 official unit-tested tasks: 45 HumanEval + 45 MBPP):**
  - Final `exp/18` (`max_tokens=2048`): **`86/90 (95.56%)`** (`HE 44/45`, `MBPP 42/45`, **`331.79s` wall time**).
  - Phase 2 A/B (`max_tokens=1024`): `A=87/90 (616.42s)` vs `B=86/90 (485.63s, -21.2% G6 wall time!)`; both lost tasks (`HumanEval/81`, `MBPP/165`) hit the `1024` token cap and passed `2/2` when rechecked at `max_tokens=2048`.
- **Gate G4 (Resources):** `PCIe Gen3 x16`, `io_read_bytes_delta=0`, `majflt_delta=0`, `133.5–137.9 W` avg (`≤ 150 W` cap), `70–72 °C` peak, `~71 GiB` RAM free.
- **Gate G5 (30-min Soak @ `--ctx 131072 --elastic 1`):** **`61/61 (100%)`** — `16/16` 3-Needle (`3/3` in `content` at `4K/32K/64K/124K`), `15/15` tool calls, `15/15` streaming cancels, `15/15` code resumes, `0` CUDA errors/OOM/NaNs/leaks.

---

## What We Changed (`b0eee98..15eedb0`)

All 17 commits are preserved individually under [`patches/commits/`](patches/commits/) and combined into [`patches/artemis-strata-p100-full.patch`](patches/artemis-strata-p100-full.patch) (cleanly applies to `b0eee98`):

### Kept in Production
| Commit | Flag | Summary |
|---|---|---|
| `exp/03` (`a65d3d9`) | `STRATA_NC_HTTP_SLICE=2048` | Raises HTTP prefill slice above 512 (`+47%` prefill). |
| `exp/05` (`8f3f06c`) | *(always on)* | Graceful `SIGTERM`/`SIGINT` shutdown + 20 init threads (`-40%` load time: `30s → 18.2s`). |
| `exp/08` (`c130e3c`) | `STRATA_NC_EPROF_SAVE=0` | Locks curated coding expert profile (`nemochonk-code-clean.eprof`) against runtime drift. |
| `exp/10` (`41b066b`) | `STRATA_NC_MTP_TOPK=6`, `MTP_SLOTS=32` | Draft-only tighter top-k & fewer MTP VRAM slots (`110 → 114/512` main; target 100% lossless). |
| `exp/11` (`6cfda26`) | `STRATA_NC_DUAL_EMA=1`, `PIN=0.25`, `HYST=1.15` | Antchonk-inspired Dual-EMA adaptive expert cache (64/600-token windows, routing unchanged). |
| `exp/13` (`b4cf41d`) | `STRATA_NC_Q8P_PERSISTENT=2` | Scream-P100 persistent-grid `k_q8p_mvTg` with FP32 `q8w` `fmaf` (`gdp -15.6%`, `shared -16.2%`, `verify_head -16.1%`). |
| `exp/15` (`eefac48`) | `STRATA_NC_DRAFT_HEAD_PERS=2` | Persistent shared-memory FP32 `q8w` indexed GEMV for `draft_head`. |
| `exp/16` (`f13aaa4`) | `STRATA_NC_MQA_PF_OPT=2` | Prefill-only (`T≥16, n_splits=1`) `TILE=16` online-softmax MQA16 attention + `exp2f` (`2×` fewer barriers). |
| `exp/17` (`7102014`) | `STRATA_NC_DSA_HGEMM=1` | Prefill-only tiled `cublasHgemm` Lightning Indexer reusing `d_fp8_deq` (`0` extra VRAM, `4×` less HBM2 read). |
| `exp/18` (`15eedb0`) | `STRATA_NC_DSA_KTILE=32768`, `COL_DEQ_OPT=1` | 32K K-tile fits in `d_fp8_deq` (`dsa @ 64K: 1,298 → 870 ms, -33%`) + 4-way 96-thr col-major MXFP4 dequant (`0` idle warps). |

### Notable Rejected Experiments (Documented in `EXPERIMENTS.md`)
- **`STRATA_NC_GDP_WY=1`** (FP32 & FP16): slower on P100 (`gdp 930 → 1,075 / 1,189 ms` — no Tensor Cores).
- **`STRATA_NC_DSA_HIST11=1`**: slower (`dsa 1,224 → 1,874 ms` — 160 serial launches/layer).
- **`exp/12` `hi4+lo4` 2-pass head**: slower (`verify_head 1.86 → 3.20 ms`, `-8.8%` decode).
- **`exp/19` `STRATA_NC_PREFILL_THREADS=20/24/32`**: hurt decode (`76 → 67 tok/s`) from extra worker wakeups; omitted from winning build (`exp/18`).
- **`exp/07` `SHARED_SPARSE_W2=1`**: `-27.6%` decode.
- **`--chunk 4096 --slice 4096`**: opt-in trade-off only (`+8.5%` prefill, but `-6` VRAM slots and `-1.0%` decode).

---

## Hardware Roofline (`nsys` 16K Prefill)
Once `exp/16`–`exp/18` cut `dsa` by **`-33%`**, remaining bottlenecks are hard physical limits of a single 150 W Tesla P100:
1. **FP16 Compute (no Tensor Cores):** `maxwell_hgemm_*` accounts for **`60%`** of GPU kernel time (`15.84s` @ `16K`), running at **`~14.5 TFLOPS`**.
2. **PCIe Gen3 x16 Bandwidth:** cold expert H2D DMA = **`3.07s`** (`11,298 × 272 µs` ≈ **`12.3 GB/s`**).
3. **VRAM Capacity:** `113/512` experts/layer (`22.1%`) fit in 16 GB HBM2; remaining `35–42%` routed hits stream from DDR4 ECC (`60.43 GB/s`).

Crossing **100+ tok/s** sustained Pure-Q4 code generation requires a second P100 (peer offload), higher CPU memory bandwidth (DDR5 / dual-socket), or a higher-acceptance speculative drafter (e.g., trained DFlash2).

---

## Repository Layout
```text
artemis-strata-p100/
├── patches/
│   ├── artemis-strata-p100-full.patch   # Combined diff (b0eee98..15eedb0)
│   └── commits/                         # Individual git format-patch series (exp/02..exp/18)
├── artifacts/
│   ├── draft_vocab_tekken_64k.bin       # Lossless 64K draft vocab (257 KiB)
│   ├── nemochonk-code-clean.eprof       # Locked coding expert profile (113 KiB)
│   └── weights.sha256                   # SHA-256 checksums for model & MTP GGUFs
├── config/
│   ├── run-strata-mistral.sh            # Exact production launch script (sanitized)
│   ├── strata-mistral.service.example   # systemd unit template
│   ├── litellm-mistral-dory.example.yaml
│   └── claude-code-settings.example.json
├── scripts/
│   └── build-sm60.sh                    # Reproducible CUDA 12.9 sm_60 build script
├── harness/                             # Reproducible G0–G6 benchmark & soak scripts
├── licenses/                            # Verbatim upstream license texts
├── BENCHMARKS.md                        # Full Phase 1–3 tables & telemetry
├── EXPERIMENTS.md                       # Ablation, rejected runs & roofline analysis
├── THIRD_PARTY_NOTICES.md               # Upstream credits & commit pins
└── LICENSE                              # MITNC-1.0 (inherited flow-down)
```

---

## Quickstart

### 1. Build for Tesla P100 (`sm_60`, CUDA 12.9)
```bash
chmod +x scripts/build-sm60.sh
./scripts/build-sm60.sh
```

### 2. Verify Weights & Launch
```bash
sha256sum -c artifacts/weights.sha256
export CUDA_VISIBLE_DEVICES="<P100_GPU_UUID>"
./config/run-strata-mistral.sh
```

### 3. Connect Claude Code via LiteLLM (Optional)
See [`config/litellm-mistral-dory.example.yaml`](config/litellm-mistral-dory.example.yaml) and [`config/claude-code-settings.example.json`](config/claude-code-settings.example.json) (maps Opus/Sonnet → `mistral-nano` and Haiku/subagents → `dory-worker`).

### 4. Reproduce Benchmarks
See [`harness/README.md`](harness/README.md).

---

## License & Attribution
This repository contains derivative modifications of **`zzzprojectpage/P100-Strata-Special-Kernels`** (`MIT + NO CLAUDE License`, `MITNC-1.0`), which carries a mandatory flow-down clause (Section 1). Accordingly, this repository is distributed under [`LICENSE`](LICENSE) verbatim. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full attribution of `Niko1221/Strata`, `Megla123/Scream-P100`, `junkgpulab/404-engine`, and `Makdok/antchonk`.
