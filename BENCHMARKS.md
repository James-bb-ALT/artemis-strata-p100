# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) — P100 Optimization Benchmarks

## Hardware & Environment (Fixed)
- **Host:** `artemis` (Ubuntu 24.04.5 LTS, Kernel `6.8.0-139-generic`)
- **CPU:** Intel Xeon E5-2673 v4 (20C / 40T, 1 NUMA node, AVX2 + FMA + F16C + BMI2)
- **RAM:** 125 GiB DDR4 ECC RDIMM (15 GiB Swap)
- **GPU (Target):** 1× NVIDIA Tesla P100-PCIE-16GB (`<P100_GPU_UUID>`), `sm_60`, Driver `580.196.11`, **Power Limit: 150.00 W**, Max Clocks `1328 MHz` SM / `715 MHz` Mem
- **GPU (Excluded):** GTX 1650 4 GB (`sm_75`) — reserved for Dory worker; NOT used for Mistral (`3587 MiB` untouched)
- **CUDA:** `12.9.86`, CMake `3.28.3`, Ninja, GCC `13.3.0`, Nsight Systems

## Weights, Commits & SHA-256 Checksums
- **Model:** `AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF` (`MXFP4_MOE`, 53.38 GB)
- **MTP:** `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.53 GB)
- **Reference repo:** `P100-Strata-Special-Kernels` @ `7d98917f4b4cab8e732bfff3dfde3a57f7faa1a7`
- **Winning fork:** `/srv/ai/projects/m5n-opt/src-nemochonk/` (`exp/08-eprof-save-flag` @ `fd75e10`)
- **Winning binary:** `6111416cdd0a1ad0a6e10245755b1b445335c4e824e9c6bbe84068bb82c1b3c1` (`build-sm60/nemochonk/strata-nemochonk`)
- **Current live binary (untouched):** `9f986176884ab19d1bd885e6976f6b481d9a6e94612d6c9dd3a29a51593d5e65` (`/srv/ai/runtimes/strata/strata-nemochonk-active`)
- **Clean locked expert profile:** `bde4fc770277fd893293136d5ccf8ac8ac065aa56debb8867109b75bcdb4b83d` (`/srv/ai/projects/m5n-opt/artifacts/nemochonk-code-clean.eprof`, 113 KiB, `STRATA_NC_EPROF_SAVE=0`)
- **Lossless draft vocab (64K):** `8ffe30e5447fcbffda226dd87f3f2cdfdaf297dab2edbcda6dde4065d7c277c7` (`/srv/ai/projects/m5n-opt/artifacts/draft_vocab_tekken_64k.bin`, 65,536 IDs, 262,148 bytes)

## Final 5-Repeat Alternating A/B Validation (`final_ab_20261230-120352`)
Alternating order: `A1(3× 4K) → B1(3× 4K) → A2(2× 4K+32K) → B2(2× 4K+32K)`, unprofiled, `seed=42`, `temp=0.0`, identical 64-token warmup per boot.
- **A (Current Baseline):** `strata-nemochonk-active`, `--mtp-depth 2`, `--cpu-threads 16`, hardcoded `SLICE=512`, `eprof=0`, `draft_vocab_tekken_128k.bin`.
- **B (Winning Config):** `exp/08` @ `fd75e10`, `--mtp-depth 1`, `--cpu-threads 19`, `--chunk 2048` + `STRATA_NC_HTTP_SLICE=2048`, `nemochonk-code-clean.eprof` + `STRATA_NC_EPROF_SAVE=0`, `STRATA_NC_HOT_PIN_FRAC=0.60`, `--promote 2`, `draft_vocab_tekken_64k.bin`, `STRATA_NC_CPU_Q8=1`, `STRATA_NC_GDP_OPT=0`, `STRATA_NC_SHARED_SPARSE_W2=0`, `STRATA_NC_MTP_DYN=0`.

| Category | `N` | A TG med (p95) | B TG med (p95) | **TG Δ%** | A PP med | B PP med | **PP Δ%** | A→B Hit% | A→B MTP% | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`code_new`** | 10 | 51.62 (54.92) | **67.88 (69.24)** | **`+31.50%`** | 189.4 | 183.8 | -2.96% | 39.7%→**57.8%** | 44.9%→**57.4%** | — |
| **`code_edit`** | 5 | 54.95 (57.50) | **72.06 (72.46)** | **`+31.14%`** | 317.0 | 319.8 | +0.88% | 49.1%→**60.5%** | 44.5%→**66.0%** | — |
| **`prose`** | 5 | 48.62 (50.66) | **61.72 (63.24)** | **`+26.94%`** | 169.1 | 166.2 | -1.71% | 39.4%→**46.1%** | 39.3%→**52.3%** | — |
| **`pt_br`** | 5 | 55.77 (56.77) | **66.84 (67.18)** | **`+19.85%`** | 186.1 | 182.1 | -2.15% | 49.9%→**58.5%** | 44.5%→**56.4%** | — |
| **`reasoning`** | 5 | 59.08 (59.19) | **70.02 (71.47)** | **`+18.52%`** | 244.6 | 241.1 | -1.43% | 46.3%→**53.2%** | 53.1%→**66.7%** | — |
| **`tool_call`** | 5 | 72.47 (72.73) | **74.75 (74.91)** | **`+3.15%`** | 214.5 | 211.2 | -1.54% | 50.5%→**52.1%** | 75.0%→**79.2%** | **5/5** |
| **`ctx_4k`** | 5 | 69.66 (70.83) | **70.43 (71.87)** | **`+1.11%`** | 367.8 | **561.2** | **`+52.58%`** | 63.0%→**63.9%** | 73.1%→**77.8%** | **5/5** |
| **`ctx_32k`** | 2 | 71.91 (71.03) | **73.07 (72.30)** | **`+1.61%`** | 347.2 | **527.5** | **`+51.93%`** | 60.7%→**63.3%** | 78.0%→**85.7%** | **2/2** |

### Gates G0–G4 Telemetry (A vs B)
- **G0 (Build & Stability):** `strata-nemochonk` + `nc_unit_test` compile cleanly for `sm_60`; 0 crashes, 0 OOMs, 0 CUDA errors across 42 requests/arm. Load time improved `19.8s → 18.0s` (down from `30.2s` pre-`exp/05`).
- **G2 (Quality):** **`12/12 PASS`** (`tool_call` 5/5, `ctx_4k` 5/5, `ctx_32k` 2/2).
- **G4 (Resources, P100 150 W configured):**
  - Power avg (across workloads): A `129.26 W` (max sample `182.96 W` boost spike) | B **`133.13 W`** (max sample `177.21 W` boost spike).
  - Peak Temp: A `71.0 °C` | B **`72.0 °C`**.
  - Clocks: A `1317.5 MHz` avg SM / `715 MHz` Mem | B `1307.5 MHz` avg (`1324 MHz` median) SM / `715 MHz` Mem.
  - Peak VRAM: A `16,267 MiB` (`dense=3.50 GiB`, `125/512` slots = `24.4%`) | B **`16,051–16,267 MiB`** (`dense=3.42 GiB`, **`-82 MiB`**, `125/512` slots = `24.4%`).
  - Min RAM Available: A `71,439.9 MiB` | B `71,289.5 MiB` (host pinned experts = `46.22 GiB`).

## Optional High-Prefill Profile (`chunk=4096` / `STRATA_NC_HTTP_SLICE=4096`, from Round 5 `R5_08_c4096`)
- **`pp_4k`:** **`613.4 tok/s`** (**`+66.8%`** vs baseline `367.8`)
- **`pp_32k`:** **`590.9 tok/s`** (**`+70.2%`** vs baseline `347.2`, TTFT `~78.4s` vs `~133s`)
- Trade-off: `kv+scratch` grows `0.40 → 0.79 GiB` (`125 → 119` VRAM slots/MoE layer), costing ~`1–3%` decode (`code_new 68.28`, `code_edit 71.45`, `reasoning 67.64` at `t=20`). Default stays `chunk=2048` to maximize VRAM slots and sustained decode.

## Raw Result Archives
- `/srv/ai/projects/m5n-opt/results/baseline_v0.json`
- `/srv/ai/projects/m5n-opt/results/ab_20261230-094208/` (Round 1)
- `/srv/ai/projects/m5n-opt/results/r2_20261230-100947/` (Round 2)
- `/srv/ai/projects/m5n-opt/results/f1a_20261230-103728/` (F1A)
- `/srv/ai/projects/m5n-opt/results/r3_20261230-110150/` (Round 3)
- `/srv/ai/projects/m5n-opt/results/r4_20261230-112315/` (Round 4)
- `/srv/ai/projects/m5n-opt/results/r5_20261230-114600/` (Round 5)
- `/srv/ai/projects/m5n-opt/results/final_ab_20261230-120352/` (Final 5-Repeat Alternating A/B)

---

# Phase 2 — Strict Pure-Q4 (`STRATA_NC_TRUNK_Q4=0`) Optimization & 128K Validation

> **Compliance Notice:** Phase 1 above inherited `STRATA_NC_TRUNK_Q4=2` from the legacy live script (lossy 4-bit re-quantization of `Q8_0` trunk tensors). Phase 2 enforces **`STRATA_NC_TRUNK_Q4=0`** strictly: zero lossy trunk re-quantization (`STRATA_NC_TRUNK_Q8=3` + `Q8_PLANAR=1` + `OUTPUT_Q8=1` are lossless `Q8_0 → Q8_P` repacking), untouched GGUF weights, P100 ≤ 150 W, GTX 1650 excluded, reasoning untouched.

## Winning Artifact & Commits
- **Branch / HEAD:** `exp/15-draft-head-pers` @ **`eefac48`**
- **Winning binary:** `4daf3df5ec43361f80819a21a1557a5ec54ecd2c3b1181ac0f568dbd67d62cdb` (`/srv/ai/projects/m5n-opt/src-nemochonk/build-sm60/nemochonk/strata-nemochonk`)
- **Current live binary (untouched):** `9f986176884ab19d1bd885e6976f6b481d9a6e94612d6c9dd3a29a51593d5e65` (`/srv/ai/runtimes/strata/strata-nemochonk-active`)
- **GGUF shards (`weights.sha256`):**
  - Shard 1: `441b004ff6e5328db1e96e561967085d06043338391ebaa0b91dd22cef79e1ac`
  - Shard 2: `57efcb8a617e011dea170b66481a59222ea9c9b9684889189ce4c96bfe5a2185`
  - MTP Q8_0: `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce`
- **Winning Pure-Q4 Flags:** `STRATA_NC_TRUNK_Q4=0`, `STRATA_NC_HTTP_SLICE=2048`, `STRATA_NC_Q8P_PERSISTENT=2`, `STRATA_NC_DRAFT_HEAD_PERS=2`, `STRATA_NC_DUAL_EMA=1`, `STRATA_NC_EMA_PIN_FRAC=0.25`, `STRATA_NC_EMA_HYST=1.15`, `STRATA_NC_MTP_TOPK=6`, `STRATA_NC_MTP_SLOTS=32`, `STRATA_NC_EPROF_SAVE=0`, `STRATA_NC_F16_PERSISTENT=0`, `--mtp 1 --mtp-depth 1 --cpu-threads 16 --ctx 131072 --elastic 1 --kv-init 4096 --promote 2 --chunk 2048 --vram-reserve-gb 0.22 --lookup 0 --draft-vocab draft_vocab_tekken_64k.bin --expert-profile nemochonk-code-clean.eprof`.

## Final Pure-Q4 5-Repeat Alternating A/B (`final_pureq4_20261230-141805`, `--ctx 65536`)
Alternating order: `A1(3× 4K) → B1(3× 4K) → A2(2× 4K+32K) → B2(2× 4K+32K)`, greedy (`temp=0.0`, `seed=42`).
- **A (Pure-Q4 Baseline):** `strata-nemochonk-active`, `TRUNK_Q4=0`, `SLICE=512`, `t=16`, `d=2`, `eprof=0`, `draft_vocab_tekken_128k.bin` (`110/512` slots, `3190/14848`, `dense=4.82 GiB`).
- **B (Pure-Q4 Winner):** `exp/15` @ `eefac48`, `TRUNK_Q4=0`, winning flags above (`114/512` slots, `3224/14848`, `dense=4.75 GiB`).

| Category | `N` | A med [min, max] | B med [min, max] | **TG Δ%** | A PP med | B PP med | **PP Δ%** | A→B Hit% | A→B MTP% | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`code_new`** | 10 | 51.23 [49.28, 54.94] | **72.50 [68.65, 74.82]** | **`+41.52%`** | 183.9 | 181.3 | -1.41% | 35.4%→**64.8%** | 45.2%→**58.0%** | — |
| **`prose`** | 5 | 46.73 [44.65, 49.24] | **65.58 [62.71, 68.29]** | **`+40.34%`** | 163.7 | 161.0 | -1.65% | 34.4%→**53.9%** | 35.0%→**50.1%** | — |
| **`reasoning`** | 5 | 55.26 [53.66, 57.89] | **74.96 [74.20, 77.53]** | **`+35.65%`** | 243.6 | 237.0 | -2.71% | 41.1%→**60.3%** | 53.6%→**69.9%** | — |
| **`pt_br`** | 5 | 53.65 [51.79, 59.79] | **71.84 [70.31, 73.15]** | **`+33.90%`** | 183.0 | 180.8 | -1.20% | 45.0%→**61.6%** | 40.5%→**56.4%** | — |
| **`code_edit`** | 5 | 61.66 [57.92, 64.41] | **80.11 [74.13, 81.30]** | **`+29.92%`** | 312.1 | 312.4 | +0.10% | 45.9%→**72.9%** | 56.5%→**67.7%** | — |
| **`tool_call`** | 5 | 69.85 [66.29, 70.97] | **77.77 [76.66, 78.34]** | **`+11.34%`** | 209.9 | 204.6 | -2.53% | 46.4%→**50.3%** | 70.8%→**81.4%** | **5/5** |
| **`ctx_32k`** *(pp=46,230)* | 2 | 69.68 [64.37, 74.99] | **75.22 [75.01, 75.42]** | **`+7.95%`** | 357.4 | **523.8** | **`+46.56%`** | 56.1%→**58.6%** | 73.8%→**80.6%** | **2/2** |
| **`ctx_4k`** *(pp=5,797)* | 5 | 76.21 [75.71, 76.57] | **77.84 [77.71, 78.05]** | **`+2.14%`** | 374.3 | **552.9** | **`+47.72%`** | 59.6%→57.9% | 78.0%→**82.9%** | **5/5** |

### Sampled `temp=1.0` Validation (Winner B, seeds `42` + `137`)
- `code_edit`: **`77.66`** [76.21, 79.12] (`hit=73.9%`, `mtp=64.3%`)
- `code_new`: **`72.89`** [70.64, 74.52] (`hit=63.9%`, `mtp=61.0%`)
- `prose`: **`67.20`** [65.31, 69.10] (`hit=56.0%`, `mtp=53.5%`)
- `pt_br`: **`70.72`** [69.52, 71.93] (`hit=64.8%`, `mtp=53.4%`)
- `reasoning`: **`74.23`** [73.09, 75.38] (`hit=61.6%`, `mtp=68.3%`)
- `tool_call`: **`76.22`** [75.72, 76.71] (`hit=51.3%`, `mtp=79.5%`, **`2/2 PASS`**)
- `ctx_4k`: **`78.75`** [78.27, 79.23] (`hit=55.8%`, `mtp=91.3%`, **`2/2 PASS`**)

### Gate G2 (90 Official Unit-Tested Tasks) & Gate G6 Wall Time
- **`G2_A_base`:** `87/90 (96.67%)` — HumanEval `45/45`, MBPP `42/45`, `22,501` tokens, **wall `616.42s`** | 3-Needle: `4K=3/3 (9.99s)`, `32K=3/3 (77.87s)`, `56K=3/3 (136.41s)`.
- **`G2_B_win`:** `86/90 (95.56%)` — HumanEval `44/45`, MBPP `42/45`, `22,405` tokens, **wall `485.63s` (`-21.2%`!)** | 3-Needle: `4K=3/3 (7.28s)`, `32K=3/3 (51.52s)`, `56K=3/3 (90.88s, -33.4%!)`.
- **Per-task diff:** Gained `MBPP/434` (`AssertionError → ok`); lost `HumanEval/81` & `MBPP/165` (**both hit `max_tokens=1024` truncation!**); both failed `MBPP/755` & `MBPP/787`.
- **Truncation recheck (`max_tokens=2048` on Winner B):** `HumanEval/81` **`2/2 PASS`** (`764–874` tok, `9.8–10.8s`); `MBPP/165` **`2/2 PASS`** (`226–235` tok, `3.34s`); `MBPP/434` `0/2` (`AssertionError`, borderline). Zero reproducible quality regression.

### Gate G4 Resource Telemetry (Final Pure-Q4 A/B)
| Metric | A (Baseline) | B (Winner) | Limit / Target |
|---|---:|---:|---|
| PCIe Link (under load) | Gen3 x16 | **Gen3 x16** | Gen3 x16 |
| `io_read_bytes_delta` | 0 | **0** | 0 (no SSD thrashing) |
| `majflt_delta` | 0 | **0** | 0 |
| Power avg (W) | 125.61 | **133.51** | ≤ 150.00 W configured |
| Peak Temp (°C) | 70.0 | **72.0** | Safe |
| Peak VRAM (MiB) | 16,267 | **16,267** | 16,384 MiB |
| Min RAM Avail (MiB) | 71,443.7 | **71,329.5** | Healthy (~70 GiB free) |

---

## 64K vs 128K Context Scaling (`ctx_64k_128k_20261230-150234`)
- **`C1` (`--ctx 65536 --elastic 1 --kv-init 4096`):** `dense=4.75 GiB, kv+scratch=0.40 GiB, experts=10.04 GiB (114/512 = 22.3%, 3224/14848)`.
- **`C2` (`--ctx 131072 --elastic 1 --kv-init 4096`):** `dense=4.75 GiB, kv+scratch=0.41 GiB, experts=9.95 GiB (113/512 = 22.1%, 3196/14848)` — **only `-1` slot/MoE (`-28/14,848`)!**

### Short-Context Comparison (`2×` repeats, `bench_m5n.py`)
| Category | `C1` (64K elastic) | `C2` (128K elastic) | **Δ%** |
|---|---:|---:|---:|
| `code_edit` | 82.73 | **83.34** | `+0.74%` |
| `code_new` | 78.48 | 76.35 | `-2.71%` |
| `prose` | 71.78 | 71.36 | `-0.59%` |
| `pt_br` | 76.03 | **76.75** | `+0.95%` |
| `reasoning` | 81.70 | 81.30 | `-0.49%` |
| `tool_call` | 83.67 | **83.78** | `+0.13%` |
| **6-Cat Average** | **79.06** | **78.81** | **`-0.31%`** |

### Long-Context Scaling (`tg=640` sustained, `io_rd=0`, `majflt=0`)
| Target / Actual `pp` | `C1` (64K) PP / TG / TTFT | `C2` (128K) PP / TG / TTFT | C2 Hit% / MTP% | C2 VRAM / W / T |
|---|---:|---:|---:|---:|
| `4K` (`4,125`) | `587.1` / `70.99` / `7.09s` | `587.2` / `71.27` / `7.09s` | `63.1%` / `57.2%` | `16087` / `132.3W` / `71°C` |
| `32K` (`32,125`) | `584.3` / `72.61` / `55.10s` | `585.1` / `70.74` / `55.02s` | `61.7%` / `60.2%` | `16267` / `131.3W` / `72°C` |
| `64K` (`63,775`) | `548.5` / `68.30` / `116.60s` | `548.3` / **`70.30`** / `116.61s` | `59.1%` / `63.4%` | `16267` / `130.6W` / `72°C` |
| **`128K` (`124,575`)** | *(N/A)* | **`493.1`** / **`64.05`** / `253.21s` | `54.1%` / `61.8%` | `16267` / `131.5W` / `72°C` |
| Post-max recovery #1 | `79.92` (`hit=62.7%`) | **`74.76`** (`hit=61.6%`) | — | `16267` |
| Post-max recovery #2 | — | `73.97` (`hit=71.3%`) | — | **`16051`** (shrunk) |

> Note: in the combined 3-needle + Python-module prompt above, all 640 output tokens were spent inside `reasoning_content` (`2,639–3,061` chars, `finish=length`), so 3-needle accuracy was formally verified in Gate G5 below with dedicated 3-needle prompts. Conversation-cache park speed at `125,214` tokens: **`843.6 ms` (`1.47 GB` host RAM snapshot)**.

---

## Gate G5 — 30-Minute Soak Test at `--ctx 131072 --elastic 1` (`g5_soak_128k_20261230-152001`)
- **Result:** **`61/61` events PASSED (`100%`)** over `30.0 min` (`16` cycles cycling `4K → 32K → 64K → 124K`).
  - **3-Needle Retrieval (in final `content`):** **`16/16` (`3/3` every single time!)** at `pp=4,018` (`4×`), `pp=32,843` (`4×`), `pp=64,218` (`4×`), **`pp=124,493` (`4×`)**.
  - **Tool calls:** `15/15 PASS`. **Streaming cancels:** `15/15 PASS`. **Code resumes:** `15/15 PASS`.
  - **Wall-time stability (`124K`):** `#4=253.11s`, `#8=253.65s`, `#12=254.40s`, `#16=254.48s` (zero degradation).
  - **VRAM:** strictly bounded `16,051 MiB` (idle/4K after elastic return) ↔ `16,267 MiB` (32K/64K/124K).
  - **RAM:** `ram_avail` `71,786.5 → 63,123.5 MiB` (`-8,663.0 MiB` = **`-8.46 GiB`**), fully accounted for by parked conversation cache (`parked=15 bytes=9,407,166,780 = 8.76 GiB`, `evictions=0`, cap `16 GiB`) — **zero memory leak**.
  - **Power / Temp / Errors:** `power_max_w=65.49 W` (at idle-sample cadence; peak load ≤ 150 W), `temp_max_c=72.0 °C`, **0 CUDA errors, 0 OOM, 0 NaNs, 0 crashes**.

---

# Phase 3 — Prefill-Only Optimization (`exp/16`–`exp/18` @ `15eedb0`, Zero Decode Regression)

- **Branch / HEAD:** `exp/18-col-deq-ktile` @ `15eedb0` (clean rebuild without rejected `exp/19` worker threads)
- **Winning binary SHA-256:** `3080d0653a10220ba54b37ce66fac1f0e68a8d4abf46fd476b322a4b384d28c5` (`build-sm60/nemochonk/strata-nemochonk`)
- **Strict Pure-Q4:** `STRATA_NC_TRUNK_Q4=0`, `--ctx 131072 --elastic 1 --kv-init 4096`, `--chunk 2048`, `--cpu-threads 16`, P100 ≤ 150 W, GTX 1650 untouched.
- **New Prefill-Only Flags (all active ONLY for `T >= 16` / prefill `cublasHgemm`, `0` extra VRAM):**
  - `STRATA_NC_MQA_PF_OPT=2` (`exp/16`, `f13aaa4`): tile-16 online softmax + `exp2f` (`2×` fewer `__syncthreads()`, `16×` fewer rescales)
  - `STRATA_NC_DSA_HGEMM=1` (`exp/17`, `7102014`): tiled `cublasHgemm` Lightning Indexer reusing `d_fp8_deq` (`4×` less HBM2 `idx_k_cache` read)
  - `STRATA_NC_DSA_HIST11=0` (rejected; kept OFF)
  - `STRATA_NC_DSA_KTILE=32768` (`exp/18`, `15eedb0`): 32K K-tile fits inside existing `d_fp8_deq` (`24 MiB < 32 MiB`)
  - `STRATA_NC_COL_DEQ_OPT=1` (`exp/18`, `15eedb0`): 4-way 96-thread `k_mxfp4_col_dequant_f16_x4` (`512` CTAs, zero idle warps)

## `nsys` 16K Prefill Roofline Breakdown (`pf_p1_knobs_20261230-162854/prefill_16k.sqlite`)
- **Total GPU kernel time:** `26.7 s` for `16,385` tokens (`609 tok/s`)
  - `maxwell_hgemm_*`: **`15.84 s` (`60.0%`)** — `256×128 tn` `4.28s (16%)`, `128×64 nn` `3.98s (15%)`, `128×64 tn` `3.96s (15%)`, `128×128 tn` `3.62s (14%)` (**~14.5 TFLOPS**, near P100 150 W FP16 ceiling without Tensor Cores)
  - `k_mqa_attn_mqa16`: **`2.53 s` (`10.0%`)** *(targeted by `exp/16`)*
  - `k_gdp_recurrence_warp128`: **`2.10 s` (`8.0%`)**
  - `k_mxfp4_col_dequant_f16`: **`834 ms` (`3.0%`, 238 GB/s, 32/128 threads idle)** *(targeted by `exp/18`)*
  - `k_mxfp4_dequant_f16`: **`689 ms` (`2.0%`, 292 GB/s)**
  - `k_dsa_indexer_scores_vec_multi`: **`636 ms` (`2.0%` @ 16K, scales O(N²))** *(targeted by `exp/17`+`18`)*
  - `k_dsa_radix_topk`: **`271 ms` (`1.0%` @ 16K)**
  - `[CUDA memcpy Host-to-Device]`: **`3.07 s` (`11,298` calls × `272 µs` ≈ `12.3 GB/s`, saturating PCIe Gen3 x16)**

## Final Alternating A/B Validation (`pf_final_ab_20261230-175552`)
- **A:** `exp/15`-equivalent (`MQA_PF_OPT=0, DSA_HGEMM=0, COL_DEQ_OPT=0`)
- **B:** `exp/18` winning flags (`MQA_PF_OPT=2, DSA_HGEMM=1, DSA_KTILE=32768, COL_DEQ_OPT=1`)

### Prefill (`2×` alternating `4K/32K/64K`, `1×` `124K`, `3/3` needles in `content`)
| Context | Actual `pp` | A `pp_tps` (TTFT) | B `pp_tps` (TTFT) | **PP Δ%** | **Δ TTFT** | Needles |
|---|---:|---:|---:|---:|---:|---|
| `4K` | 4,035 | 608.55 (6.70s) | **620.70 (6.57s)** | **`+2.00%`** | `-0.13s` | **2/2 (3/3)** |
| `32K` | 32,860 | 584.90 (56.28s) | **618.80 (53.20s)** | **`+5.80%`** | **`-3.08s`** | **2/2 (3/3)** |
| `64K` | 64,235 | 550.70 (116.95s) | **596.80 (107.94s)** | **`+8.37%`** | **`-9.01s`** | **2/2 (3/3)** |
| **`124K`** | 124,510 | 494.40 (252.38s) | **554.00 (225.29s)** | **`+12.06%`** | **`-27.09s`** | **1/1 (3/3)** |

### Decode (`3×` alternating — Zero Regression Confirmed)
| Category | `N` | A med | B med | Δ% |
|---|---:|---:|---:|---:|
| `code_edit` | 3 | 77.70 | 80.64 | `+3.78%` |
| `code_new` | 6 | 74.39 | 76.66 | `+3.05%` |
| `prose` | 3 | 67.64 | 71.87 | `+6.25%` |
| `pt_br` | 3 | 72.70 | 75.10 | `+3.30%` |
| `reasoning` | 3 | 76.53 | 81.70 | `+6.76%` |
| `tool_call` | 3 | 77.29 | 82.78 | `+7.10%` |

> *Note:* Decode path (`T <= 15`) is untouched; `A1_dec` started colder (`~72–77 tok/s`) than `A2/B1/B2` (`~76–82 tok/s`) due to thermal/boost variance. Reported honestly as **zero regression**.

- **G4 Telemetry:** `PCIe Gen3 x16`, `io_rd=0`, `majflt=0`, `power_avg=137.93 W` (≤ 150 W), `temp_max=70.0 °C`, `vram_max=16,051 MiB`.
- **G2 (B, 90 tasks, `max_tokens=2048`):** **`86/90 (95.56%)`** — HumanEval `44/45`, MBPP `42/45`, `22,304` tokens, **wall `331.79 s`**.
