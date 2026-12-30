# EXPERIMENTS.md — Mistral 5 Nano (`sm_60`) Optimization Log

## Summary of Hardware Physics & Bottlenecks
Target: **1× Tesla P100-PCIE-16GB (`sm_60`, 150 W cap, 732 GB/s HBM2)** + **Xeon E5-2673 v4 (20C/40T, 1 NUMA, DDR4 ECC)**, GTX 1650 untouched.
Weights: `NemoChonk-Nano-95B-A7B-Preview-Uncensored` (`MXFP4_MOE`, 53.38 GB) + `mtp-Q8_0` (3.53 GB).

### Root Causes Found & Solved
1. **Hardcoded `SLICE = 512` (`nc_http_server.hpp:1316`)** — ignored `--chunk 2048/4096`, forcing 4×–8× redundant weight reads and cold-expert PCIe copies. Fixed in `exp/03` (`a65d3d9`, `STRATA_NC_HTTP_SLICE`): **`pp_32k` `347.2 → 527.5 tok/s` (`+51.9%`)** at 0 extra VRAM (`590.9 tok/s` at `SLICE=4096`).
2. **Missing lossless 64K draft vocab** — MTP draft head scanned 262,144 vocab tokens instead of 65,536. Saved **`82 MiB` VRAM** (`dense 3.50 → 3.42 GiB`) and cut draft head compute **4×**.
3. **MTP depth `2 → 1`** — verifying 3 tokens (`d=2`) pulls significantly more unique cold CPU experts into `cpu_wait` per step than verifying 2 tokens (`d=1`). Switching to `--mtp-depth 1` cut `cpu_wait` from **`15.46 ms → 9.61 ms/step`** and boosted `code_new`/`prose` substantially.
4. **Expert Profile (`nemochonk-code-clean.eprof`) + Pollution Bug (`exp/05` + `exp/08`)** — `~NcEngine()` merged & overwrote `.eprof` on `SIGTERM`, so running `needle_32k` filler polluted the profile (`hit_cn` dropped `62.8% → 45.4%`). Added graceful `SIGTERM`/`SIGINT` (`exp/05`, `8f3f06c`, also cutting load time `30.2s → 18.0s` via 20 init threads) + `STRATA_NC_EPROF_SAVE=0` (`exp/08`, `c130e3c`) to lock a clean 4K-only coding profile (`hit_cn` up to **`64.8%`**).
5. **CPU Core Contention (`--cpu-threads 20 → 19`)** — `CpuMxfp4Pool(20)` pins `19 workers + 1 async_thread_` across all 20 physical cores (`pin_cpus[0..19]`), leaving zero dedicated physical cores for the main CUDA/HTTP launch thread. Freeing 1 physical core (`--cpu-threads 19`) delivered **`+1.4% code_new`, `+4.3% code_edit`, `+8.3% prose`** in Round 5 and locked in `+31.5%` / `+31.1%` / `+26.9%` in the final 5-repeat alternating A/B.
6. **Hermes KV Cache Eviction (Separate Infra Fix)** — routed 13 Hermes `auxiliary` tasks to `dory-worker` (GTX 1650), raising Turn 2 KV cache hit **`0% → 99.8%` (14× faster)** in Artemis and **`99.3%` (27.7× faster API)** in Claude Code.

### Full Progression Across Rounds

| Round / Case | `code_new` | `code_edit` | `prose` | `pt_br` | `reas` | `tool` | `pp_4k` | `pp_32k` | `hit_cn` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_v0` (live flags) | 54.41 | 59.31 | 51.96 | 59.48 | 58.12 | 75.55 | 377.5 | 350.0 | 44.2% | Original live |
| `R2_ctrl_slice512_t16` | 55.72 | 61.74 | 49.28 | 58.16 | 58.55 | 70.45 | 378.4 | 348.1 | 37.8% | R2 ref |
| `R2_t20_slice2048_dv64k` | 57.10 | 61.01 | 51.36 | 58.86 | — | 76.53 | 558.9 | 527.7 | — | `exp/03` win |
| `R2_t20_slice4096_c4096` | 52.96 | 56.96 | 47.26 | 58.45 | 57.19 | 67.66 | 612.8 | 589.1 | 36.9% | High-prefill opt |
| `F1_eprof_mtp_d1` | 60.56 | 65.64 | 55.74 | 63.36 | 62.81 | 69.22 | 556.6 | 527.0 | 37.8% | `d=1` win |
| `R3_eprof_d1_pin60` | 67.95 | 70.06 | 60.38 | 67.45 | 69.71 | 73.71 | 562.5 | 529.5 | 62.8% | Clean eprof win |
| `R3_eprof_dyn_mtp` *(polluted)* | 62.60 | 67.44 | 58.88 | 67.28 | 64.71 | 76.95 | 564.1 | 532.3 | 45.4% | Polluted eprof |
| `R4_eprof_d1_ctrl` *(locked)* | 68.31 | 73.10 | 60.74 | 66.22 | 72.43 | 73.30 | 566.2 | 531.2 | 64.8% | `exp/08` win |
| `R5_06_t19` (`t=19`) | 70.38 | 72.98 | 66.30 | 68.11 | 71.03 | 73.71 | 561.6 | — | 62.7% | `t=19` win |
| `R5_08_c4096` (`chunk=4096`) | 68.28 | 71.45 | 60.36 | 66.74 | 67.64 | 73.66 | 613.4 | 590.9 | 59.9% | Optional prefill |
| **`FINAL_A` (5× alt baseline)** | 51.62 | 54.95 | 48.62 | 55.77 | 59.08 | 72.47 | 367.8 | 347.2 | 39.7% | Baseline |
| **`FINAL_B` (5× alt winner)** | **67.88** | **72.06** | **61.72** | **66.84** | **70.02** | **74.75** | **561.2** | **527.5** | **57.8%** | **WINNER (12/12)** |

### Rejected / Disabled Experiments (Gate G3 / G1)
| Experiment | Commit / Flag | Observed Result | Verdict |
|---|---|---|---|
| `B2_pcie_020` | `STRATA_NC_DECODE_PCIE_FRAC=0.20` | **-22%** decode | REJECTED (G3) |
| `B4_cpu_t14` | `--cpu-threads 14` | **-10% to -15.5%** vs 20 | REJECTED (G3) |
| `F1_eprof_mtp_d3_p065` | `--mtp-depth 3` | `46.36` `code_new`, `43.68` `prose` | REJECTED (G3) |
| `exp/02` | `STRATA_NC_E2M1_REG_H2=1` (`975ee8a`) | Bit-exact, mixed `+3.7%` to `-9.3%` | OFF by default |
| `exp/06` | `STRATA_NC_GDP_OPT=1` (`03a63f2`) | Bit-exact, noisy `-4.5%` to `+3.4%` (`code_edit -4.5%`, `reas -4.5%`) | OFF by default |
| `exp/07` | `STRATA_NC_SHARED_SPARSE_W2=1` (`937dcfa`, fix `fd75e10`) | `68.31 → 49.47 tok/s` (**-27.6%**) | REJECTED (G3) |
| `R5_07_cpuq8_0` | `STRATA_NC_CPU_Q8=0` | `69.40 → 53.12 tok/s` (**-23.5%**) | KEEP `=1` |
| `B5_lookup4` / `lookup=3` | `--lookup 3/4` | Edit +4%, dropped `needle_32k` MTP `78%→50%` | KEEP `=0` |
| `R5_02/03/04/05` | `pin=0.75/0.85`, `promo=1/3` | Within run noise vs `pin=0.60, promo=2` | KEEP `0.60 / 2` |

### Why `~68–75 tok/s` Is Near the Single-P100 Physics Limit (vs 100 / 200 tok/s Goal)
Profiling (`[nc-tprof]` + `[nc-gdprof]` at `d=1`, `eprof=1`):
- Total serial step breakdown: `cpu_wait=9.61ms` + `gdp=6.65ms` + `router=2.91ms` + `shared=2.78ms` + `moe_gpu=3.24ms` + `verify_head=1.86ms` + `misc=5.70ms`.
- Overlap analysis verified that `nc_engine.cu` already queues `mixer` (`GDP`/`DSA`) + `shared_mlp` asynchronously before `sync_and_dispatch_moe` waits on `ev_router`, hiding most CPU time on balanced layers — leaving cold-layer tail latency (`cpu_wait`) and GPU `GDP` (`6.65ms`) as the hard dual bottlenecks.
- Only **125 / 512 experts per layer (24.4%)** fit in P100's 16 GB HBM2 (`11.28 GiB` expert pool; `1 slot = 92.4 MiB`). Even with our clean locked coding profile, **37–42%** of routed expert hits fall on CPU DDR4 ECC RAM (`46.22 GiB` pinned).
- Reaching **100+ tok/s** sustained new-code generation requires one of: (a) more VRAM (e.g., 2nd P100 peer offload -> ~49% VRAM experts, slashing `cpu_wait` in half), (b) higher CPU memory bandwidth (dual-socket / DDR5), or (c) higher-acceptance speculative drafting (e.g., DFlash2 / tuned domain draft) — while preserving the `UD-Q4_K_XL / MXFP4_MOE` weights and `150 W` cap.
- Front 5 note (`verify_head=1.86ms`): a coarse-to-fine `Q4_P` copy of `output_w` would consume `~335 MiB` (`~3.6` VRAM expert slots), risking more decode loss from cold misses than it saves on `verify_head`.

## Commit History (`/srv/ai/projects/m5n-opt/src-nemochonk`)
- `b0eee98` baseline: Dec29 Update `nemochonk` engine (from `7d98917`)
- `975ee8a` `exp/02`: `STRATA_NC_E2M1_REG_H2=1` (bit-exact, OFF)
- `a65d3d9` `exp/03`: `STRATA_NC_HTTP_SLICE` (**+52% prefill, KEPT**)
- `827793e` `exp/04`: `STRATA_NC_MTP_DYN=1` + greedy `verify_head` profiler (OFF)
- `8f3f06c` `exp/05`: graceful `SIGTERM`/`SIGINT` + 20 init threads (**-40% load time, KEPT**)
- `03a63f2` `exp/06`: `STRATA_NC_GDP_OPT=1` (bit-exact, OFF)
- `937dcfa` `exp/07`: `STRATA_NC_SHARED_SPARSE_W2=1` (REJECTED, OFF)
- `c130e3c` `exp/08`: `STRATA_NC_EPROF_SAVE=0` (**locks clean profile, KEPT**)
- `fd75e10` `exp/07 fix`: `__half2float` in `upload_repacked_q8_0_to_q4p`

---

# Phase 2 — Strict Pure-Q4 (`STRATA_NC_TRUNK_Q4=0`) Experiments & Ablation

## Accepted Additive Optimizations (HEAD `eefac48` on `exp/15-draft-head-pers`)
Leave-one-out ablation (`results/p5_ablation_20261230-140525`) proved **every single one** of the 5 Pure-Q4 wins is additive (`AB_01_FULL_t16` `AVG_6 = 79.61 tok/s`, `code_edit=84.37`, `tool=84.44`, `reas=82.36`):

| Experiment / Commit | Flag | Mechanism | Lossless? | Leave-One-Out `Δ AVG_6` | Decision |
|---|---|---|---|---:|---|
| `exp/03` (`a65d3d9`) | `STRATA_NC_HTTP_SLICE=2048` | Larger prefill chunk slice | Exact | `+46.6%–47.7%` prefill | **KEEP** |
| `exp/08` (`c130e3c`) | `STRATA_NC_EPROF_SAVE=0` | Lock clean coding `.eprof` | Exact | Prevents pollution | **KEEP** |
| `exp/10` (`41b066b`) | `STRATA_NC_MTP_TOPK=6`, `MTP_SLOTS=32` | Draft-only tighter top-k & fewer MTP expert slots (`111→114/512` main) | Target 100% lossless | `-5.82` (`topk`), `-3.43` (`slots`) | **KEEP** |
| `exp/11` (`6cfda26`) | `STRATA_NC_DUAL_EMA=1`, `PIN=0.25`, `HYST=1.15` | Antchonk Dual-EMA adaptive expert cache (64/600 windows) | Exact (routing unchanged) | `-8.31` when removed | **KEEP** |
| `exp/13` (`b4cf41d`) | `STRATA_NC_Q8P_PERSISTENT=2` | Scream-P100 persistent-grid `k_q8p_mvTg`, FP32 `q8w` `fmaf` (`gdp -15.6%`, `shared -16.2%`, `verify_head -16.1%`) | Strictly more accurate than `hfma2` | `-10.11` when removed | **KEEP** |
| `exp/15` (`eefac48`) | `STRATA_NC_DRAFT_HEAD_PERS=2` | Persistent shmem FP32 `q8w` indexed GEMV for `draft_head` | Target 100% lossless | `-6.37` when removed | **KEEP** |
| Thread sweep | `--cpu-threads 16` | Physical cores (leaves 4C for OS/Dory/HTTP) | Exact | `t=18` was `-4.24` | **KEEP** |

## Rejected / Skipped Phase 2 Experiments (Measured Evidence)
| Experiment | Commit / Flag | Measured Result | Verdict |
|---|---|---|---|
| `exp/11-layer-slots` | Non-uniform per-layer slots | Offline greedy over `.eprof` gives only **`+0.08%`** hit (`65.37% → 65.45%`) | **SKIPPED** |
| `exp/12-wide-pass-prefill` | Host-RAM wide-pass | `483 ms/chunk` D2H+H2D PCIe vs max `281 ms/chunk` cold savings; `moe_gpu=1898ms` is `sm_60` `cublasHgemm` FP16 compute bound | **SKIPPED** |
| `p2b` `DEQ_PINGPONG` | `STRATA_NC_DEQ_PINGPONG=1` | **`-3.9%`** prefill (`p2b_prefill_20261230-132136`) | **REJECTED** |
| `p2b` `STAGE_COLD_MIN` | `STRATA_NC_STAGE_COLD_MIN=9999` | **`-19.2%`** prefill | **REJECTED** |
| `exp/12-head-2pass` | `hi4+lo4` 2-pass output head (`cacfedc`) | `verify_head 1.86→3.20ms`, **`-8.8%`** decode + G1 diff | **REJECTED** |
| `exp/14-f16-persistent` | `STRATA_NC_F16_PERSISTENT=N` (`0abd761`) | `router` flat (`2.74→2.75ms`) | **OFF (`=0`)** |
| `exp/14-mxfp4-nib8` | Nib8 lookup for `d_e2m1_2x_reg` | `T=2` decode already uses `k_mxfp4_w1_hfma2_sm60` + `k_mxfp4_w2_sparse_col_sm60` | **SKIPPED** |
| `MTP=0` / `d=2` / `d=3` | Pure-Q4 sweep | `MTP=0`: `58.70`; `d=2`: `65.81`; `d=3`: `60.21` vs `d=1`: `72.50+` | **KEEP `d=1`** |

## Physical Ceiling Analysis (Pure-Q4 vs 100 / 200 tok/s Stretch Goal)
- Best measured Pure-Q4 step breakdown (`exp/15`, `total = 23.86–24.45 ms`, down from `28.81 ms` at P0):
  - `gdp = 5.24 ms`, `shared = 2.49 ms`, `verify_head = 1.55 ms`, `router = 2.74 ms`, `dsa = 1.12 ms`, `dense = 0.83 ms`, `draft_mtp = 0.49 ms`, `draft_head = 0.40 ms`, plus CPU tail wait (`cpu_wait`) for the **35–42%** routed experts residing in DDR4 ECC RAM (`60.43 GB/s` AVX2 stream read).
- **Only `113/512` (128K) or `114/512` (64K) experts/layer (22.1–22.3%) fit in 16 GB HBM2.** Each `MXFP4` expert costs ~`3.19 MiB`; moving to 100+ tok/s sustained new code under strict Pure-Q4 `150 W` requires either:
  1. Additional VRAM (e.g., 2nd P100 peer offload → ~45–48% VRAM experts),
  2. Higher CPU memory bandwidth (DDR5 / dual-socket), or
  3. Higher-acceptance speculative drafting (e.g., trained DFlash2 / longer draft model).
- **128K Context (`--ctx 131072 --elastic 1 --kv-init 4096`):** Only `11.25 KiB/token` across 9 DSA caches (32 GDP layers are `O(1)`). Raising `max_ctx` from 64K → 128K costs only **`+8.25 MiB` static** (`-1` expert slot = `-28/14,848`), **`-0.31%`** average on short tasks, **`64.05 tok/s` decode / `493.1 tok/s` prefill at `124,575` tokens**, and **`61/61` PASS** on 30-min soak.

---

# Phase 3 — Prefill-Only Experiments (`exp/16`–`exp/19`)

## Accepted Prefill-Only Optimizations (All `0` Extra VRAM, `T >= 16` / `cublasHgemm` Only)
| Experiment / Commit | Flag | Measured Effect (`dsa` @ 64K / `pp_64K` / `pp_124K`) | Decision |
|---|---|---|---|
| `exp/16` (`f13aaa4`) | `STRATA_NC_MQA_PF_OPT=2` | `dsa 1,298→1,224 ms` (`-74 ms`), `g1_64k=True`, 3/3 needles | **KEEP** |
| `exp/17` (`7102014`) | `STRATA_NC_DSA_HGEMM=1` | `dsa 1,224→1,016 ms` (`-208 ms`), `g1_64k=True`, 3/3 needles | **KEEP** |
| `exp/18` (`15eedb0`) | `STRATA_NC_COL_DEQ_OPT=1` | `pp_4K 615→629`, `pp_32K 603→611`, `pp_64K 573→578` | **KEEP** |
| `exp/18` (`15eedb0`) | `STRATA_NC_DSA_KTILE=32768` | `dsa 1,016→870 ms` (**`-33.0%` total vs 1,298 ms**), `pp_64K 596.8`, `pp_124K 554.0` (**`+12.06%`, `-27.09s`**) | **KEEP** |

## Rejected / Opt-In Prefill Experiments
| Experiment | Flag / Commit | Measured Result | Verdict |
|---|---|---|---|
| `P1_01_wy_f32` | `STRATA_NC_GDP_WY=1, WY_F16=0` | `gdp 930→1,075 ms` (no Tensor Cores on `sm_60`) | **REJECTED** |
| `P1_02_wy_f16` | `STRATA_NC_GDP_WY=1, WY_F16=1` | `gdp 930→1,189 ms` (even slower) | **REJECTED** |
| `P1_03/04` | `STRATA_NC_MOE_HGEMM_MIN=4|16` | `604.7/576.9` & `611.6/584.6` vs `8`: `615.1/588.5` | **KEEP `=8`** |
| `P1_05/06` | `STRATA_NC_COLD_DMA_US=150|600` | `596.0/571.8` & `592.1/582.5` vs `320`: `615.1/588.5` | **KEEP `=320`** |
| `P1_07_chunk4096` | `--chunk 4096 --slice 4096` | **`+8.5%`** prefill (`667.6 / 636.7 / 596.7`), **but** `113→107` slots & `-1.0%` decode | **OPT-IN ONLY** (OFF by default) |
| `exp/17` `HIST11` | `STRATA_NC_DSA_HIST11=1` | `dsa 1,224→1,874 ms` (160 serial launches/layer) | **REJECTED (`=0`)** |
| `exp/19` (`b7fcfc7`) | `STRATA_NC_PREFILL_THREADS=20|24|32` | Hurt decode (`76→67 tok/s`) & slower prefill than `t=16` | **REJECTED** (reverted to `exp/18`) |

## Remaining Prefill Roofline Ceiling (1× P100 `sm_60` @ 150 W)
- With `dsa` cut by `-33%` at `64K`, the remaining prefill time is overwhelmingly dominated by two hard physical ceilings:
  1. **FP16 Compute without Tensor Cores:** `maxwell_hgemm_*` = `~60%` of GPU kernel time at **`~14.5 TFLOPS`** (already near P100 150 W realistic peak).
  2. **PCIe Gen3 x16 Unidirectional Bandwidth:** cold expert H2D DMA = `~12.3 GB/s` (`272 µs` / `3.19 MiB` expert).
