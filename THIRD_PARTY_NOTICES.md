# Third-Party Notices & Upstream Attribution

**Artemis-Strata** builds upon and incorporates ideas, code, and references from the following upstream projects. All upstream licenses are preserved verbatim under [`licenses/`](licenses/).

| Project | Commit / Reference | License | Role in Artemis-Strata |
|---|---|---|---|
| [`zzzprojectpage/P100-Strata-Special-Kernels`](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) | `7d98917f4b4cab8e732bfff3dfde3a57f7faa1a7` (`Dec29 Update` `nemochonk` engine) | **MITNC-1.0** (`licenses/P100-Strata-Special-Kernels-MITNC-1.0.LICENSE`) | Direct parent codebase; root [`LICENSE`](LICENSE) preserves MITNC-1.0 verbatim per Section 1 flow-down. |
| [`Niko1221/Strata`](https://github.com/Niko1221/Strata) | `60ae5d102c20aa51bde0eeb77ab4cb21d935973b` | **MIT** (`licenses/Strata-MIT.LICENSE`) | Original Strata inference engine & architecture. |
| [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100) | `2837ffa900c363e1b1f1855c0ad01912781afe46` | **MIT** (`licenses/Scream-P100-MIT.LICENSE`) | Inspiration and design reference for persistent-grid `k_q8p_mvTg` (`exp/13`) and `draft_head` (`exp/15`). |
| [`junkgpulab/404-engine`](https://github.com/junkgpulab/404-engine) | `404e4c0d70a76d236d86e85d8c73fd9b2880e0b2` | **MIT** (`licenses/404-engine-MIT.LICENSE`) | Reference for `sm_60` Pascal optimization experiments. |
| [`Makdok/antchonk`](https://github.com/Makdok/antchonk) | Public reference | See upstream repo | Conceptual inspiration for Dual-EMA adaptive expert caching (`exp/11`, 64/600-token windows). |

## Notice for `Niko1221/Strata` & `Megla123/Scream-P100`
- Copyright (c) 2026 Niko1221 and the Strata contributors (MIT License).
- Copyright (c) 2026 Megla123 (the Tesla P100 port, MIT License).
- Copyright (c) 2026 zzzprojectpage (MIT + NO CLAUDE License, `MITNC-1.0`).

## External Datasets Not Redistributed
Benchmark scripts in `harness/` can evaluate against official public datasets (`openai/human-eval` and `google-research/google-research` MBPP `sanitized-mbpp.json`). Those datasets are intentionally **not** redistributed here; download them directly from their official repositories. Model weights (GGUF) and `tekken.json` are likewise not redistributed (only SHA-256 verification checksums are included in `artifacts/weights.sha256`).
