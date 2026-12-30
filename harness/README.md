# Benchmark & Validation Harness

Reproducible Python scripts used to validate Gates **G0–G6** on `strata-nemochonk`.

| Script | Purpose |
|---|---|
| `bench_m5n.py` | Multi-category decode & prefill suite (`code_new`, `code_edit`, `prose`, `pt_br`, `reasoning`, `tool_call`, needles) with `nvidia-smi` + `/proc/<pid>/io` Gate G4 sampling. |
| `bench_prefill_g1.py` | Fast calibrated prefill benchmark (`4K / 32K / 64K / 124K`) with 3-needle verification (`content` & `reasoning`) and exact G1 greedy parity diffing. |
| `bench_ctx_scaling.py` | Long-context scaling (`4K → 124K`, `tg=640`) + post-max-context elastic recovery check. |
| `bench_g2_full.py` | Gate G2 unit-test runner (isolated 5s subprocesses) + Gate G6 total wall time + multi-context 3-needle. |
| `recheck_g2_trunc.py` | Re-evaluates tasks that hit `max_tokens=1024` using `max_tokens=2048`. |
| `check_g1_parity.py` | Greedy token-for-token parity checker (`reasoning_content + content`). |
| `run_g5_soak.py` | Gate G5 30-minute soak test cycling `4K / 32K / 64K / 124K` 3-needle, tool calls, streaming cancels, and code resumes. |

## Dataset Note for `bench_g2_full.py`
Download official HumanEval (`openai/human-eval`) and sanitized MBPP (`google-research/google-research/mbpp/sanitized-mbpp.json`) locally to build `g2_tasks_90.jsonl` (45 tasks each). Datasets are not redistributed in this repository.

## Example Usage
```bash
python3 harness/bench_m5n.py --url http://127.0.0.1:8081 --model mistral-nano \
  --label test --out results/test.json --log /srv/ai/logs/strata-mistral.log --repeats 3 --contexts "4096,32768"

python3 harness/bench_prefill_g1.py --url http://127.0.0.1:8081 --model mistral-nano \
  --label pf_test --log /srv/ai/logs/strata-mistral.log --targets "4096,32768,64000,124000" --max-tokens 256 --out results/pf.json

python3 harness/run_g5_soak.py --url http://127.0.0.1:8081 --model mistral-nano \
  --minutes 30 --max-ctx 131072 --out results/soak.json
```
