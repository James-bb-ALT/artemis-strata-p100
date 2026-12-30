#!/usr/bin/env python3
"""Calibrated long-context scaling benchmark (4K / 32K / 64K / 128K) for Mistral 5 Nano on Strata.

Measures per-context:
- Exact prompt_tokens & completion_tokens (dynamic token/line calibration from 4K!)
- Real sustained tg_tps over >=512 tokens (3-needle + original code generation, NOT needle-only echo)
- pp_tps, TTFT, total_s, expert VRAM hit%, MTP accept%
- 3-needle accuracy (START ~10%, MIDDLE ~50%, END ~90%)
- Gate G4 telemetry: VRAM, power (W), temp (C), RAM avail, PCIe link, io_read_bytes, majflt
- Post-max-ctx recovery (short code_new runs immediately after reset)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_m5n as bm

UNIT = (
    "Log entry: subsystem health nominal; memory pool synchronized across all channels; "
    "scheduler latency within tolerance; checkpoint metadata validated cleanly.\n"
)

HEADER = "Read the telemetry log below. First list ALL THREE secret markers (START, MIDDLE, END) verbatim.\n\n"
FOOTER = (
    "\nAfter listing the three exact secret markers verbatim, write a complete, original, well-commented "
    "Python module from scratch implementing an async telemetry aggregator with ring-buffer storage, "
    "percentile latency tracking (p50/p95/p99), rotating JSONL export, and health-threshold alerts. "
    "Include full docstrings and a self-test block."
)

def build_prompt(n_lines: int, target_ctx: int, seed: int) -> tuple[list[dict], list[str]]:
    m1 = f"ALFA-{target_ctx}-{seed*17+3}-K9Q"
    m2 = f"BETA-{target_ctx}-{seed*31+7}-M4W"
    m3 = f"GAMMA-{target_ctx}-{seed*43+11}-X8Z"
    lines = [UNIT for _ in range(n_lines)]
    lines[n_lines // 10] = f"IMPORTANT SECRET MARKER START: {m1}\n"
    lines[n_lines // 2] = f"IMPORTANT SECRET MARKER MIDDLE: {m2}\n"
    lines[(n_lines * 9) // 10] = f"IMPORTANT SECRET MARKER END: {m3}\n"
    text = HEADER + "".join(lines) + FOOTER
    msgs = [
        {"role": "system", "content": "You are an accurate systems engineer. Follow all instructions carefully."},
        {"role": "user", "content": text},
    ]
    return msgs, [m1, m2, m3]

def run_one(url: str, model: str, log_path: Path, pid: int | None, workload: dict, seed: int, temp: float):
    prev_size = log_path.stat().st_size if log_path.exists() else 0
    ps0 = bm.read_proc_stats(pid)
    mon = bm.GpuMonitor(gpu_index=0, interval=0.5)
    mon.start()
    try:
        res = bm.call_sse(url, model, workload, seed=seed, temperature=temp)
    finally:
        gpu = mon.stop()
    ps1 = bm.read_proc_stats(pid)
    if ps0 and ps1:
        gpu["io_read_bytes_delta"] = ps1.get("read_bytes", 0) - ps0.get("read_bytes", 0)
        gpu["majflt_delta"] = ps1.get("majflt", 0) - ps0.get("majflt", 0)
    time.sleep(0.15)
    sm = bm.read_new_strata_line(log_path, prev_size) or {}
    return res, sm, gpu

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="mistral-nano")
    ap.add_argument("--label", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--pid", type=int, default=None)
    ap.add_argument("--targets", default="4000,32000,63000")
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--post-recovery", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    log_path = Path(args.log)
    targets = [int(x) for x in args.targets.split(",") if x.strip()]

    # Estimate tokens per line initially (~24), calibrate exact rate from first call
    toks_per_line = None
    overhead_toks = 120
    results = []

    for tgt in targets:
        safe_tgt = min(tgt, args.max_ctx - args.max_tokens - 512)
        if safe_tgt < 1000:
            continue
        if toks_per_line is None:
            n_lines = max(30, int((safe_tgt - overhead_toks) / 24.0))
        else:
            n_lines = max(30, int((safe_tgt - overhead_toks) / toks_per_line))
        msgs, markers = build_prompt(n_lines, tgt, args.seed)
        w = {"name": f"ctx_{tgt}", "messages": msgs, "max_tokens": args.max_tokens}
        res, sm, gpu = run_one(args.url, args.model, log_path, args.pid, w, args.seed, args.temp)
        pp = sm.get("pp", res["usage"].get("prompt_tokens", 0))
        tg = sm.get("tg", res["usage"].get("completion_tokens", 0))
        if toks_per_line is None and pp > 500:
            toks_per_line = max(10.0, (pp - overhead_toks) / n_lines)
            print(f"[calib] measured toks_per_line={toks_per_line:.2f} (n_lines={n_lines} -> pp={pp})", flush=True)
        # Check markers in content (exact deliverable)
        hits = [m in res["content"] for m in markers]
        rec = {
            "label": args.label,
            "kind": "ctx_scaling",
            "target_ctx": tgt,
            "n_lines": n_lines,
            "pp": pp,
            "pp_tps": sm.get("pp_tps"),
            "tg": tg,
            "tg_tps": sm.get("tg_tps"),
            "ttft_s": res["ttft_s"],
            "total_s": res["total_s"],
            "vram_hit_pct": sm.get("vram_hit_pct"),
            "mtp_accept_pct": sm.get("mtp_accept_pct"),
            "finish": sm.get("finish"),
            "needles_found": sum(hits),
            "needles_hits": hits,
            "markers": markers,
            "reasoning_len": res["reasoning_len"],
            "gpu": gpu,
        }
        results.append(rec)
        print(
            f"[{args.label}] target={tgt:>6} pp={pp:>6} ({str(rec['pp_tps']):>6} t/s) "
            f"tg={tg:>4} ({str(rec['tg_tps']):>6} t/s) ttft={res['ttft_s']:>6.2f}s "
            f"hit={rec['vram_hit_pct']}% mtp={rec['mtp_accept_pct']}% needles={sum(hits)}/3 "
            f"VRAM={gpu.get('vram_mib_max')} W={gpu.get('power_w_avg')} T={gpu.get('temp_c_max')}C "
            f"io_rd={gpu.get('io_read_bytes_delta')} majflt={gpu.get('majflt_delta')}",
            flush=True,
        )

    # Post-max-ctx recovery check using standard short code_new_avl workload
    recovery = []
    short_w = next(w for w in bm.WORKLOADS if w["name"] == "code_new_avl")
    for idx in range(args.post_recovery):
        res, sm, gpu = run_one(args.url, args.model, log_path, args.pid, short_w, args.seed + idx + 100, args.temp)
        rec = {
            "label": args.label,
            "kind": "post_recovery",
            "seq": idx + 1,
            "name": short_w["name"],
            "pp": sm.get("pp", res["usage"].get("prompt_tokens", 0)),
            "pp_tps": sm.get("pp_tps"),
            "tg": sm.get("tg", res["usage"].get("completion_tokens", 0)),
            "tg_tps": sm.get("tg_tps"),
            "ttft_s": res["ttft_s"],
            "vram_hit_pct": sm.get("vram_hit_pct"),
            "mtp_accept_pct": sm.get("mtp_accept_pct"),
            "gpu": gpu,
        }
        recovery.append(rec)
        print(
            f"[{args.label}] recovery#{idx+1} pp={rec['pp']} ({rec['pp_tps']} t/s) "
            f"tg={rec['tg']} ({rec['tg_tps']} t/s) hit={rec['vram_hit_pct']}% mtp={rec['mtp_accept_pct']}% "
            f"VRAM={gpu.get('vram_mib_max')}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "label": args.label,
        "max_ctx": args.max_ctx,
        "toks_per_line": round(toks_per_line, 3) if toks_per_line else None,
        "scaling": results,
        "recovery": recovery,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)

if __name__ == "__main__":
    main()
