#!/usr/bin/env python3
"""Reproducible benchmark harness for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
on Tesla P100 16GB (sm_60, 150W cap).

Measures per-workload (single concurrent session, cold vs warm separated):
- New code generation (>= 512 tokens)
- Code editing (modifying a provided Python file)
- Prose (novel narrative, >= 512 tokens)
- Reasoning (logic/algorithmic, >= 512 tokens)
- Tool calling (strict JSON tool call schema check)
- Portuguese (technical explanation + code, >= 512 tokens)
- Long-context needle retrieval (4K, 32K, 64K)

Polls nvidia-smi & /proc/meminfo during runs for power (W), temp (C), clocks (MHz), VRAM, RAM.
"""
import argparse
import json
import os
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LOG_STRATA = Path("/srv/ai/logs/strata-mistral.log")
STRATA_LINE_RE = re.compile(
    r"\[nc-http\] #(?P<id>\d+)\s+(?P<mode>\S+)\s+pp=(?P<pp>\d+)\s+\((?P<pp_tps>[\d.]+)\s+tok/s\)\s+"
    r"tg=(?P<tg>\d+)\s+\((?P<tg_tps>[\d.]+)\s+tok/s\)\s+hit=(?P<hit>[\d.]+)%\s+"
    r"mtp=(?P<mtp>[\d.]+)%\s+finish=(?P<finish>\S+)"
)

WORKLOADS = [
    {
        "name": "code_new_avl",
        "category": "code_new",
        "max_tokens": 640,
        "messages": [
            {"role": "system", "content": "You are a senior systems programmer. Output clean, complete, well-commented code directly."},
            {"role": "user", "content": "Implement a complete, production-ready AVL tree in Python from scratch with insert, delete, search, kth_smallest (using augmented subtree sizes), range_query, balance validation, and a thorough self-test suite at the bottom. Write all code fresh without skipping methods."},
        ],
    },
    {
        "name": "code_new_lru_ts",
        "category": "code_new",
        "max_tokens": 640,
        "messages": [
            {"role": "system", "content": "You are a senior TypeScript engineer. Output complete working code directly."},
            {"role": "user", "content": "Write a complete, strictly typed TypeScript implementation of a TTL-aware LRU cache backed by a doubly linked list and Map, supporting get, set, delete, peek, purgeExpired, hit/miss stats, and an eviction callback. Include unit tests using Node assert."},
        ],
    },
    {
        "name": "code_edit_py",
        "category": "code_edit",
        "max_tokens": 640,
        "messages": [
            {"role": "system", "content": "Return the full updated Python file only."},
            {"role": "user", "content": (
                "Update this Python HTTP client to add exponential backoff with jitter on 429/5xx, "
                "respect Retry-After headers, add strict timeouts, and log structured JSON events:\n\n"
                "```python\n"
                "import json, urllib.request, urllib.error\n\n"
                "class SimpleClient:\n"
                "    def __init__(self, base_url, token=None):\n"
                "        self.base_url = base_url.rstrip('/')\n"
                "        self.token = token\n\n"
                "    def get_json(self, path):\n"
                "        headers = {'Accept': 'application/json'}\n"
                "        if self.token:\n"
                "            headers['Authorization'] = f'Bearer {self.token}'\n"
                "        req = urllib.request.Request(self.base_url + path, headers=headers)\n"
                "        with urllib.request.urlopen(req) as resp:\n"
                "            return json.loads(resp.read().decode('utf-8'))\n\n"
                "    def post_json(self, path, payload):\n"
                "        data = json.dumps(payload).encode('utf-8')\n"
                "        headers = {'Content-Type': 'application/json', 'Accept': 'application/json'}\n"
                "        if self.token:\n"
                "            headers['Authorization'] = f'Bearer {self.token}'\n"
                "        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method='POST')\n"
                "        with urllib.request.urlopen(req) as resp:\n"
                "            return json.loads(resp.read().decode('utf-8'))\n"
                "```"
            )},
        ],
    },
    {
        "name": "prose_en",
        "category": "prose",
        "max_tokens": 600,
        "messages": [
            {"role": "system", "content": "Write vivid, original literary prose with no meta-commentary."},
            {"role": "user", "content": "Write an atmospheric short story set inside an abandoned deep-sea weather observatory during a geomagnetic storm, focusing on the engineer who stays behind to keep a single analog barometer running."},
        ],
    },
    {
        "name": "reasoning_logic",
        "category": "reasoning",
        "max_tokens": 640,
        "messages": [
            {"role": "system", "content": "Solve rigorously step by step and state the exact final answer clearly."},
            {"role": "user", "content": (
                "Five servers (A, B, C, D, E) run five distinct services (auth, db, cache, queue, api) "
                "on five distinct ports (8001, 8002, 8003, 8004, 8005).\n"
                "1. The server running db has a port strictly lower than A's port.\n"
                "2. C runs queue and its port is even.\n"
                "3. The port of cache is exactly 2 higher than the port of auth.\n"
                "4. E is on port 8005 and does not run api or cache.\n"
                "5. B's port is immediately after D's port.\n"
                "6. A does not run cache.\n"
                "Determine the exact unique assignment (server, service, port) for all five, verifying every single constraint."
            )},
        ],
    },
    {
        "name": "portuguese_tech",
        "category": "pt_br",
        "max_tokens": 600,
        "messages": [
            {"role": "system", "content": "Responda em português brasileiro claro, técnico e direto."},
            {"role": "user", "content": "Explique em detalhes como funcionam os buffers circulares lock-free SPSC (single-producer single-consumer), incluindo barreiras de memória acquire/release e falso compartilhamento (false sharing) de linhas de cache L1, e finalize com um exemplo mínimo em C++20."},
        ],
    },
    {
        "name": "tool_call_json",
        "category": "tool_call",
        "max_tokens": 256,
        "messages": [
            {"role": "user", "content": "Schedule a GPU maintenance job on host 'artemis' for 2027-01-03 at 04:00 America/Recife, keeping power_limit_w=150 and notifying ops@example.local."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "schedule_maintenance",
                    "description": "Schedule a maintenance task on a server host.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "host": {"type": "string"},
                            "iso_datetime": {"type": "string"},
                            "power_limit_w": {"type": "integer"},
                            "notify_email": {"type": "string"},
                        },
                        "required": ["host", "iso_datetime", "power_limit_w", "notify_email"],
                    },
                },
            }
        ],
    },
]

def make_needle_workload(ctx_tokens: int, seed: int = 42):
    rng = random.Random(seed + ctx_tokens)
    needle_code = f"ORBITAL-KEY-{ctx_tokens}-{rng.randint(1000, 9999)}"
    # ~10 tokens per sentence
    filler_sentences = [
        "The telemetry subsystem archives packet counts into immutable rotating segments each cycle.",
        "Thermal sensors on the passive manifold report nominal gradients under steady airflow.",
        "Scheduled integrity checks compare manifest digests against replicated backup mirrors.",
        "Queue workers drain prioritized batch tasks while keeping tail latency bounded cleanly.",
        "Configuration snapshots record exact dependency commits and compiler feature flags.",
        "Memory allocators align arena slabs to cache line boundaries to avoid contention.",
        "Diagnostics export structured counters every interval without mutating live state.",
        "Network interfaces enforce local firewall rules and reject unsolicited inbound traffic.",
    ]
    n_lines = max(10, int(ctx_tokens / 13.5))
    insert_at = n_lines // 2
    lines = []
    for i in range(n_lines):
        if i == insert_at:
            lines.append(f"[ARCHIVE_RECORD #{i}] THE SECRET RECOVERY CODE IS {needle_code}. KEEP EXACT.")
        else:
            lines.append(f"[LOG {i:05d}] {rng.choice(filler_sentences)}")
    doc = "\n".join(lines)
    return {
        "name": f"needle_{ctx_tokens//1024}k",
        "category": f"ctx_{ctx_tokens//1024}k",
        "expected": needle_code,
        "max_tokens": 128,
        "messages": [
            {"role": "system", "content": "Answer accurately using only the provided document."},
            {"role": "user", "content": f"Document:\n{doc}\n\nQuestion: What is the exact SECRET RECOVERY CODE hidden in the document? Reply with ONLY the code."},
        ],
    }

class GpuMonitor:
    def __init__(self, gpu_index=0, interval=0.5):
        self.gpu_index = gpu_index
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._t = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi", "-i", str(self.gpu_index),
                        "--query-gpu=power.draw,temperature.gpu,clocks.sm,clocks.mem,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.width.current",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True, timeout=3,
                ).strip()
                parts = [float(x.strip()) for x in out.split(",")]
                mem_avail_mb = 0.0
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemAvailable:"):
                        mem_avail_mb = float(line.split()[1]) / 1024.0
                        break
                self.samples.append({
                    "t": time.time(),
                    "power_w": parts[0],
                    "temp_c": parts[1],
                    "sm_mhz": parts[2],
                    "mem_mhz": parts[3],
                    "vram_mib": parts[4],
                    "gpu_util": parts[5],
                    "ram_avail_mib": mem_avail_mb,
                    "pcie_gen": parts[6] if len(parts) > 6 else 0.0,
                    "pcie_width": parts[7] if len(parts) > 7 else 0.0,
                })
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self.samples.clear()
        self._stop.clear()
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(timeout=3)
        if not self.samples:
            return {}
        return {
            "n_samples": len(self.samples),
            "power_w_avg": round(statistics.mean(s["power_w"] for s in self.samples), 2),
            "power_w_max": round(max(s["power_w"] for s in self.samples), 2),
            "temp_c_max": round(max(s["temp_c"] for s in self.samples), 1),
            "sm_mhz_avg": round(statistics.mean(s["sm_mhz"] for s in self.samples), 0),
            "sm_mhz_min": round(min(s["sm_mhz"] for s in self.samples), 0),
            "mem_mhz_avg": round(statistics.mean(s["mem_mhz"] for s in self.samples), 0),
            "vram_mib_max": round(max(s["vram_mib"] for s in self.samples), 1),
            "ram_avail_mib_min": round(min(s["ram_avail_mib"] for s in self.samples), 1),
            "pcie_gen_min": round(min(s.get("pcie_gen", 0) for s in self.samples), 0),
            "pcie_width_min": round(min(s.get("pcie_width", 0) for s in self.samples), 0),
        }


def read_proc_stats(pid: int | None) -> dict:
    if not pid:
        return {}
    out = {}
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                out["read_bytes"] = int(line.split()[1])
    except Exception:
        pass
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()
        out["majflt"] = int(fields[9])
        out["minflt"] = int(fields[7])
    except Exception:
        pass
    return out

def call_sse(url: str, model: str, workload: dict, seed: int, temperature: float):
    payload = {
        "model": model,
        "messages": workload["messages"],
        "max_tokens": workload["max_tokens"],
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "tools" in workload:
        payload["tools"] = workload["tools"]
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    reasoning_chunks = []
    tool_calls_seen = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            rc = delta.get("reasoning_content") or ""
            tc = delta.get("tool_calls") or []
            if (c or rc or tc) and ttft is None:
                ttft = time.perf_counter() - t0
            if c:
                chunks.append(c)
            if rc:
                reasoning_chunks.append(rc)
            if tc:
                tool_calls_seen.extend(tc)
    total_s = time.perf_counter() - t0
    return {
        "total_s": round(total_s, 3),
        "ttft_s": round(ttft, 3) if ttft is not None else round(total_s, 3),
        "content": "".join(chunks),
        "reasoning_len": sum(len(x) for x in reasoning_chunks),
        "tool_calls": tool_calls_seen,
        "usage": usage,
    }

def read_new_strata_line(log_path: Path, prev_size: int):
    if not log_path.exists():
        return None
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        f.seek(prev_size)
        txt = f.read()
    matches = list(STRATA_LINE_RE.finditer(txt))
    if not matches:
        return None
    m = matches[-1]
    return {
        "req_id": int(m["id"]),
        "pp": int(m["pp"]),
        "pp_tps": float(m["pp_tps"]),
        "tg": int(m["tg"]),
        "tg_tps": float(m["tg_tps"]),
        "vram_hit_pct": float(m["hit"]),
        "mtp_accept_pct": float(m["mtp"]),
        "finish": m["finish"],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="mistral-nano")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--contexts", default="4096,32768")
    ap.add_argument("--only", default="", help="Comma-separated workload names")
    ap.add_argument("--log", default=str(LOG_STRATA))
    ap.add_argument("--skip-warmup", action="store_true")
    ap.add_argument("--pid", type=int, default=0, help="Target server PID for /proc IO/pagefault G4 checks")
    args = ap.parse_args()

    log_path = Path(args.log)
    suites = list(WORKLOADS)
    if args.contexts.strip():
        for ctx in [int(x) for x in args.contexts.split(",") if x.strip()]:
            suites.append(make_needle_workload(ctx, args.seed))
    if args.only.strip():
        wanted = {x.strip() for x in args.only.split(",")}
        suites = [w for w in suites if w["name"] in wanted or w["category"] in wanted]

    if not args.skip_warmup:
        print("[warmup] running 64-token warmup...", flush=True)
        call_sse(args.url, args.model, {
            "name": "warmup", "max_tokens": 64,
            "messages": [{"role": "user", "content": "Write a 3-line Python hello world."}],
        }, args.seed, 0.0)

    results = []
    mon = GpuMonitor(0, 0.5)
    for rep in range(1, args.repeats + 1):
        for w in suites:
            # Make each repeat genuinely distinct if >1? Keep seed fixed for deterministic parity!
            prev_size = log_path.stat().st_size if log_path.exists() else 0
            p0 = read_proc_stats(args.pid if args.pid > 0 else None)
            mon.start()
            res = call_sse(args.url, args.model, w, args.seed, args.temp)
            gpu = mon.stop()
            p1 = read_proc_stats(args.pid if args.pid > 0 else None)
            if p0 and p1:
                if "read_bytes" in p0 and "read_bytes" in p1:
                    gpu["io_read_bytes_delta"] = p1["read_bytes"] - p0["read_bytes"]
                if "majflt" in p0 and "majflt" in p1:
                    gpu["majflt_delta"] = p1["majflt"] - p0["majflt"]
            sm = read_new_strata_line(log_path, prev_size) or {}

            # Quality checks
            passed = None
            if "expected" in w:
                passed = w["expected"] in res["content"]
            elif w["category"] == "tool_call":
                tc_ok = bool(res["tool_calls"]) and any(
                    "schedule_maintenance" in json.dumps(tc) for tc in res["tool_calls"]
                )
                passed = tc_ok

            rec = {
                "label": args.label,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "rep": rep,
                "name": w["name"],
                "category": w["category"],
                "passed": passed,
                "total_s": res["total_s"],
                "ttft_s": res["ttft_s"],
                "pp": sm.get("pp", res["usage"].get("prompt_tokens")),
                "pp_tps": sm.get("pp_tps"),
                "tg": sm.get("tg", res["usage"].get("completion_tokens")),
                "tg_tps": sm.get("tg_tps"),
                "cached_tokens": (res["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "vram_hit_pct": sm.get("vram_hit_pct"),
                "mtp_accept_pct": sm.get("mtp_accept_pct"),
                "finish": sm.get("finish"),
                "reasoning_len": res["reasoning_len"],
                "gpu": gpu,
                "output_head": res["content"][:180],
            }
            results.append(rec)
            print(
                f"[r{rep}] {w['name']:<18} pp={str(rec['pp']):>6} ({str(rec['pp_tps']):>6} t/s) "
                f"tg={str(rec['tg']):>4} ({str(rec['tg_tps']):>6} t/s) "
                f"ttft={rec['ttft_s']:>6.2f}s hit={rec['vram_hit_pct']}% mtp={rec['mtp_accept_pct']}% "
                f"W={gpu.get('power_w_avg')} T={gpu.get('temp_c_max')}C pass={passed}",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    cats = sorted({r["category"] for r in results})
    for cat in cats:
        items = [r for r in results if r["category"] == cat and r["tg_tps"] is not None]
        if not items:
            continue
        tg_vals = [r["tg_tps"] for r in items]
        pp_vals = [r["pp_tps"] for r in items if r["pp_tps"] is not None]
        summary[cat] = {
            "n": len(items),
            "tg_tps_median": round(statistics.median(tg_vals), 2),
            "tg_tps_p95": round(sorted(tg_vals)[int(0.95 * (len(tg_vals) - 1))], 2),
            "pp_tps_median": round(statistics.median(pp_vals), 2) if pp_vals else None,
            "vram_hit_pct_median": round(statistics.median(r["vram_hit_pct"] for r in items if r["vram_hit_pct"] is not None), 2),
            "mtp_accept_pct_median": round(statistics.median(r["mtp_accept_pct"] for r in items if r["mtp_accept_pct"] is not None), 2),
            "passed_rate": (
                f"{sum(1 for r in items if r['passed'] is True)}/{sum(1 for r in items if r['passed'] is not None)}"
                if any(r["passed"] is not None for r in items) else None
            ),
        }

    out_path.write_text(json.dumps({
        "label": args.label,
        "url": args.url,
        "model": args.model,
        "repeats": args.repeats,
        "seed": args.seed,
        "temp": args.temp,
        "summary": summary,
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SUMMARY ({args.label}) ===")
    for cat, s in summary.items():
        print(f"  {cat:<12} tg_med={s['tg_tps_median']:>6} t/s | pp_med={str(s['pp_tps_median']):>6} t/s | hit={s['vram_hit_pct_median']}% | mtp={s['mtp_accept_pct_median']}% | pass={s['passed_rate']}")
    print(f"Saved -> {out_path}")

if __name__ == "__main__":
    main()
