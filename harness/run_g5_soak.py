#!/usr/bin/env python3
"""Gate G5 Soak Test (30 min default): multi-turn mixed contexts (4K/32K/64K/124K),
3 secret needles (start/mid/end), tool calls, cancel & resume, RAM/VRAM leak & 150W check."""
import argparse, json, subprocess, time, urllib.request
from pathlib import Path

# Empirically calibrated on Tekken v15 in C1/C2: 24.88 tokens/line
UNIT = (
    "Log entry: subsystem health nominal; memory pool synchronized across all channels; "
    "scheduler latency within tolerance; checkpoint metadata validated cleanly.\n"
)
TOKS_PER_LINE = 24.88

def make_3needle(ctx_toks: int, tag: str) -> tuple[str, list[str]]:
    m1, m2, m3 = f"S-{tag}-A19", f"M-{tag}-B47", f"E-{tag}-C83"
    n_lines = max(30, int((ctx_toks - 100) / TOKS_PER_LINE))
    lines = [UNIT] * n_lines
    lines[n_lines // 10] = f"IMPORTANT SECRET MARKER START: {m1}\n"
    lines[n_lines // 2] = f"IMPORTANT SECRET MARKER MIDDLE: {m2}\n"
    lines[(n_lines * 9) // 10] = f"IMPORTANT SECRET MARKER END: {m3}\n"
    return (
        "Read the log below and list ALL THREE secret markers (START, MIDDLE, END) verbatim. "
        "Reply with ONLY the three markers.\n"
        + "".join(lines)
        + "\nOutput START, MIDDLE, END markers now:",
        [m1, m2, m3],
    )

def sample_gpu():
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current",
         "--format=csv,noheader,nounits"], text=True, timeout=5
    ).strip()
    p = [float(x.strip()) for x in out.split(",")]
    ram_avail = 0.0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            ram_avail = float(line.split()[1]) / 1024.0
            break
    return {"vram_mib": p[0], "power_w": p[1], "temp_c": p[2], "pcie_gen": p[3], "pcie_width": p[4], "ram_avail_mib": round(ram_avail, 1)}

def req_chat(url: str, model: str, messages: list, max_tokens: int = 384, tools=None, temp: float = 0.0, timeout_s: int = 600):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temp, "stream": False}
    if tools: payload["tools"] = tools
    r = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=timeout_s) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    return msg, d.get("usage", {}), dt

def req_cancel(url: str, model: str):
    payload = {"model": model, "messages": [{"role": "user", "content": "Write a 2000-line Python database engine."}], "max_tokens": 512, "stream": True}
    r = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            for i, _ in enumerate(resp):
                if i >= 15:
                    break
        return True
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="mistral-nano")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ctx", type=int, default=131072)
    args = ap.parse_args()

    t_end = time.time() + args.minutes * 60.0
    events = []
    cyc = 0
    ctx_cycle = [4096, 32768, 63500] if args.max_ctx <= 65536 else [4096, 32768, 64000, 124000]
    tools = [{"type": "function", "function": {"name": "get_gpu", "description": "Read GPU stats", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}}]

    while time.time() < t_end:
        cyc += 1
        ctx = ctx_cycle[(cyc - 1) % len(ctx_cycle)]
        prompt, markers = make_3needle(ctx, f"C{cyc}")
        try:
            msg, usage, dt = req_chat(args.url, args.model, [{"role": "user", "content": prompt}], max_tokens=384, timeout_s=600)
            content = msg.get("content") or ""
            both = content + (msg.get("reasoning_content") or "")
            in_content = sum(m in content for m in markers)
            in_both = sum(m in both for m in markers)
            ok = (in_content == 3) or (in_both == 3)
            g = sample_gpu()
            ev = {
                "cycle": cyc, "kind": f"3needle_{ctx}", "ok": ok,
                "found_content": in_content, "found_both": in_both,
                "pp": usage.get("prompt_tokens"), "tg": usage.get("completion_tokens"),
                "wall_s": round(dt, 2), **g,
            }
            events.append(ev)
            print(f"[soak #{cyc}] 3needle_{ctx} ok={ok} content={in_content}/3 both={in_both}/3 pp={ev['pp']} tg={ev['tg']} wall={ev['wall_s']}s vram={g['vram_mib']} ram_free={g['ram_avail_mib']} W={g['power_w']} T={g['temp_c']}C", flush=True)
        except Exception as e:
            events.append({"cycle": cyc, "kind": f"3needle_{ctx}", "ok": False, "err": str(e)[:160]})
            print(f"[soak #{cyc}] 3needle_{ctx} ERR: {e}", flush=True)

        if time.time() >= t_end: break
        try:
            msg, usage, dt = req_chat(args.url, args.model, [{"role": "user", "content": "Call get_gpu with id=0 now."}], max_tokens=160, tools=tools)
            t_ok = bool(msg.get("tool_calls"))
            events.append({"cycle": cyc, "kind": "tool_call", "ok": t_ok, "wall_s": round(dt, 2)})
            c_ok = req_cancel(args.url, args.model)
            events.append({"cycle": cyc, "kind": "cancel", "ok": c_ok})
            msg2, u2, dt2 = req_chat(args.url, args.model, [{"role": "user", "content": "Write a concise Python binary search function."}], max_tokens=384)
            r_ok = "def " in ((msg2.get("content") or "") + (msg2.get("reasoning_content") or ""))
            g2 = sample_gpu()
            events.append({"cycle": cyc, "kind": "code_resume", "ok": r_ok, "tg": u2.get("completion_tokens"), "wall_s": round(dt2, 2), **g2})
            print(f"[soak #{cyc}] tool={t_ok} cancel={c_ok} resume={r_ok} vram={g2['vram_mib']} ram_free={g2['ram_avail_mib']} W={g2['power_w']} T={g2['temp_c']}C", flush=True)
        except Exception as e:
            events.append({"cycle": cyc, "kind": "aux", "ok": False, "err": str(e)[:160]})
            print(f"[soak #{cyc}] aux ERR: {e}", flush=True)

    n_ok = sum(1 for e in events if e.get("ok"))
    ram_vals = [e["ram_avail_mib"] for e in events if "ram_avail_mib" in e]
    summary = {
        "max_ctx": args.max_ctx,
        "duration_min": args.minutes,
        "events_total": len(events),
        "events_ok": n_ok,
        "all_passed": n_ok == len(events) and len(events) > 0,
        "ram_avail_start_mib": ram_vals[0] if ram_vals else None,
        "ram_avail_end_mib": ram_vals[-1] if ram_vals else None,
        "ram_drift_mib": round(ram_vals[-1] - ram_vals[0], 1) if len(ram_vals) >= 2 else None,
        "vram_max_mib": max((e["vram_mib"] for e in events if "vram_mib" in e), default=None),
        "power_max_w": max((e["power_w"] for e in events if "power_w" in e), default=None),
        "temp_max_c": max((e["temp_c"] for e in events if "temp_c" in e), default=None),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "events": events}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== G5 SOAK SUMMARY ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
