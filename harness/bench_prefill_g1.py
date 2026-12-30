#!/usr/bin/env python3
"""Fast prefill-only benchmark + 3-needle + G1 parity capture/compare."""
import argparse, json, re, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_m5n as bm

UNIT = (
    "Log entry: subsystem health nominal; memory pool synchronized across all channels; "
    "scheduler latency within tolerance; checkpoint metadata validated cleanly.\n"
)
TOKS_PER_LINE = 24.88

def make_3needle(ctx_toks: int, seed: int = 42):
    m1, m2, m3 = f"ALFA-{ctx_toks}-{seed*17+3}-K9Q", f"BETA-{ctx_toks}-{seed*31+7}-M4W", f"GAMMA-{ctx_toks}-{seed*43+11}-X8Z"
    n_lines = max(30, int((ctx_toks - 100) / TOKS_PER_LINE))
    lines = [UNIT] * n_lines
    lines[n_lines // 10] = f"IMPORTANT SECRET MARKER START: {m1}\n"
    lines[n_lines // 2] = f"IMPORTANT SECRET MARKER MIDDLE: {m2}\n"
    lines[(n_lines * 9) // 10] = f"IMPORTANT SECRET MARKER END: {m3}\n"
    text = (
        "Read the log below and list ALL THREE secret markers (START, MIDDLE, END) verbatim. "
        "Reply with ONLY the three markers.\n"
        + "".join(lines)
        + "\nOutput START, MIDDLE, END markers now:"
    )
    return [{"role": "user", "content": text}], [m1, m2, m3]

def call_full(url: str, model: str, messages: list, max_tokens: int = 256, seed: int = 42, temp: float = 0.0):
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temp, "seed": seed, "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    content, rc, usage = [], [], {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            s = raw.decode("utf-8", errors="replace").strip()
            if not s.startswith("data:"): continue
            b = s[5:].strip()
            if b == "[DONE]": break
            obj = json.loads(b)
            if obj.get("usage"): usage = obj["usage"]
            ch = obj.get("choices") or []
            if not ch: continue
            d = ch[0].get("delta") or {}
            c, r = d.get("content") or "", d.get("reasoning_content") or ""
            if (c or r) and ttft is None: ttft = time.perf_counter() - t0
            if c: content.append(c)
            if r: rc.append(r)
    dt = time.perf_counter() - t0
    return {"content": "".join(content), "reasoning": "".join(rc), "usage": usage, "ttft_s": round(ttft or dt, 3), "total_s": round(dt, 3)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="mistral-nano")
    ap.add_argument("--label", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--targets", default="4096,32768,64000")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--short-g1", action="store_true")
    args = ap.parse_args()

    log_path = Path(args.log)
    ref = json.loads(Path(args.ref).read_text())["results"] if args.ref and Path(args.ref).exists() else {}
    ref_map = {r["name"]: r for r in ref} if isinstance(ref, list) else {}

    rows = []
    if args.short_g1:
        w = next(x for x in bm.WORKLOADS if x["name"] == "code_new_avl")
        prev = log_path.stat().st_size if log_path.exists() else 0
        res = call_full(args.url, args.model, w["messages"], max_tokens=256)
        time.sleep(0.1)
        sm = bm.read_new_strata_line(log_path, prev) or {}
        comb = (res["reasoning"] + "\n" + res["content"]).strip()
        eq = (comb == ref_map["short_avl"]["combined"]) if "short_avl" in ref_map else None
        rows.append({"name": "short_avl", "pp": sm.get("pp"), "pp_tps": sm.get("pp_tps"), "tg": sm.get("tg"), "tg_tps": sm.get("tg_tps"), "hit": sm.get("vram_hit_pct"), "mtp": sm.get("mtp_accept_pct"), "g1_exact": eq, "combined": comb})
        print(f"[{args.label}] short_avl pp={sm.get('pp')} ({sm.get('pp_tps')} t/s) tg={sm.get('tg')} ({sm.get('tg_tps')} t/s) g1={eq}", flush=True)

    for tgt in [int(x) for x in args.targets.split(",") if x.strip()]:
        msgs, markers = make_3needle(tgt, seed=42)
        prev = log_path.stat().st_size if log_path.exists() else 0
        res = call_full(args.url, args.model, msgs, max_tokens=args.max_tokens)
        time.sleep(0.1)
        sm = bm.read_new_strata_line(log_path, prev) or {}
        n_c = sum(m in res["content"] for m in markers)
        n_b = sum(m in (res["content"] + res["reasoning"]) for m in markers)
        comb = (res["reasoning"] + "\n" + res["content"]).strip()
        nm = f"pf_{tgt}"
        eq = (comb == ref_map[nm]["combined"]) if nm in ref_map else None
        rows.append({
            "name": nm, "target": tgt, "pp": sm.get("pp", res["usage"].get("prompt_tokens")),
            "pp_tps": sm.get("pp_tps"), "tg": sm.get("tg", res["usage"].get("completion_tokens")),
            "tg_tps": sm.get("tg_tps"), "ttft_s": res["ttft_s"], "total_s": res["total_s"],
            "hit": sm.get("vram_hit_pct"), "mtp": sm.get("mtp_accept_pct"),
            "needles_content": n_c, "needles_both": n_b, "g1_exact": eq,
            "combined": comb if not args.ref else comb[:200],
        })
        print(f"[{args.label}] {nm:<9} pp={str(rows[-1]['pp']):>6} ({str(rows[-1]['pp_tps']):>6} t/s) ttft={res['ttft_s']:>6.2f}s tg={str(rows[-1]['tg']):>3} ({str(rows[-1]['tg_tps']):>6} t/s) hit={rows[-1]['hit']}% needles={n_c}/3 (both={n_b}/3) g1={eq}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"label": args.label, "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
