#!/usr/bin/env python3
"""Gate G1 Parity Checker: greedy token-for-token comparison over reasoning_content + content."""
import argparse, json, sys, urllib.request
from pathlib import Path

PROMPTS = [
    ("py_quicksort", [{"role": "user", "content": "Write a concise Python iterative quicksort function with type hints."}]),
    ("math_logic", [{"role": "user", "content": "Solve step by step: if 3x + 7 = 22 and y = x^2 - 2x, what is x + y?"}]),
    ("ptbr_explain", [{"role": "user", "content": "Explique em 4 frases técnicas como funciona a memória HBM2 em GPUs."}]),
]

def run_greedy(url: str, model: str, max_tokens: int, seed: int) -> dict:
    out = {}
    for name, msgs in PROMPTS:
        payload = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "seed": seed, "stream": False}
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        m = d["choices"][0]["message"]
        rc = m.get("reasoning_content") or ""
        ct = m.get("content") or ""
        out[name] = {"reasoning": rc, "content": ct, "combined": rc + "\n<END_THINK>\n" + ct}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="mistral-nano")
    ap.add_argument("--save", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cur = run_greedy(args.url, args.model, args.max_tokens, args.seed)
    if args.save:
        Path(args.save).write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved G1 reference -> {args.save} (lens={ {k: len(v['combined']) for k,v in cur.items()} })")
    if args.ref:
        ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
        ok_all = True
        for name in ref:
            a = ref[name]["combined"] if isinstance(ref[name], dict) else ref[name]
            b = cur.get(name, {}).get("combined", "")
            same = (a == b)
            if not same:
                ok_all = False
                i = 0
                while i < min(len(a), len(b)) and a[i] == b[i]:
                    i += 1
                print(f"[G1] {name}: DIFF at char {i}/{len(a)} | ref={a[max(0,i-20):i+40]!r} vs cur={b[max(0,i-20):i+40]!r}")
            else:
                print(f"[G1] {name}: EXACT MATCH ({len(a)} chars)")
        sys.exit(0 if ok_all else 2)

if __name__ == "__main__":
    main()
