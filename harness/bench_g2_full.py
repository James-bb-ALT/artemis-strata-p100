#!/usr/bin/env python3
"""Gate G2 (90-task HumanEval+MBPP + 3-Needle Long Context) & G6 (Wall-time-to-solution)."""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    # Fallback: strip leading prose before def/import/from
    for kw in ("import ", "from ", "def "):
        idx = text.find(kw)
        if idx >= 0:
            return text[idx:].strip()
    return text.strip()

def run_test(test_code: str, completion: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    src = test_code.replace("{COMPLETION}", completion)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(src)
        path = tf.name
    try:
        r = subprocess.run(
            [sys.executable, "-I", path],
            capture_output=True, text=True, timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if r.returncode == 0:
            return True, "ok"
        return False, (r.stderr or r.stdout or f"rc={r.returncode}").strip().splitlines()[-1][:160]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:160]
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

def chat(url: str, model: str, messages: list, max_tokens: int, temp: float, seed: int, timeout_s: int = 180):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    return content, usage, dt

def make_3needle_prompt(target_tokens: int, seed: int) -> tuple[str, list[str]]:
    # 3 distinct secret markers placed at ~10%, ~50%, ~90% of haystack
    m1 = f"ALFA-{seed*17+3}-K9Q"
    m2 = f"BETA-{seed*31+7}-M4W"
    m3 = f"GAMMA-{seed*43+11}-X8Z"
    unit = (
        "Log entry: subsystem health nominal; memory pool synchronized across all channels; "
        "scheduler latency within tolerance; checkpoint metadata validated cleanly.\n"
    )
    # ~28 tokens per line approx
    n_lines = max(30, target_tokens // 28)
    lines = [unit for _ in range(n_lines)]
    lines[n_lines // 10] = f"IMPORTANT SECRET MARKER START: {m1}\n"
    lines[n_lines // 2] = f"IMPORTANT SECRET MARKER MIDDLE: {m2}\n"
    lines[(n_lines * 9) // 10] = f"IMPORTANT SECRET MARKER END: {m3}\n"
    text = (
        "Read the log below and list ALL THREE secret markers (START, MIDDLE, END) verbatim.\n\n"
        + "".join(lines)
        + "\nList the exact 3 markers now:"
    )
    return text, [m1, m2, m3]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="mistral-nano")
    ap.add_argument("--label", required=True)
    ap.add_argument("--tasks", default="/srv/ai/projects/m5n-opt/artifacts/g2_tasks_90.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=90)
    ap.add_argument("--needles", default="4096,32768", help="Comma-separated 3-needle context sizes (0 to skip)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    t_start = time.perf_counter()
    results = []
    tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()][:args.limit]
    passed = 0
    total_tg = 0
    for i, t in enumerate(tasks, 1):
        try:
            content, usage, dt = chat(
                args.url, args.model,
                [{"role": "system", "content": "You are a precise Python programmer. Output only a ```python``` code block with the complete solution."},
                 {"role": "user", "content": t["prompt"]}],
                args.max_tokens, args.temp, args.seed,
            )
            code = extract_code(content)
            # For HumanEval, if completion re-defines the function, avoid duplicating prompt header
            if t["suite"] == "humaneval" and f"def {t['entry_point']}" in code:
                test_src = "{COMPLETION}\n\n" + t["test_code"].split("{COMPLETION}\n\n", 1)[1]
            else:
                test_src = t["test_code"]
            ok, err = run_test(test_src, code)
            ctok = int(usage.get("completion_tokens") or 0)
            total_tg += ctok
            if ok:
                passed += 1
            results.append({"id": t["id"], "suite": t["suite"], "passed": ok, "err": err, "tokens": ctok, "wall_s": round(dt, 3)})
            if i % 10 == 0 or i == len(tasks):
                print(f"[g2] {i}/{len(tasks)} pass={passed}/{i} ({100.0*passed/i:.1f}%) last={t['id']}:{ok}", flush=True)
        except Exception as e:
            results.append({"id": t["id"], "suite": t["suite"], "passed": False, "err": f"api:{str(e)[:120]}", "tokens": 0, "wall_s": 0.0})

    needle_results = []
    if args.needles.strip() and args.needles.strip() != "0":
        for ctx in [int(x) for x in args.needles.split(",") if x.strip()]:
            prompt, markers = make_3needle_prompt(ctx, args.seed)
            try:
                content, usage, dt = chat(
                    args.url, args.model,
                    [{"role": "user", "content": prompt}],
                    256, 0.0, args.seed, timeout_s=600,
                )
                hits = [m in content for m in markers]
                needle_results.append({
                    "target_ctx": ctx,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "markers_found": sum(hits),
                    "markers_total": 3,
                    "hits": hits,
                    "passed": all(hits),
                    "wall_s": round(dt, 2),
                })
                print(f"[g2-3needle] ctx={ctx} pp={usage.get('prompt_tokens')} found={sum(hits)}/3 wall={dt:.2f}s", flush=True)
            except Exception as e:
                needle_results.append({"target_ctx": ctx, "passed": False, "err": str(e)[:160]})

    total_wall = time.perf_counter() - t_start
    summary = {
        "label": args.label,
        "tasks_total": len(tasks),
        "tasks_passed": passed,
        "pass_rate_pct": round(100.0 * passed / len(tasks), 2) if tasks else 0.0,
        "he_passed": sum(1 for r in results if r["suite"] == "humaneval" and r["passed"]),
        "he_total": sum(1 for r in results if r["suite"] == "humaneval"),
        "mbpp_passed": sum(1 for r in results if r["suite"] == "mbpp" and r["passed"]),
        "mbpp_total": sum(1 for r in results if r["suite"] == "mbpp"),
        "total_completion_tokens": total_tg,
        "total_wall_s": round(total_wall, 2),
        "needles": needle_results,
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== G2 SUMMARY ({args.label}) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
