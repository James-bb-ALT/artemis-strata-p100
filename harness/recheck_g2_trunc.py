#!/usr/bin/env python3
"""Recheck HumanEval/81, MBPP/165 (hit max_tokens=1024 in G2_B_win) and MBPP/434 at max_tokens=2048."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bench_g2_full as g2

tasks = [json.loads(line) for line in pathlib.Path("/srv/ai/projects/m5n-opt/artifacts/g2_tasks_90.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
targets = [t for t in tasks if t["id"] in ("HumanEval/81", "MBPP/165", "MBPP/434")]
out = []
for rep in (1, 2):
    for t in targets:
        try:
            content, usage, dt = g2.chat(
                "http://127.0.0.1:18081", "mistral-nano",
                [{"role": "system", "content": "You are a precise Python programmer. Output only a ```python``` code block with the complete solution."},
                 {"role": "user", "content": t["prompt"]}],
                2048, 0.0, 42,
            )
            code = g2.extract_code(content)
            if t["suite"] == "humaneval" and f"def {t['entry_point']}" in code:
                test_src = "{COMPLETION}\n\n" + t["test_code"].split("{COMPLETION}\n\n", 1)[1]
            else:
                test_src = t["test_code"]
            ok, err = g2.run_test(test_src, code)
            rec = {"rep": rep, "id": t["id"], "passed": ok, "tokens": usage.get("completion_tokens"), "wall_s": round(dt, 2), "err": err}
        except Exception as e:
            rec = {"rep": rep, "id": t["id"], "passed": False, "err": f"exc:{str(e)[:120]}"}
        out.append(rec)
        print(f"[recheck r{rep}] {rec['id']}: passed={rec['passed']} tokens={rec.get('tokens')} wall={rec.get('wall_s')}s err={rec['err']}", flush=True)
if len(sys.argv) > 1:
    pathlib.Path(sys.argv[1]).write_text(json.dumps(out, indent=2), encoding="utf-8")
