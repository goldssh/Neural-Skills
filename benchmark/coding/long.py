"""Round 21, part W: all 25 tasks one after another in ONE conversation per arm (17 of tasks.py, 8 of tasks2.py, order by seed), each in a file of its own. The handbook holds all three manuals.
usage: long.py OUT.json --model haiku [--arms ...] [--seeds 1]"""
import argparse, concurrent.futures, json, os, random, shutil, sys, tempfile, threading
H = os.path.dirname(os.path.abspath(__file__)); argv, sys.argv = sys.argv, ["x"]; sys.path.insert(0, H); import run_code as R, tasks, tasks2, regrade; sys.argv = argv
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--arms", default="common-index,common-search,nskill-hook"); ap.add_argument("--seeds", type=int, default=1); a = ap.parse_args()
S = {"halden-handbook": {"lang": "en", "text": R.handbook2()}}; C = json.loads(json.dumps({**tasks.cases(), **tasks2.cases()})); ASK = {**tasks.ASK, **tasks2.ASK}; rows = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else []; lock = threading.Lock()
cmd = R.agent.command; R.agent.command = lambda m, f: [x.replace("Skill,Read,Grep,Bash", "Skill,Read,Grep,Write,Edit,Bash", 1) if x.startswith("Skill,Read,Grep,Bash") else x for x in cmd(m, f)]
def one(j):
    arm, seed = j; root = tempfile.mkdtemp(prefix="nsk-code-"); f = os.path.join(root, "w"); os.makedirs(f); T = list(ASK); random.Random(seed).shuffle(T)
    try:
        R.agent.install(arm, S, "none", "qwen3b", f); R.fence(root, f); out = R.agent.session(f, a.model, [tasks.PROMPT.format(ask=ASK[t]).replace("solution.py", t + ".py") for t in T]); n = len(R.calls(root))
        for i, (t, r) in enumerate(zip(T, out)):
            d = tempfile.mkdtemp(); p = os.path.join(f, t + ".py"); code = open(p, encoding="utf-8").read() if os.path.exists(p) else None
            if code: open(os.path.join(d, "solution.py"), "w", encoding="utf-8").write(code)
            g = R.grade(d, t, C[t]); shutil.rmtree(d, ignore_errors=True); r.update(arm=arm, seed=seed, place=i + 1, task=t, model=a.model, cases=g[1:], error=g[0], ok=all(g[1:]), code=code, calls_in_session=n); r["right"] = regrade.also(r)
        with lock: rows.extend(out); json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    except Exception as e: print("failed", arm, seed, repr(e)[:300], flush=True)
    finally: shutil.rmtree(root, ignore_errors=True)
done = {(r["arm"], r["seed"]) for r in rows}
with concurrent.futures.ThreadPoolExecutor(3) as ex: list(ex.map(one, [(m, s) for s in range(1, a.seeds + 1) for m in a.arms.split(",") if (m, s) not in done]))
for m in a.arms.split(","):
    X = [r for r in rows if r["arm"] == m]
    if X: print(f"{a.model} {m:14s} done {sum(r['right'] for r in X)}/{len(X)} (strict {sum(r['ok'] for r in X)}) usd {sum(r['usd'] for r in X):.3f} first {sum(r['usd'] for r in X if r['place'] == 1):.3f} tokens in {sum(r['tokens_in'] for r in X)} out {sum(r['tokens_out'] for r in X)} tools {sum({r['seed']: r['calls_in_session'] for r in X}.values())} s {sum(r['s'] for r in X):.0f} missed {[r['task'] for r in X if not r['right']]}")
