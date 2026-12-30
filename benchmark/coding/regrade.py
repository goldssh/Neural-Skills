"""Part W, results. Three tasks turned out to be ambiguous (the priority in a job key may be the given or the raised one; the class may follow the true or the chargeable weight; units in quarantine may stand on the shelf or not): both readings count, for every arm; the strict grade is shown too.
usage: regrade.py [../results/coding.json]"""
import json, os, sys, tempfile, subprocess, numpy as np, tasks, tasks2
def pc(g, l, w, h, s): r = tasks2.parcel_class(g, l, w, h, s); return ["light" if g <= 2000 else "medium" if g <= 15000 else "heavy", r[1]]
def sc(shelf, ret, res, q, now): n = shelf - q + sum(r["units"] for r in ret if r["checked"]) - sum(r["units"] for r in res if now - r["time"] <= 48 * 3600); return "0!" if n < 0 else str(n)
def jk(tenant, body, time): k = tasks.job_key(tenant, body, time); return k.rsplit("-p", 1)[0] + f"-p{min(9, body['priority'] + 2)}" if body.get("class") == "audit" else k
ALT = {"parcel_class": pc, "stock_count": sc, "job_key": jk}; CASES = {**tasks2.cases(), **tasks.cases()}
def also(r):
    if r["ok"] or r["task"] not in ALT or not r["code"]: return r["ok"]
    d = tempfile.mkdtemp(); open(d + "/solution.py", "w", encoding="utf-8").write(r["code"]); C = [a for a, _ in CASES[r["task"]]]
    p = subprocess.run([sys.executable, "-c", f"import json,sys,solution; print(json.dumps([solution.{r['task']}(*a) for a in json.load(sys.stdin)]))"], input=json.dumps(C), capture_output=True, text=True, cwd=d); return p.returncode == 0 and json.loads(p.stdout) == json.loads(json.dumps([ALT[r["task"]](*a) for a in C]))
if __name__ == "__main__":
    P = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "../results/coding.json", encoding="utf-8")); allr = []
    for f in ("wf_haiku", "wf_sonnet", "wf_opus", "w_sonnet", "w_opus"):
        X = [r for r in P if r["run"] == f]; [r.update(right=also(r), set=f) for r in X]; allr += X
        for m in ("none", "common-index", "common-search", "nskill-hook"):
            Y = [r for r in X if r["arm"] == m]
            if Y: print(f"{f:10s} {m:14s} done {sum(r['right'] for r in Y)}/{len(Y)} (strict {sum(r['ok'] for r in Y)}) usd {sum(r['usd'] for r in Y):.3f} tokens in {sum(r['tokens_in'] for r in Y) // len(Y)} out {sum(r['tokens_out'] for r in Y) // len(Y)} tools {np.mean([len(r['calls']) for r in Y]):.1f} s {np.mean([r['s'] for r in Y]):.0f}  missed {[r['task'] for r in Y if not r['right']]}")
    A = {}; [A.setdefault((r["set"], r["task"]), {}).__setitem__(r["arm"], r) for r in allr]; K = [k for k, v in A.items() if {"common-index", "common-search", "nskill-hook"} <= set(v)]; T = sorted({k[1] for k in K}); rng = np.random.RandomState(0)
    for riv in ("common-index", "common-search"):
        for g in ("right", "ok"):
            by = [np.array([int(A[k]["nskill-hook"][g]) - int(A[k][riv][g]) for k in K if k[1] == t]) for t in T]; b = [100 * np.concatenate([by[i] for i in rng.randint(len(T), size=len(T))]).mean() for _ in range(5000)]; print(f"ours minus {riv} ({g}): {100 * np.concatenate(by).mean():+.1f} [{np.quantile(b, .025):+.1f}, {np.quantile(b, .975):+.1f}] on {len(K)} pairs")
