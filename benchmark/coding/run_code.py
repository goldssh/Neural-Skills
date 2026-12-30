"""Round 21, part W: programming tasks for Claude Code, each in a fresh session, graded by running the written code against hidden cases. Goes on where it stopped.
usage: run_code.py OUT.json --model haiku [--arms none,common-index,common-search,nskill,nskill-hook] [--tasks a,b] [--jobs 4]"""
import argparse, concurrent.futures, json, os, subprocess, sys, tempfile, threading, random, shutil
H = os.path.dirname(os.path.abspath(__file__)); PUB = os.environ.get("PUB", os.path.abspath(os.path.join(H, "../.."))); sys.path[:0] = [H, PUB, os.path.join(PUB, "benchmark")]
argv, sys.argv = sys.argv, ["x", "-"]; import agent, tasks, tasks2; sys.argv = argv
def handbook():
    f = os.path.join(H, "handbook.txt")
    if not os.path.exists(f):
        import pyarrow.parquet as pq, re; D = {}
        for r in pq.read_table(os.path.join(H, "../../data/repliqa/r0.parquet"), columns=["document_id", "document_topic", "document_extracted"]).to_pylist():
            if r["document_topic"] == "Company Policies": D[r["document_id"]] = r["document_extracted"]
        pick = random.Random(2108).sample(sorted(D), 12); ch = []
        for k in pick:
            p = [" ".join(x.split()) for x in re.split(r"\n\s*\n", D[k]) if x.strip()]; h = p[0] if len(p[0].split()) <= 14 else " ".join(p[0].split()[:9]); ch.append(h.strip(" .:") + "\n\n" + "\n\n".join(p[1:] if len(p[0].split()) <= 14 else p))
        own = [open(os.path.join(H, n), encoding="utf-8").read().split("\n", 2)[2].strip() for n in ("kestrel.txt", "orrery.txt")]; own = [o.replace("\nWho to ask\n", "\nWho to ask about Kestrel\n") for o in own]
        ch[4:4] = [own[0]]; ch[10:10] = [own[1]]; open(f, "w", encoding="utf-8", newline="\n").write("Halden Works Company Handbook\n\n" + "\n\n".join(ch) + "\n")
    return open(f, encoding="utf-8").read()
def handbook2():
    """The same handbook with the third manual before its last chapter but one."""
    t = handbook(); own = open(os.path.join(H, "tarn.txt"), encoding="utf-8").read().split("\n", 2)[2].strip(); i = t.index("Introduction: The Rise of Remote Work"); return t[:i] + own + "\n\n" + t[i:]
GRADE = """import json, sys, datetime
sys.path.insert(0, sys.argv[1]); sys.path.insert(1, sys.argv[2]); name = sys.argv[3]; C = json.load(open(sys.argv[4], encoding='utf-8')); out = []
try:
    import solution; f = getattr(solution, name)
except BaseException as e: print(json.dumps([str(e)[:200]] + [False] * len(C))); sys.exit()
import tasks
for a, want in C:
    try: got = tasks.play(name, f, a) if name in ('fetch_all', 'send_request') else f(*a)
    except ValueError: got = 'raises'
    except Exception as e: got = 'broke ' + repr(e)[:80]
    try: out.append(json.loads(json.dumps(got)) == want)
    except Exception: out.append(False)
print(json.dumps([''] + out))"""
def fence(root, folder):
    """Every session is kept inside its own folder (gate.py)."""
    p = os.path.join(folder, ".claude"); os.makedirs(p, exist_ok=True); f = os.path.join(p, "settings.json"); s = json.load(open(f)) if os.path.exists(f) else {}
    s.setdefault("hooks", {})["PreToolUse"] = [{"hooks": [{"type": "command", "command": f'"{sys.executable}" "{os.path.join(H, "gate.py")}" "{root}"'.replace("\\", "/"), "timeout": 20}]}]; json.dump(s, open(f, "w"))
def calls(root):
    f = os.path.join(root, "calls.jsonl"); return [json.loads(l) for l in open(f, encoding="utf-8")] if os.path.exists(f) else []
def grade(folder, name, C):
    if not os.path.exists(os.path.join(folder, "solution.py")): return ["no file"] + [False] * len(C)
    t = tempfile.mkdtemp(); json.dump(C, open(os.path.join(t, "c.json"), "w", encoding="utf-8")); open(os.path.join(t, "g.py"), "w").write(GRADE)
    try: r = subprocess.run([sys.executable, os.path.join(t, "g.py"), folder, H, name, os.path.join(t, "c.json")], capture_output=True, text=True, encoding="utf-8", timeout=60, cwd=t); return json.loads(r.stdout.strip().split("\n")[-1])
    except Exception as e: return [repr(e)[:200]] + [False] * len(C)
    finally: shutil.rmtree(t, ignore_errors=True)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--arms", default="none,common-index,common-search,nskill,nskill-hook"); ap.add_argument("--tasks", default=""); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--fresh", action="store_true"); a = ap.parse_args(); Tk = tasks2 if a.fresh else tasks
    S = {"halden-handbook": {"lang": "en", "text": handbook2() if a.fresh else handbook()}}; C = json.loads(json.dumps(Tk.cases())); rows = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else []; done = {(r["arm"], r["task"]) for r in rows}; lock = threading.Lock()
    jobs = [(m, t) for t in (a.tasks.split(",") if a.tasks else Tk.ASK) for m in a.arms.split(",") if (m, t) not in done]; cmd = agent.command; agent.command = lambda m, f: [x.replace("Skill,Read,Grep,Bash(python:*)", "Skill,Read,Grep,Write,Edit,Bash(python:*)").replace("Skill,Read,Grep,Bash", "Skill,Read,Grep,Write,Edit,Bash") if x == "Skill,Read,Grep,Bash" else x.replace("Skill,Read,Grep,Bash(python:*)", "Skill,Read,Grep,Write,Edit,Bash(python:*)") for x in cmd(m, f)]
    def one(j):
        arm, t = j; root = tempfile.mkdtemp(prefix="nsk-code-"); folder = os.path.join(root, "w"); os.makedirs(folder)
        try:
            agent.install(arm, S, "none", "qwen3b", folder); fence(root, folder); r = agent.ask(folder, a.model, tasks.PROMPT.format(ask=Tk.ASK[t])); g = grade(folder, t, C[t]); p = os.path.join(folder, "solution.py"); r.update(calls=calls(root), arm=arm, task=t, model=a.model, error=g[0], cases=g[1:], ok=all(g[1:]), code=open(p, encoding="utf-8").read() if os.path.exists(p) else None)
            with lock: rows.append(r); json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0); print(arm, t, r["ok"], f"{sum(g[1:])}/{len(g) - 1}", f"{r['usd']:.3f}", r["turns"], r["s"], flush=True)
        except Exception as e: print("failed, asked again at the next start:", arm, t, repr(e)[:200], flush=True)
        finally: shutil.rmtree(root, ignore_errors=True)
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex: list(ex.map(one, jobs))
    for m in dict.fromkeys(r["arm"] for r in rows): X = [r for r in rows if r["arm"] == m]; n = len(X); print(f"{m:14s} done {sum(r['ok'] for r in X)}/{n} cases {100 * sum(sum(r['cases']) / len(r['cases']) for r in X) / n:.1f} % usd {sum(r['usd'] for r in X):.3f} tokens in {sum(r['tokens_in'] for r in X) // n} out {sum(r['tokens_out'] for r in X) // n} turns {sum(r['turns'] for r in X) / n:.1f} s {sum(r['s'] for r in X) / n:.0f}")
if __name__ == "__main__": main()
