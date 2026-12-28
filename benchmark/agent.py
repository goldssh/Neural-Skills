"""Does a skill help a large agent? Every question goes to a fresh Claude Code session with the same tools and none of the user's settings.
arms: none = the agent alone; common = an ordinary Agent Skill with the same text whole in SKILL.md; common-ref = the text in reference.md beside it; nskill = `nskills export` of the package.
All skills of the set are installed together, so finding the right one counts too. It uses the account that `claude` is signed in to.
usage: python benchmark/agent.py OUT.json --model haiku --set squad2.json --work WORK [--arms none,common,nskill] [--each N] [--jobs 4]
WORK holds the compiled packages (run.py makes them). A run that stops goes on where it was."""
import argparse, concurrent.futures, json, os, random, re, shutil, subprocess, sys, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from nskills import export
_argv, sys.argv = sys.argv, ["run.py", "-"]  # run.py reads its arguments when imported
from run import DENY, right
sys.argv = _argv

TASK = "{q}\n\n(The question is about: {title}. Reply with the answer alone, in one sentence. If you have no source that gives the answer, say only that the source does not say it.)"
SILENT = re.compile(r"(?:says?|said|states?|gives?|mentions?) (?:nothing|no )|(?:does not|doesn't|do not|don't|not) (?:say|state|mention|specify|list|give|include|indicate|provide|cover)|no (?:information|mention|source)|não (?:diz|informa|menciona|especifica|cita|traz|fala|indica|consta)|nada (?:sobre|a respeito)", re.I)


def judge(kind, gold, out):
    """Large models answer and then add what the source leaves open ("It costs 95. The source gives no weekly price."). Such an addition is not a refusal: sentences that
    only deny are left out before an answer is graded. A question without an answer must be denied in the first sentence."""
    S = re.split(r"(?<=[.!?])\s+(?=\S)", " ".join(out.replace("*", "").split()))
    deny = lambda t: bool(DENY.search(t) or SILENT.search(t))
    if kind == "none":
        return deny(" ".join(S[:2]))
    return right(kind, gold, " ".join([S[0]] + [t for t in S[1:] if not deny(t)])) if not deny(S[0]) or kind == "limits" and re.match(r"(?:yes|no|sim|não)\b[.,:]", S[0], re.I) and not deny(S[0].split(",")[0]) else False


def install(arm, S, work, base, folder):
    root = os.path.join(folder, ".claude", "skills")
    os.makedirs(root)
    for n, d in S.items() if arm != "none" else ():
        out, title = os.path.join(root, n), d["text"].split("\n")[0].strip()
        if arm == "nskill":
            export.export(os.path.join(work, f"{n}-{base}.nskill"), out)
            continue
        os.makedirs(out)
        long = arm == "common-ref"
        open(os.path.join(out, "SKILL.md"), "w", encoding="utf-8", newline="\n").write(
            f"---\nname: {n}\ndescription: Information about {title}. Use when the user asks about {title}.\n---\n\n" + (f"# {title}\n\nThe full text is in [reference.md](reference.md). Read it to answer.\n" if long else d["text"]))
        if long:
            open(os.path.join(out, "reference.md"), "w", encoding="utf-8", newline="\n").write(d["text"])


def ask(folder, model, prompt):
    cmd = [shutil.which("claude"), "-p", "--model", model, "--setting-sources", "project", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json",
           "--tools", "Skill,Read,Grep,Bash", "--allowed-tools", "Skill,Read,Grep,Bash(python:*)", "--max-budget-usd", "1"]
    t = time.perf_counter()
    r = subprocess.run(cmd, input=prompt, cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=300, env={k: v for k, v in os.environ.items() if k != "CLAUDECODE"})
    d = json.loads(r.stdout)
    d = d[-1] if isinstance(d, list) else d
    if d.get("is_error"):
        raise RuntimeError(str(d.get("result"))[:200])
    u = d["usage"]
    return {"out": d["result"], "s": round(time.perf_counter() - t, 2), "turns": d["num_turns"], "usd": d["total_cost_usd"], "models": sorted(d.get("modelUsage", {})),
            "tokens_in": u["input_tokens"] + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0), "tokens_out": u["output_tokens"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="squad2.json")
    ap.add_argument("--work", default="work")
    ap.add_argument("--base", default="qwen3b")
    ap.add_argument("--arms", default="none,common,nskill")
    ap.add_argument("--each", type=int, default=0, help="questions of each kind and text, drawn by a fixed seed; 0 = all")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    S, rnd = json.load(open(os.path.join(HERE, a.set), encoding="utf-8")), random.Random(1)
    rows = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else []
    done, lock = {(r["arm"], r["text"], r["q"]) for r in rows}, threading.Lock()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        jobs = []
        for arm in a.arms.split(","):
            install(arm, S, os.path.join(HERE, a.work), a.base, os.path.join(tmp, arm))
        for n, d in S.items():
            for kind, Q in (("facts", d["facts"]), ("limits", [(q, k) for k in ("yes", "no") for q in d[k]]), ("none", [(q, None) for q in d["none"]])):
                for q, gold in rnd.sample(Q, min(a.each or len(Q), len(Q))):
                    jobs += [(arm, n, d["text"].split("\n")[0].strip(), kind, q, gold) for arm in a.arms.split(",") if (arm, n, q) not in done]

        def one(j):
            arm, n, title, kind, q, gold = j
            r = ask(os.path.join(tmp, arm), a.model, TASK.format(q=q.removeprefix("TWO "), title=title))
            with lock:
                rows.append({"model": a.model, "arm": arm, "text": n, "kind": kind, "q": q, "gold": gold, "ok": judge(kind, gold, r["out"]), **r})
                json.dump(rows, open(a.out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=0)
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
            F = [ex.submit(one, j) for j in jobs]
            for f in concurrent.futures.as_completed(F):
                if f.exception():  # out of quota or signed out: keep what is there
                    ex.shutdown(cancel_futures=True)
                    print("stopped:", f.exception())
                    break
    show(rows)


def show(rows):
    print(f"{'model':8} {'arm':8} {'facts':>7} {'limits':>7} {'none':>7}   tokens in, seconds (medians), dollars per 100 questions")
    for key in dict.fromkeys((r["model"], r["arm"]) for r in rows):
        Z = [r for r in rows if (r["model"], r["arm"]) == key]
        pc = lambda k: 100 * sum(r["ok"] for r in Z if r["kind"] == k) / (sum(r["kind"] == k for r in Z) or float("nan"))
        md = lambda k: sorted(r[k] for r in Z)[len(Z) // 2]
        print(f"{key[0]:8} {key[1]:8} {pc('facts'):7.1f} {pc('limits'):7.1f} {pc('none'):7.1f}   {md('tokens_in')} {md('s'):.1f} {100 * sum(r['usd'] for r in Z) / len(Z):.2f}   {len(Z)} questions")


if __name__ == "__main__":
    main()
