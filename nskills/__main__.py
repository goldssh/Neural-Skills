"""python -m nskills compile SOURCE.txt OUT.nskill --name NAME [--seed 0] [--plane context|weights] [--steps 200]
python -m nskills verify|inspect|validate SKILL.nskill
python -m nskills ask SKILL.nskill [SKILL.nskill ...] -q "question" [--skill NAME]   (NAME skips the routing) """
import argparse, json, logging, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from nskills import nformat


def unpractised(path):
    """Statements with too few training questions: for these the skill supplies the text, not learned weights."""
    from nskills.coverage import MIN_PRACTICE
    f = nformat.read_files(path, "context/")
    if "context/coverage.json" not in f:
        return None
    n, st = json.loads(f["context/coverage.json"])["practice"], json.loads(f["context/docs.json"])["statements"]
    return [s for s, k in zip(st, n) if k < MIN_PRACTICE]


def main():
    ap = argparse.ArgumentParser(prog="nskills", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("source")
    c.add_argument("out")
    c.add_argument("--name", required=True)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--steps", type=int, default=200, help="training steps, weights plane only")
    c.add_argument("--plane", choices=("context", "weights"), default="context")
    for n in ("verify", "inspect", "validate"):
        sub.add_parser(n).add_argument("skill")
    a = sub.add_parser("ask")
    a.add_argument("skills", nargs="+")
    a.add_argument("-q", "--question", required=True)
    a.add_argument("--skill")
    a = ap.parse_args()
    for o in (sys.stdout, sys.stderr):
        o.reconfigure(errors="replace")  # a Windows pipe or file cannot hold every character the model writes
    for p in [a.source] if a.cmd == "compile" else a.skills if a.cmd == "ask" else [a.skill]:
        if not os.path.isfile(p):
            sys.exit(f"file not found: {p}")
    if a.cmd == "ask":  # before the model loads, which is slow
        for p in a.skills:
            if problems := nformat.verify(p):
                sys.exit(f"{p}: " + "; ".join(problems))
        names = sorted(nformat.read_manifest(p)["name"] for p in a.skills)
        if a.skill and a.skill not in names:
            sys.exit(f"skill {a.skill!r} is not among {names}")
    logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    show = lambda o: print(json.dumps(o, indent=1, ensure_ascii=False))
    if a.cmd == "verify":
        p = nformat.verify(a.skill)
        print("\n".join(p) or "ok")
        return bool(p)
    if a.cmd == "inspect":
        show({**{k: v for k, v in nformat.read_manifest(a.skill).items() if k != "files"}, "statements_answered_from_text_only": unpractised(a.skill)})
    elif a.cmd == "compile":
        from nskills import compiler
        m = compiler.compile_txt(a.source, a.out, a.name, seed=a.seed, steps=a.steps, plane=a.plane)
        show({**{k: m[k] for k in ("name", "version", "digest", "source", "compiler")}, "statements_answered_from_text_only": unpractised(a.out)})
    elif a.cmd == "validate":
        from nskills import validator
        r = validator.validate(a.skill)
        show(r)
        return not r["pass"]
    else:
        from nskills import runtime
        rt = runtime.Runtime()
        for s in a.skills:
            rt.install(s)
        r = rt.answer(a.question, skill=a.skill)
        print(r["out"])
        for p in r["parts"]:
            print(f"[{p['skill'] or 'base model'} | {p['plane']}{' (' + p['why'] + ')' if p.get('why') else ''} | {p['s']:.2f}s | {p['tokens']} tokens in {p['passes']} passes]", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
