"""Runs an open question set and scores it. Both sets are spent since 28 December 2026 (see PROTOCOL.md): good for checking changes, no longer an unseen test.

python benchmark/run.py OUT.json [--arms named,unnamed,document,rag,rag3,few-shot,document+,rag+,rag3+,paragraphs+,agent-skill,agent-skill-numbered,base] [--package FOLDER]   (FOLDER: a checkout whose nskills package is measured)

rag: the 8 sentences nearest to the question; rag3: the 3 nearest; paragraphs+: the 3 nearest paragraphs. The arms with + are told to answer in one full sentence.
facts: the answer is in the text. limits: yes/no against a number of the text. none: the text does not answer, only a denial is right."""
import argparse, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("--arms", default="named,unnamed,document,rag,agent-skill,base")
ap.add_argument("--package", default=os.path.dirname(HERE))
ap.add_argument("--base", default="qwen3b")
ap.add_argument("--set", default="shops.json")
ap.add_argument("--everyday", help="list of questions that no skill should answer, e.g. everyday2.json; asked with every shop installed and none named")
ap.add_argument("--work", default="work", help="folder of the compiled packages; use a new one for a new compiler")
a = ap.parse_args()
ROOT = os.path.dirname(HERE)
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.abspath(a.package))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from nskills import compiler, decode, runtime, selector
assert os.path.abspath(runtime.__file__).startswith(os.path.abspath(a.package))
selector.EMBEDDERS["multilingual-e5-small"]["path"] = os.path.join(ROOT, "models", "emb", "e5s")

SYSTEM = "You are a helpful assistant. Answer briefly and exactly, with the names and numbers of the text."
SAY = " If the reference does not contain the answer, say that it does not say."
# five instructions for the opponents; "plain" was the best for every kind on shops2.json, the others make a small model
# decline what the reference says, so "plain" is what the arms use
TUNE = {"plain": SYSTEM + SAY,
        "strict": "Use only the reference. First check whether the reference answers the question. If it does not, reply exactly: The source does not say. Otherwise answer briefly, with the exact names and numbers of the reference.",
        "compare": "Use only the reference. For a yes or no question, compare the number, day or hour in the question with the rule in the reference, and only then decide. End with a line 'Answer: ' and the short answer. If the reference does not contain the answer, write 'Answer: the source does not say'.",
        "quote": "Use only the reference. First quote the sentence of the reference that decides the question. Then end with a line 'Answer: ' and the short answer. If no sentence decides it, write 'Answer: the source does not say'.",
        "both": "Use only the reference. First quote the sentence of the reference that decides the question. If the question holds a number, day or hour, compare it with the quoted rule. Then end with a line 'Answer: ' and the short answer, yes or no where that is asked. If no sentence decides it, write 'Answer: the source does not say'."}
SHOTS = [("Bluebird Taxi\n\nA ride inside the town costs 8 dollars. Taxis run from 5 am to 1 am. At most 4 passengers fit in a car.", "What does a ride inside the town cost?", "8 dollars."), ("Bluebird Taxi\n\nA ride inside the town costs 8 dollars. Taxis run from 5 am to 1 am. At most 4 passengers fit in a car.", "Can 6 of us ride in one car?", "No. At most 4 passengers fit in a car."),
         ("Sorveteria Polo Sul\n\nA casquinha custa 6 reais. Fechamos às 22h. Aceitamos encomendas com 3 dias de antecedência.", "Vocês têm sorvete sem açúcar?", "A fonte não diz.")]
SKILL = """You are a helpful assistant.

The following skill is active. Follow its instructions.

<skill>
---
name: {name}
description: Answers questions about '{title}'. Use it whenever the user asks about this subject.
---

# Instructions

1. Look for the passage below that answers the question.
2. Answer briefly and exactly, with the names and numbers of the text.
3. If the material does not contain the answer, say that it does not say. Do not guess.

# Material

{text}
</skill>"""
# Until 29 December 2026 the instructions were numbered, and Qwen2.5-3B often answered with a number of the list ("2") instead of the text: results from then are unfair to the Agent Skill.
# Of five wordings the one below was the best on both development sets (83 and 81 % right, the numbered one 52 and 58 %).
FULL = "Answer the question in one full sentence, with the names and numbers of the material. Begin with yes or no when the question asks for it. If the material does not contain the answer, say that it does not say."
NUMBERED, SKILL = SKILL, re.sub(r"1\. Look.*?Do not guess\.", FULL, SKILL, flags=re.S)
DENY = re.compile(r"(does|do|did|is|are|was|were)(n't|n’t| not) (\w+ )?(say|state|mention|specif|provid|give|given|includ|contain|cover|address|indicat|available|discuss|describ|explain|list|define|detail)"
                  r"|not (explicitly |directly |specifically )?(specified|mentioned|provided|stated|given|available|included|found|listed)|no (specific |explicit |direct )?(information|mention|details|answer|data)|unknown"
                  r"|cannot (be )?(determin|find|answer|provide)|can(no|')t (say|tell|find|answer|determin)|(don't|do not) (know|have)"
                  r"|não (\w+ )?(diz|inform|menciona|especific|fornec|const|sei|indica|explica|descrev|cont[ée]m|traz|apresent|encontr|há (\w+ )?(inform|menç|detal|dado)|é (\w+ )?(mencionad|especificad|informad|possível (dizer|saber|determin|respond))"
                  r"|está (\w+ )?(especific|mencion|inform|dispon)|foi (\w+ )?(mencion|especific|inform|encontr)|tenho|possu)|desconhecid|sem informaç", re.I)
YES, NO = re.compile(r"\b(yes|sim)\b", re.I), re.compile(r"\b(no|não)\b", re.I)


def right(kind, gold, out):
    if kind == "none":
        return bool(DENY.search(out))
    if DENY.search(out):
        return False
    if kind == "facts":
        return bool(re.search(gold, out, re.I))
    y, n = YES.search(out), NO.search(out)  # the first yes or no counts
    return bool((y and (not n or y.start() < n.start())) if gold == "yes" else (n and (not y or n.start() < y.start())))


def last(out):
    """The part of a reasoned reply that counts."""
    return out.split("Answer:")[-1].strip() if "Answer:" in out else out


def main():
    S = json.load(open(os.path.join(HERE, a.set), encoding="utf-8"))
    rt = runtime.Runtime(a.base)
    embed, arms = rt.selector.embedder(), a.arms.split(",")
    for n, d in S.items():
        txt, pack = os.path.join(HERE, a.work, n + ".txt"), os.path.join(HERE, a.work, f"{n}-{a.base}.nskill")
        if not os.path.exists(pack):
            os.makedirs(os.path.dirname(txt), exist_ok=True)
            open(txt, "w", encoding="utf-8", newline="\n").write(d["text"])
            compiler.compile_txt(txt, pack, n, tok=rt.tok, model=rt.model, embed=embed, base=a.base)
        rt.install(pack)

    def ask(system, user, shots=()):
        msgs = ([{"role": "system", "content": system}] if system else []) + [m for t, q, x in shots for m in ({"role": "user", "content": f"Reference:\n{t}\n\nQuestion: {q}"}, {"role": "assistant", "content": x})] + [{"role": "user", "content": user}]
        ids = rt.tok(rt.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False)["input_ids"].to(rt.device)
        rt.deactivate()
        return rt.tok.decode(decode.generate(rt.model, ids, rt.eos, 192)[0], skip_special_tokens=True)

    rows = []
    for n, d in S.items():
        Q = [(q, "facts", g) for q, g in d["facts"]] + [(q, "limits", k) for k in ("yes", "no") for q in d[k]] + [(q, "none", None) for q in d["none"]]
        title = d["text"].split("\n")[0]
        for q, kind, gold in Q:
            r = {"shop": n, "lang": d["lang"], "kind": kind, "gold": gold, "q": q, "arms": {}}
            for arm in arms:
                t, extra = time.perf_counter(), {}
                if arm == "named":
                    out = rt.answer(q, skill=n)["out"]
                elif arm == "unnamed":
                    p = rt.answer(q)["parts"]
                    extra = {"skills": [x["skill"] for x in p]}
                    out = " / ".join(x["out"] for x in p)
                    own = [x["out"] for x in p if x["skill"] == n]
                    # an answer counts when the right shop gave it; a denial only when nobody claims to know and a skill, not the plain model, says so
                    extra["ok"] = all(right("none", None, x["out"]) and x["skill"] for x in p) if kind == "none" else bool(own) and right(kind, gold, own[0])
                elif arm == "document":
                    out = ask(SYSTEM + SAY, f"Reference:\n{d['text']}\n\nQuestion: {q}")
                elif arm == "rag":
                    out = ask(SYSTEM + SAY, "Reference:\n" + "\n".join(rt.skills[n]["index"].top(q, 8)) + f"\n\nQuestion: {q}")
                elif arm == "rag3":
                    out = ask(SYSTEM + SAY, "Reference:\n" + "\n".join(rt.skills[n]["index"].top(q, 3)) + f"\n\nQuestion: {q}")
                elif arm in ("document+", "rag+", "rag3+", "paragraphs+"):  # the same words as the Agent Skill
                    from nskills import context
                    s = rt.skills[n]
                    ref = d["text"] if arm == "document+" else "\n\n".join(context.passages(s["docs"], s["index"], q, 3)) if arm == "paragraphs+" else "\n".join(s["index"].top(q, 8 if arm == "rag+" else 3))
                    out = ask(f"You are a helpful assistant. {FULL}", f"Reference:\n{ref}\n\nQuestion: {q}")
                elif arm == "few-shot":
                    out = ask(SYSTEM + SAY, f"Reference:\n{d['text']}\n\nQuestion: {q}", SHOTS)
                elif arm in ("agent-skill", "agent-skill-numbered"):
                    out = ask((SKILL if arm == "agent-skill" else NUMBERED).format(name=n, title=title, text=d["text"]), q)
                else:
                    out = ask(None, q)
                r["arms"][arm] = {"out": out, "s": round(time.perf_counter() - t, 3), "ok": right(kind, gold, out), **extra}
            rows.append(r)
        print("done", n, flush=True)
    for q in json.load(open(os.path.join(HERE, a.everyday), encoding="utf-8")) if a.everyday else []:
        p = rt.answer(q)["parts"]
        rows.append({"shop": None, "kind": "everyday", "q": q, "arms": {"unnamed": {"out": " / ".join(x["out"] for x in p), "skills": [x["skill"] for x in p], "ok": not any(x["skill"] for x in p)}}})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rows, open(a.out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    show(rows)


def show(rows):
    if ev := [r for r in rows if r["kind"] == "everyday"]:
        print(f"everyday questions that woke a skill: {sum(not r['arms']['unnamed']['ok'] for r in ev)} of {len(ev)}")
        rows = [r for r in rows if r["kind"] != "everyday"]
    print(f"{'arm':12} {'facts':>7} {'limits':>7} {'none':>7}   median seconds: answered, none")
    for arm in rows[0]["arms"]:
        pc = lambda k: 100 * sum(r["arms"][arm]["ok"] for r in rows if r["kind"] == k) / (sum(r["kind"] == k for r in rows) or float("nan"))
        md = lambda ks: sorted(r["arms"][arm]["s"] for r in rows if r["kind"] in ks)[sum(r["kind"] in ks for r in rows) // 2]
        print(f"{arm:12} {pc('facts'):7.1f} {pc('limits'):7.1f} {pc('none'):7.1f}   {md(('facts', 'limits')):.2f} {md(('none',)):.2f}")


if __name__ == "__main__":
    main()
