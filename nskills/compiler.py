"""TXT -> .nskill, one of two planes.
context (default): the document itself, compiled into kept state when the skill is used (context.py). Nothing is trained but the selector.
weights: the base model writes question/answer pairs from each paragraph, pairs it cannot reproduce from the text are dropped, and the rest train an adapter.
On eight documents that fit into the prompt the weights never beat the context (PILOT12-PREREG.md); they are for a skill that must answer without its text.
 Nothing leaves the machine and no other model is used.
usage: python -m nskills compile SOURCE.txt OUT.nskill --name NAME
"""
import collections, hashlib, json, os, random, re, time
import torch
from nskills import context, coverage, detector, nformat, runtime, selector, source
HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = ("Answer the question from the source '{title}'. First quote the sentence of the source that decides the answer, then end with 'Answer: <short answer>'. "
          "If the source does not give the information, end with '{unknown}'. Use the language of the question.")
UNKNOWN = {"en": "Answer: the source does not say", "pt": "Answer: a fonte não diz"}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LANG = {"en": "English", "pt": "Portuguese"}
ASK = ("Text from '{title}':\n{text}\n\nWrite 8 different questions that this text answers, in {lang}, each with its short answer taken from the text. {style} "
       "Every question must make sense without seeing the text. Use exactly this format, one pair per line:\nQ: <question> | A: <short answer>")
STYLES = ["Ask about names, numbers, times and places.", "Ask why, how and what happens if.", "Use everyday words that differ from the words of the text.",
          "Describe a concrete situation of a person and ask what applies.", "Ask questions that need two facts of the text or a small calculation."]
ASK_LINE = ("Text from '{title}':\n{text}\n\nWrite 4 different questions in {lang} that are answered by this sentence of the text: \"{line}\" Give each its short answer taken from the sentence. "
            "Every question must make sense without seeing the text. Use exactly this format, one pair per line:\nQ: <question> | A: <short answer>")
# asked for questions the text does NOT answer, a small model writes ones it does (dev_station: 12 of 12); it sees one sentence and guesses what comes next instead
ASK_NONE = ("From '{title}': {text}\n\nA curious reader sees only this sentence. Write 4 short questions in {lang} that the reader would ask next about details the sentence leaves open "
            "(for example an age, a price, a colour, a date, a reason, a name). One question per line, starting with 'Q: '. Name the person or thing in every question.")
READ = "Text from '{title}':\n{text}\n\nQuestion: {q}\nAnswer with a few words taken from the text. If the text does not give the answer, write exactly: NOT GIVEN."


def language(txt):
    return selector.question_language(txt) or "en"


def _norm(s):
    return re.findall(r"[0-9]+|[a-zà-ÿ]+", s.lower())


_NUMBER = re.compile(r"(?<![\w.,)])[-−]?\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*")  # a minus counts at the start of a word only: "10-20" is a span
_NOT = re.compile(r"\b(?:not|no|never|none|nobody|nothing|cannot|without|except|não|nunca|sem|nem|nenhum\w*|ninguém|nada|exceto)\b|n['’]t\b", re.I)


def numbers(s):
    """-> [set of the values a number may mean]: 1,5 is 1.5, 95,373 is 95373 in one country and 95.373 in another. Versions and dates stay text."""
    out = []
    for t in _NUMBER.findall(s):
        sign, t = (-1 if t[0] in "-−" else 1), t.lstrip("-−")
        p, seps = re.split(r"[.,]", t), re.findall(r"[.,]", t)
        r = {float(t)} if not seps else {t}
        if len(seps) == 1:
            r = {float(".".join(p))}
        if seps and len(p[0]) <= 3 and p[0] != "0" and all(len(x) == 3 for x in p[1:]) and len(set(seps)) == 1:
            r = (r if len(seps) == 1 else set()) | {float("".join(p))}
        elif len(set(seps)) == 2 and seps.count(seps[-1]) == 1 and all(len(x) == 3 for x in p[1:-1]):  # 1.234,56
            r = {float("".join(p[:-1]) + "." + p[-1])}
        out.append({sign * x if isinstance(x, float) else x for x in r})
    return out


def _numbers_in(a, b):
    """Every number of a occurs in b."""
    y = numbers(b)
    return all(any(x & v for v in y) for x in numbers(a))


def negated(s):
    return bool(_NOT.search(s))


_FILL = frozenset("a an the of in on at to for from by with and is are was be it its o os as um uma de do da dos das no na nos nas em por para com e é são ser".split())
_SIDES = [(frozenset("after following depois após".split()), frozenset("before by until till antes até".split())), (frozenset("more least over above minimum mais mínimo acima".split()), frozenset("less most under below maximum menos máximo abaixo".split()))]


def _opposed(a, b):
    """One says before, the other after; or one at least, the other at most."""
    a, b = set(_norm(a)), set(_norm(b))
    return any((a & s and not a & o and b & o and not b & s) or (a & o and not a & s and b & s and not b & o) for s, o in _SIDES)


def agree(a, b):
    """Two short answers say the same: equal numbers, neither denies what the other states, no before against after, and most words of the shorter one occur in the other. "the", "at" and "not" are no
    evidence: "the north entrance" is not "the south entrance"."""
    x, y = ([w for w in _norm(_NOT.sub(" ", _NUMBER.sub(" ", t))) if w not in _FILL] for t in (a, b))
    if not x and not y and not numbers(a) and not numbers(b):  # "No", "Never", "for it": nothing but the words left out above
        return bool(_norm(a)) and _norm(a) == _norm(b)
    if not _norm(a) or not _norm(b) or not (x and y or numbers(a)) or not _numbers_in(a, b) or not _numbers_in(b, a) or negated(a) != negated(b) or _opposed(a, b):
        return False
    s, l = sorted((set(x), set(y)), key=len)
    same = lambda v, w: v == w or min(len(v), len(w)) > 3 and (v.startswith(w) or w.startswith(v))  # wash = washed
    return sum(any(same(v, w) for w in l) for v in s) >= .6 * len(s)


def holds(a, o, q=""):
    """The reply o, a sentence or two, contains the short answer a: all its numbers, most of its words, and no "not" in front of it that neither a nor the question q has."""
    w, v = ({x.rstrip("s") for x in _norm(_NUMBER.sub(" ", t))} for t in (a, o))  # fixes = fix(e)
    if not (w or numbers(a)) or not _numbers_in(a, o) or len(w & v) < .8 * len(w):
        return False
    if negated(a):
        return negated(o)
    first = re.search(r"\w+", a)
    return negated(q) or not first or not re.search(rf"(?:{_NOT.pattern})(?:\s+\w+)?\s+{re.escape(first[0])}\b", o, re.I)


FEW = 10        # below this many checked questions a text is not compiled
ENOUGH = 64     # checked questions: the selector finds 87.9 % of the human questions with 60 of them and with 144 (src/r14_sel.py)
JUDGE = ("Question: {q}\nCorrect answer: {a}\nStudent's reply: {o}\n\nDoes the student's reply give the correct answer? Other wording and extra true detail are fine; a different fact, number or name, or a reply that does not answer, is wrong. "
         "Reply with one word, yes or no.")


@torch.no_grad()
def judged_right(tok, model, q, a, o):
    """The untouched base model compares the reply with the reference answer. It only ever adds to `holds`: on 417 labelled replies `holds` alone rejects 12.8 % of the right ones, both together 5.7 %, and either way 2.2 % of the wrong ones pass."""
    ids = tok([tok.apply_chat_template([{"role": "user", "content": context.clean(tok, JUDGE.format(q=q, a=a, o=o[:600]))}], tokenize=False, add_generation_prompt=True)], return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    p = model(input_ids=ids, use_cache=False).logits[0, -1].float()
    yes, no = ([tok(w, add_special_tokens=False)["input_ids"][0] for w in ws] for ws in (("yes", "Yes"), ("no", "No")))
    return bool(p[yes].logsumexp(0) > p[no].logsumexp(0))


@torch.no_grad()
def _generate(tok, model, users, max_new, sample, bs=16, system=None):
    if not sample:  # equal lengths together: less padding
        order = sorted(range(len(users)), key=lambda i: len(users[i]))
        users = [users[i] for i in order]
    out, head = [], [{"role": "system", "content": system}] if system else []
    for i in range(0, len(users), bs):
        enc = tok([tok.apply_chat_template(head + [{"role": "user", "content": context.clean(tok, u)}], tokenize=False, add_generation_prompt=True) for u in users[i:i + bs]], return_tensors="pt", padding=True).to(model.device)
        kw = dict(do_sample=True, temperature=.8, top_p=.95, top_k=0) if sample else dict(do_sample=False)
        g = model.generate(**enc, max_new_tokens=max_new, repetition_penalty=1.0, pad_token_id=tok.pad_token_id, **kw)
        out += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out if sample else [o for _, o in sorted(zip(order, out))]


def synthesize(tok, model, title, paras, lang, index, rounds=3, fill=True, told=None):
    """told: a second reader with other training; a question that it finds answered in the text is not used as an example of a missing answer.
    -> [{"q", "a", "support"}] checked pairs (a None = not in the source), counts. index: SemanticIndex over the statements."""
    P, sents = [" ".join(p) for p in paras], [s for p in paras for s in p]
    raw, good, seen = {}, [], set()

    def ask(jobs):  # [(passage number, statement the question must be about or None, prompt)]
        new = {}
        for (i, line, _), o in zip(jobs, _generate(tok, model, [u for _, _, u in jobs], 420, True)):
            for q, a in re.findall(r"Q:\s*(.+?\?)\s*\|?\s*A:\s*(.+)", o):
                if 12 <= len(q) <= 220 and len(a) <= 120 and q.strip() not in raw and not re.search(r"\b(this|the) (text|passage|sentence)\b|\b(o|este|no) texto\b|\b(a|esta) frase\b", q, re.I):
                    raw[q.strip()] = new[q.strip()] = (i, line, a.strip())
        for (q, (i, line, a)), b in zip(new.items(), _generate(tok, model, [READ.format(title=title, text=P[i], q=q) for q, (i, _, _) in new.items()], 40, False, 32)):
            if "NOT GIVEN" not in b.upper() and agree(a, b):
                words = set(_norm(a))
                sup = line if line and words & set(_norm(line)) else max(paras[i], key=lambda s: (len(words & set(_norm(s))) * 3 + len(set(_norm(q)) & set(_norm(s)))))
                good.append({"q": q, "a": a.rstrip("."), "support": sup})

    plan = [(i, s) for i in range(len(P)) for s in STYLES for _ in range(rounds)]
    if not fill:  # every passage at least once, styles in turn: 60 requests are enough for the selector and the self-check
        plan = [(i, STYLES[(i + r) % len(STYLES)]) for r in range(len(STYLES)) for i in range(len(P))][:max(60, len(P))]
        random.Random(0).shuffle(plan)  # whatever is asked before the stop comes from all over the document
    step = len(plan) if fill else 16
    for _ in range(1 if fill else 3):  # the questions are sampled: a short text that gave too few gets new ones on the next pass
        for k in range(0, len(plan), step):
            ask([(i, None, ASK.format(title=title, text=P[i], lang=LANG[lang], style=s)) for i, s in plan[k:k + step]])
            if not fill and len(good) >= ENOUGH:
                break
        if len(good) >= FEW:
            break
    for _ in range(rounds if fill else 0):  # statements that got few questions are asked about one by one
        n = collections.Counter(x["support"] for x in good)
        gaps = [(i, s) for i, p in enumerate(paras) for s in p if n[s] < coverage.MIN_PRACTICE + 1]  # one more than needed: some go to the self-check
        if not gaps:
            break
        ask([(i, s, ASK_LINE.format(title=title, text=P[i], lang=LANG[lang], line=s)) for i, s in gaps])
    kept = len(good)
    ns = list(dict.fromkeys(q.strip() for o in _generate(tok, model, [ASK_NONE.format(title=title, text=s, lang=LANG[lang]) for s in (sents if fill else random.Random(0).sample(sents, min(40, len(sents))))], 120, True) for q in re.findall(r"Q:\s*(.+?\?)", o) if 12 <= len(q) <= 220 and q.strip() not in raw))
    # an answerable question among these would teach the skill to deny a fact, so two readings must both find nothing: the closest passage and the closest statements
    where = {s: i for i, p in enumerate(paras) for s in p}
    views = [[P[where[index.top(q, 1)[0]]] for q in ns], ["\n".join(index.top(q, 6)) for q in ns]]
    no = [["NOT GIVEN" in b.upper() for b in _generate(tok, model, [READ.format(title=title, text=t, q=q) for q, t in zip(ns, v)], 24, False, 16)] for v in views]
    none = [q for q, a, b in zip(ns, *no) if a and b and not (told and told(q))]
    random.Random(0).shuffle(none)
    good += [{"q": q, "a": None, "support": None} for q in none[:max(1, kept // 4)]]  # at most a fifth of the examples: a skill that mostly denies is useless
    return good, {"generated": len(raw), "kept": kept, "unanswerable_generated": len(ns), "unanswerable_checked": len(none), "unanswerable_kept": len(good) - kept}


def target(x, lang, with_reference=False):
    """Without a reference the skill recites the deciding statement (that is what stores it in the weights); with one it reads like the base model does."""
    return UNKNOWN[lang] if x["a"] is None else x["read"] if with_reference and x.get("read") else f"{x['support']} Answer: {x['a']}"


def add_readings(tok, model, qa, paras, system, tries=4):
    """x["read"]: what the base model itself answers under the skill's prompt with the whole passage in view, if the answer is the checked one. Training on it
    keeps the base model's reading; training on recited statements there made the skill worse than plain retrieval (dev_station: 73 % against 87 %)."""
    where = {s: p for p in paras for s in p}
    todo = [x for x in qa if x["a"] is not None]
    for t in range(tries):
        for x, o in zip(todo, _generate(tok, model, [runtime.reference_text({"demos": "", "rules": []}, where[x["support"]], [], x["q"]) for x in todo], 120, t > 0, system=system)):
            if "Answer:" in o and agree(o.split("Answer:")[-1], x["a"]):
                x["read"] = o.strip()
        todo = [x for x in todo if "read" not in x]


def find_terms(txt, tok):
    """Names from the source. strong: capitalised inside a sentence, never lower case, and no single token of the base tokenizer (so not an ordinary word)."""
    inside = set(re.findall(r"(?<=[a-zà-ÿ,] )[A-ZÀ-Ý][A-Za-zÀ-ÿ]{2,}", txt))
    lower = set(re.findall(r"\b[a-zà-ÿ]+\b", txt))
    names = {w for w in inside if w.lower() not in lower}
    strong = {w for w in names if len(tok(" " + w, add_special_tokens=False)["input_ids"]) > 1 and len(w) > 3}
    return {"strong": sorted(strong), "weak": sorted(names - strong), "namespace": [], "ambiguous": []}


def answer_loss(lm, ids, att, lab):
    """The usual shifted cross-entropy, with logits only where there is a label: over the whole prompt they take gigabytes for a long reference."""
    h = lm.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    keep = lab[:, 1:] != -100
    return torch.nn.functional.cross_entropy(lm.lm_head(h[keep]).float(), lab[:, 1:][keep])


def trainable(model):
    """Raises before hours of work are spent when an adapter cannot be trained on this model."""
    if hasattr(model, "peft_config") or runtime.shared(model).hooks:
        raise ValueError("the model already carries an adapter")
    kinds = {type(m).__name__ for n, m in model.named_modules() if n.rsplit(".", 1)[-1] in TARGETS}
    if not kinds or kinds - {"Linear", "Linear4bit"}:
        raise ValueError(f"no training on layers of the kind {sorted(kinds)}")


def train_adapter(tok, model, rt_text, system, data, lang, out_dir, seed, steps, bs=16, micro=4, lr=3e-4, room=2400):
    """The L2 recipe: LoRA r16 on every linear layer, half of the prompts carry the deployment context, the other half only the question."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pm = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, target_modules=TARGETS))
    try:
        return _train(pm, tok, model, rt_text, system, data, lang, out_dir, rng, steps, bs, micro, lr, room)
    finally:  # also after an error or Ctrl+C: drops the LoRA layers without merging, the base weights were never changed
        base = pm.unload()
        base.gradient_checkpointing_disable()
        base.disable_input_require_grads()
        base.eval()


def _train(pm, tok, model, rt_text, system, data, lang, out_dir, rng, steps, bs, micro, lr, room):
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm.enable_input_require_grads()
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    chat = lambda u: tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
    ex = [(enc(chat(rt_text(x["q"]) if c else x["q"])), enc(target(x, lang, c) + tok.eos_token)) for x in data for c in (False, True)]
    pm.train()
    log = []
    for step in range(1, steps + 1):
        pick, tot = sorted(rng.sample(ex, min(bs, len(ex))), key=lambda e: len(e[0]) + len(e[1])), 0.0
        parts = [[]]
        for e in pick:  # sorted by length: at most `micro` examples and `room` padded tokens together
            if parts[-1] and (len(parts[-1]) == micro or (len(parts[-1]) + 1) * (len(e[0]) + len(e[1])) > room):
                parts.append([])
            parts[-1].append(e)
        for b in parts:
            L = max(len(p) + len(t) for p, t in b)
            ids = torch.tensor([p + t + [tok.pad_token_id] * (L - len(p) - len(t)) for p, t in b], device=model.device)
            lab = torch.tensor([[-100] * len(p) + t + [-100] * (L - len(p) - len(t)) for p, t in b], device=model.device)
            att = torch.tensor([[1] * (len(p) + len(t)) + [0] * (L - len(p) - len(t)) for p, t in b], device=model.device)
            with torch.autocast(model.device.type, dtype=torch.bfloat16):
                loss = answer_loss(pm.get_base_model(), ids, att, lab) * len(b) / len(pick)
            loss.backward()
            tot += loss.item()
        opt.step()
        opt.zero_grad()
        sched.step()
        if step % 20 == 0 or step == 1:
            log.append((step, round(tot, 4)))
            print("step", step, log[-1][1], flush=True)
    pm.eval()
    pm.save_pretrained(out_dir)
    return log


def compile_txt(path, out_path, name, base="qwen3b", seed=0, steps=200, version="0.1.0", work=None, tok=None, model=None, embed=None, plane="context"):
    if plane not in ("context", "weights"):
        raise ValueError(f"unknown plane {plane!r}")
    t0 = time.time()
    txt = open(path, encoding="utf-8-sig").read()
    title, paras, heads = source.read(txt)
    lang = language(txt)
    work = work or out_path + ".work"
    os.makedirs(work, exist_ok=True)
    if model is None:
        tok, model = runtime.load_base(base)
    if plane == "weights":
        trainable(model)
    torch.manual_seed(seed)
    random.seed(seed)
    sents = [s for p in paras for s in p]
    embed = embed or selector.Embedder()
    index = runtime.SemanticIndex(embed, sents)
    # The model that writes the questions also checks them, so it misses its own mistakes: 18 of 181 "not in the text" were in the text. The detector throws out 12 of these 18, and 39 of the 163 good ones.
    # Only where they train an adapter: a compiled document uses them for its self-check alone, which must also hold the questions that this same detector gets wrong.
    det, text = detector.load(model, tok, runtime.BASES[base]) if plane == "weights" else None, "\n".join(" ".join(p) for p in paras)
    docs = {"statements": sents, "passages": [len(p) for p in paras], "text": text, "tokens": len(tok(text, add_special_tokens=False)["input_ids"])}
    qa, counts = synthesize(tok, model, title, paras, lang, index, told=det and (lambda q: not det(name, *context.parts(tok, docs, index, q))), **({} if plane == "weights" else {"rounds": 1, "fill": False}))
    random.Random(seed).shuffle(qa)
    if sum(x["a"] is not None for x in qa) < (20 if plane == "weights" else FEW):
        raise RuntimeError(f"too few checked questions to compile a skill: {counts}")
    json.dump(qa, open(os.path.join(work, "qa.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    neg = json.load(open(os.path.join(HERE, "negatives.json"), encoding="utf-8"))
    J = lambda o: json.dumps(o, ensure_ascii=False, sort_keys=True).encode()
    fit = lambda data, hold: selector.fit(embed, [x["q"] for x in data if x["a"] is not None], neg["train"], [(x["q"], True) for x in hold if x["a"] is not None] + [(q, False) for q in neg["dev"]], find_terms(txt, tok))
    man = {"name": name, "version": version, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "language": lang, "base_model": dict(zip(("id", "revision"), runtime.BASES[base]), dtype="bfloat16"), "license": "research-only", "target": runtime.fingerprint(tok, model)}
    src = {"title": title, "words_lost": source.missing(txt, title, paras, heads), "sha256": hashlib.sha256(txt.encode()).hexdigest(), "n_statements": len(sents), "n_practised": 0}
    if plane == "context":
        h = max(8, len(qa) // 8)
        sel = fit(qa[h:], qa[:h])
        hold = [x for x in qa if x["a"] is None or len(_norm(x["a"])) <= 4][:40]  # it compares words, which only judges short answers; it tests the answers, not the selector, which knows these questions
        docs = {"mode": "compiled", "title": title, **docs, "rules": [], "demos": "", "retrieval": "semantic"}
        man.update(system_prompt=context.SYSTEM, source=src, adapter=None, compiler={"kind": "txt", "plane": plane, "seed": seed, "questions": counts, "seconds": round(time.time() - t0)})
        return nformat.pack(out_path, man, {"context/docs.json": J(docs), "context/source.json": J({"text": txt}), "context/drafts.json": J(sorted(set(sents))), "selector/selector.json": J(sel), "validation/selfcheck.json": J(hold)})
    system = SYSTEM.format(title=title, unknown=UNKNOWN[lang])
    add_readings(tok, model, qa, paras, system)
    counts["read_by_base"] = sum("read" in x for x in qa)
    json.dump(qa, open(os.path.join(work, "qa.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    n_hold = max(10, len(qa) // 10)
    hold, data = qa[:n_hold], qa[n_hold:]
    docs = {"title": title, "statements": sents, "rules": [], "demos": "", "retrieval": "semantic"}
    practised = {x["support"] for x in data if x["a"] is not None}
    log = train_adapter(tok, model, lambda q: runtime.reference_text(docs, index.top(q), [], q), system, data, lang, os.path.join(work, "adapter"), seed, steps)
    sel = fit(data, hold)
    rd = lambda f: open(os.path.join(work, "adapter", f), "rb").read()
    man.update(adapter={"type": "lora", "r": 16, "alpha": 32}, system_prompt=system, source=dict(src, n_practised=sum(s in practised for s in sents)),
               compiler={"kind": "txt", "plane": plane, "seed": seed, "steps": steps, "questions": counts, "loss": log, "seconds": round(time.time() - t0)})
    return nformat.pack(out_path, man, {"adapter/adapter_model.safetensors": rd("adapter_model.safetensors"), "adapter/adapter_config.json": rd("adapter_config.json"), "context/docs.json": J(docs), "context/source.json": J({"text": txt}), "context/coverage.json": J({"practice": [sum(x["support"] == s for x in data) for s in sents]}),
                                        "context/drafts.json": J(sorted({target(x, lang, c) + "<|im_end|>" for x in data for c in (False, True)} | set(sents))), "selector/selector.json": J(sel), "validation/selfcheck.json": J(hold)})
