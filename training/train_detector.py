"""Trains the detector ("does this text answer the question?") again, from the untouched Qwen2.5-3B and one public dataset: RepLiQA (ServiceNow, CC BY 4.0), splits 0 and 1.
Three steps, on an NVIDIA card with 8 GB, about 2 GB of disk and one hour:

    pip install pyarrow
    python training/train_detector.py data
    python training/train_detector.py train --seed 2
    python training/train_detector.py export my-detector --shift -2.0

`train` keeps a checkpoint every 40 steps and goes on from it when started again. The number after --shift moves the point at which a question counts as answered: choose it on development questions of your own.
To use the result, put the two files of `my-detector` in place of those in `nskills/detector/`. See training/README.md for what was measured."""
import argparse, collections, hashlib, json, os, random, re, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf"))  # before anything from Hugging Face is imported
import numpy as np
import torch
sys.path.insert(0, ROOT)
from nskills import context, runtime, selector, source
FILES = {0: "bac515a40521a2f1b15bf20dc65c07920d9d3e565a315d42d840866bcd8f6f03", 1: "0a3e5686a070f2aaa79f84d2711c41fb3218a8e6611769239ec557c9463b6cc3"}  # SHA-256 of the files that were used
WORD = re.compile(r"\w+")
STOP = set("the a an of in on at to for and or is are was were be been by with from as that this it its their his her which who what when where how has have had not no yes".split())
MOST, ROOM, TOP, RANK, GROUP = 14, 5200, 28, 16, 4  # questions per text, tokens per text, layers read, size of the adapter, texts per step


def words(s):
    return [w for w in WORD.findall(s.lower()) if w not in STOP]


# ---- data ----

def unanswered(r):
    return "not found in the document" in r["answer"].lower() or r["long_answer"].strip() == "NA"


def questions(rows, st):
    """The questions about one document. cut: the statements that hold the answer; clean: without them the text no longer answers."""
    out = []
    for r in rows:
        none, q, cut = unanswered(r), r["question"].strip(), []
        if not none:
            told = set(words(r["long_answer"]))
            cut = [n for n, s in enumerate(st) if len(words(s)) > 2 and np.mean([w in told for w in words(s)]) >= .9]
            if not cut:
                continue
            new = set(words(r["answer"])) - set(words(q))
            left = max((len(new & set(words(s))) / max(1, len(new)) for n, s in enumerate(st) if n not in cut), default=0) if new else 1
        out.append({"q": q, "none": none, "cut": cut, "clean": not none and len(cut) <= .4 * len(st) and left < .5})
    return out


def data(work):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    os.makedirs(work, exist_ok=True)
    docs = collections.OrderedDict()
    for i, want in FILES.items():
        f = hf_hub_download("ServiceNow/repliqa", f"data/repliqa_{i}-00000-of-00001.parquet", repo_type="dataset", local_dir=work)
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != want:
            print(f"split {i} is not the file this recipe was measured with; going on", flush=True)
        for r in pq.read_table(f, columns=["document_id", "document_topic", "document_extracted", "question", "answer", "long_answer"]).to_pylist():
            docs.setdefault((i, r["document_id"]), []).append(r)
    keys = list(docs)
    random.Random(2101).shuffle(keys)
    dev = [k for k in keys if k[0] == 1][:60]  # set aside for development
    out = []
    for k in dev + [k for k in keys if k not in set(dev)][:3400]:
        title, groups, _ = source.read(docs[k][0]["document_extracted"])
        paras = [list(g) for g in groups if g]
        st = [s for g in paras for s in g]
        qa = questions(docs[k], st) if len(st) >= 12 else []
        if qa:
            out.append({"id": "/".join(map(str, k)), "dev": k in set(dev), "topic": docs[k][0]["document_topic"], "title": title, "st": st, "where": [i for i, g in enumerate(paras) for _ in g], "qa": qa})
    print(len(out), "documents", sum(len(d["qa"]) for d in out), "questions; now the search vectors", flush=True)
    embed, texts = selector.Embedder(), [s for d in out for s in d["st"] + [x["q"] for x in d["qa"]]]
    if torch.cuda.is_available() and hasattr(getattr(embed, "model", None), "to"):
        embed.model.to("cuda")
    vectors, n = np.concatenate([np.asarray(embed(texts[i:i + 2048]), dtype=np.float16) for i in range(0, len(texts), 2048)]), 0
    for d in out:
        k = len(d["st"])
        d["x"] = vectors[n:n + k]
        for i, x in enumerate(d["qa"]):
            x["e"] = vectors[n + k + i]
        n += k + len(d["qa"])
    torch.save(out, os.path.join(work, "repliqa.pt"))
    print("done", flush=True)


# ---- trap questions, made by rule ----

PAIRS = dict(p.split("/") for a in "first/last highest/lowest largest/smallest most/least before/after increase/decrease increased/decreased more/fewer minimum/maximum early/late older/younger start/end began/ended beginning/end positive/negative internal/external inside/outside include/exclude above/below support/oppose supported/opposed won/lost".split() for p in (a, "/".join(a.split("/")[::-1])))
NAME = re.compile(r"(?<!^)(?<![.?!] )\b[A-Z][^\W\d_]+(?:-[A-Z][^\W\d_]+)?(?: [A-Z][^\W\d_]+(?:-[A-Z][^\W\d_]+)?)*\b(?!['’]?\w)|\b[A-Z][^\W\d_]+(?: [A-Z][^\W\d_]+)*(?=['’]s?\b)")
AUX = re.compile(r"\b(did|does|do|was|were|is|are|has|have|can|will|should)\b(?! not)")
MONTH = set("January February March April May June July August September October November December".split())
PLACE = set("Center Centre School Institute University College Company Corporation Inc Association Council Foundation Agency Department Hospital Museum Gallery Park City Street Avenue Act Summit Festival Conference Project Program Initiative Society League Club Group Ministry Committee Commission Treaty Agreement Lake River Bay".split())


def kind(name):
    return "month" if name in MONTH else next((w for w in name.split() if w in PLACE), "one" if " " not in name else "other")


def twist(q, st, show, rnd):
    """A question that the text answers, turned into one that it does not: another number, another name of the same kind, the opposite word, or a denial. None if that does not work."""
    way = rnd.choice(["num"] * bool(re.search(r"\b\d+\b", q)) + ["name"] * 2 * bool(NAME.search(q)) + ["pair"] * 2 * any(w in PAIRS for w in q.split()) + ["not"])
    if way == "num":
        m = rnd.choice(list(re.finditer(r"\b\d+\b", q)))
        v = int(m[0])
        new = str(v + rnd.choice((-3, -2, -1, 1, 2, 3, 10, 100)) if v > 5 else v + rnd.randint(1, 5))
        return None if any(re.search(rf"\b{new}\b", st[i]) for i in show) else q[:m.start()] + new + q[m.end():]
    if way == "name":  # only a name of whose statements none is about the rest of the question
        m = rnd.choice(list(NAME.finditer(q)))
        rest = set(words(q[:m.start()] + q[m.end():]))
        found = sorted({n for i in show for n in NAME.findall(st[i]) if n not in q and m[0] not in n and kind(n) == kind(m[0]) and len(n.split()) == len(m[0].split()) and not set(n.split()) & MONTH - {n}})
        found = [n for n in found if n in MONTH or max(len(rest & set(words(st[i]))) for i in show if n in st[i]) <= 1]
        return q[:m.start()] + rnd.choice(found) + q[m.end():] if found else None
    if way == "pair":
        w = rnd.choice([w for w in q.split() if w in PAIRS])
        return re.sub(rf"\b{w}\b", PAIRS[w], q, count=1)
    m = AUX.search(q)
    if not m or rnd.random() < .5:
        return None
    return q[:m.end()] + " not" + q[m.end():] if rnd.random() < .5 else re.sub(r"\b(did|does|do|was|were|is|are|has|have)\b", r"\1n't", q, count=1)


# ---- one training text with its questions ----

class Near:
    """Statements already in order, in the form that context.parts expects."""
    def __init__(self, st):
        self.st = st

    def top(self, q, k):
        return self.st


def episode(tok, docs, others, rnd, traps):
    """docs: one to four documents of one topic, read as one text, sometimes only a part of it. -> tokens of the text, [(tokens of a question, is it unanswered)]"""
    st, where, x, qa, n, g = [], [], [], [], 0, 0
    for d in docs:
        qa += [dict(q, cut=[c + n for c in q["cut"]]) for q in d["qa"]]
        st += d["st"]
        where += [w + g for w in d["where"]]
        x.append(d["x"])
        n += len(d["st"])
        g += max(d["where"]) + 1
    x, show = np.concatenate(x).astype(np.float32), set(range(n))
    if rnd.random() < .35:  # a short text
        a = rnd.randrange(g)
        b = a + rnd.randint(1, 5)
        show = {i for i in show if a <= where[i] < b} | ({0} if rnd.random() < .5 else set())
    can = [q for q in qa if q["clean"]]
    gone = {id(q) for q in rnd.sample(can, min(len(can), rnd.randint(0, max(1, len(can) // 2))))}  # their answers are taken out of the text
    show -= {c for q in qa if id(q) in gone for c in q["cut"]}
    keep, asked = sorted(show), []
    if len(keep) < 3:
        return None, []
    for q in qa:
        if q["none"]:
            asked.append((q, True))
        elif set(q["cut"]) <= show:
            asked.append((q, False))
        elif not set(q["cut"]) & show and q["clean"]:
            asked.append((q, True))
    if others and rnd.random() < .5:
        asked += [(q, True) for q in rnd.sample(others["qa"], min(2, len(others["qa"])))]
    if traps:
        for q, none in list(asked):
            if not none and q["clean"] and rnd.random() < traps and (z := twist(q["q"], st, keep, rnd)):
                asked.append((dict(q, q=z), True))
    paras = {}
    for i in keep:
        paras.setdefault(where[i], []).append(st[i])
    text = "\n".join(" ".join(p) for p in paras.values())
    rnd.shuffle(asked)
    no, yes = [u for u in asked if u[1]], [u for u in asked if not u[1]]
    k = max(2, min(len(no), len(yes)) * 2)
    asked = no[:k] + yes[:k]
    rnd.shuffle(asked)
    pre, out, n = None, [], 0
    for q, none in asked[:MOST]:
        near = [st[keep[i]] for i in np.argsort(-(x[keep] @ q["e"].astype(np.float32)))[:context.NEAR]]
        a, b = context.parts(tok, {"tokens": 0, "text": text}, Near(near), q["q"])
        pre = pre or tok(a, add_special_tokens=False)["input_ids"]
        p = tok(b, add_special_tokens=False)["input_ids"]
        n = n or len(pre)
        if n + len(p) > ROOM:
            break
        n += len(p)
        out.append((p, none))
    return pre, out


def draw(tok, docs, topics, deck, rnd, traps):
    """The next text whose questions are of both kinds."""
    while True:
        if not deck:
            deck += rnd.sample(range(len(docs)), len(docs))
        d = docs[deck.pop()]
        near = [e for e in rnd.sample(topics[d["topic"]], min(5, len(topics[d["topic"]]))) if e is not d]
        k = rnd.choice((0, 1, 1, 2, 3))
        pre, asked = episode(tok, [d] + near[:k], near[k] if len(near) > k else None, rnd, traps)
        if len({none for _, none in asked}) == 2:
            return pre, asked


def states(lm, pre, asked):
    """One pass for all questions: each sees the text and itself, not the others. -> the state at the last token of each"""
    ids, pos, own, end = pre[:], list(range(len(pre))), [0] * len(pre), []
    for i, (p, _) in enumerate(asked, 1):
        ids += p
        pos += range(len(pre), len(pre) + len(p))
        own += [i] * len(p)
        end.append(len(ids) - 1)
    o = torch.tensor(own, device="cuda")
    mask = ((o[:, None] == o[None]) | (o[None] == 0)).tril()[None, None]
    return lm(input_ids=torch.tensor([ids], device="cuda"), position_ids=torch.tensor([pos], device="cuda"), attention_mask=mask, use_cache=False).last_hidden_state[0, end].float()


# ---- training ----

def ridge(x, y, w):
    """Weighted ridge regression on +1 and -1: the first reading, before the adapter learns."""
    m = np.average(x, 0, w)
    s = np.sqrt(np.average((x - m) ** 2, 0, w)) + 1e-3
    z, t = (x - m) / s, np.where(y, 1., -1.)
    b = np.average(t, weights=w)
    a = (z * w[:, None]).T @ z / w.sum()
    a[np.diag_indices(len(a))] += 1
    v = np.linalg.solve(a, (z * w[:, None]).T @ (t - b) / w.sum())
    return lambda q: ((q - m) / s) @ v + b


def train(work, out, seed, episodes, traps):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    rnd, first_rnd = random.Random(seed), random.Random(seed + 77)
    docs = [d for d in torch.load(os.path.join(work, "repliqa.pt"), weights_only=False) if not d["dev"]]
    topics = collections.defaultdict(list)
    for d in docs:
        topics[d["topic"]].append(d)
    tok, model = runtime.load_base("qwen3b")
    model.model.layers = model.model.layers[:TOP]
    model.config.num_hidden_layers = TOP
    model.model.norm = torch.nn.Identity()
    deck, x, y = [], [], []
    with torch.no_grad():
        for _ in range(130):
            pre, asked = draw(tok, docs, topics, deck, first_rnd, traps)
            x.append(states(model.model, pre, asked).cpu().numpy())
            y += [none for _, none in asked]
    x, y = np.concatenate(x), np.array(y)
    w = np.where(y, .5 / y.sum(), .5 / (~y).sum())
    f = ridge(x, y, w)
    b0 = f(np.zeros((1, x.shape[1])))[0]
    w0 = f(np.eye(x.shape[1])) - b0
    k, mu = 2 / np.std(x @ w0 + b0), float(np.average(x @ w0 + b0, weights=w))
    pm = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=RANK, lora_alpha=2 * RANK, lora_dropout=.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm.enable_input_require_grads()
    lm, ps = pm.get_base_model(), [p for p in pm.parameters() if p.requires_grad]
    for p in ps:
        p.data = p.data.bfloat16()
    head = torch.nn.Parameter(torch.tensor(w0 * k, dtype=torch.float32, device="cuda"))
    bias = torch.nn.Parameter(torch.tensor(float((b0 - mu) * k), device="cuda"))
    full, steps = [p.detach().float().requires_grad_() for p in ps], episodes // GROUP  # the adapter runs in 16 bits and is updated in 32
    opt = torch.optim.AdamW([{"params": full, "lr": 1e-4, "weight_decay": 0.}, {"params": [head, bias], "lr": 1e-5, "weight_decay": 0.}])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 15) * .5 * (1 + np.cos(np.pi * s / steps)))
    pm.train()
    os.makedirs(out, exist_ok=True)
    hist, t0, first, ck, deck = [], time.time(), 1, os.path.join(out, "state.pt"), []
    if os.path.exists(ck):
        z = torch.load(ck, map_location="cuda", weights_only=False)
        first = z["step"] + 1
        rnd.seed(seed + 1000 * first)
        with torch.no_grad():
            for a, p, v in zip(full, ps, z["fp"]):
                a.copy_(v)
                p.copy_(a)
            head.copy_(z["head"])
            bias.copy_(z["bias"])
        opt.load_state_dict(z["opt"])
        sch.load_state_dict(z["sch"])
        print("going on after step", z["step"], flush=True)
    for step in range(first, steps + 1):
        for _ in range(GROUP):
            pre, asked = draw(tok, docs, topics, deck, rnd, traps)
            g = torch.tensor([float(none) for _, none in asked], device="cuda")
            score = states(lm.model, pre, asked) @ head + bias
            wt = torch.where(g > 0, .5 / g.sum(), .5 / (1 - g).sum())
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(score, g, reduction="none") * wt).sum()
            (loss / GROUP).backward()
            hist.append((float(loss.detach()), float((((score > 0) == (g > 0)).float() * wt).sum())))
        grads = [p.grad.float() for p in ps]
        c = min(1., 1. / (float(torch.sqrt(sum((v * v).sum() for v in grads))) + 1e-6))
        for a, p, v in zip(full, ps, grads):
            a.grad, p.grad = v * c, None
        torch.nn.utils.clip_grad_norm_([head, bias], 1.)
        opt.step()
        sch.step()
        head.grad = bias.grad = None
        with torch.no_grad():
            for a, p in zip(full, ps):
                p.copy_(a)
        if step % 10 == 0 or step < 4:
            a, hist = np.array(hist), []
            print(f"step {step} / {steps} loss {a[:, 0].mean():.3f} right {100 * a[:, 1].mean():.1f} | {time.time() - t0:.0f} s", flush=True)
        if step % 40 == 0:
            torch.save({"step": step, "fp": [a.detach() for a in full], "head": head.detach(), "bias": bias.detach(), "opt": opt.state_dict(), "sch": sch.state_dict()}, ck + ".new")
            os.replace(ck + ".new", ck)
    pm.save_pretrained(out)
    torch.save({"w": head.detach().cpu(), "b": float(bias)}, os.path.join(out, "head.pt"))
    print("done", flush=True)


def export(trained, out, shift):
    from safetensors.torch import load_file, save_file
    cfg = json.load(open(os.path.join(trained, "adapter_config.json"), encoding="utf-8"))
    t = load_file(os.path.join(trained, "adapter_model.safetensors"))
    head = torch.load(os.path.join(trained, "head.pt"), weights_only=False)
    files = {"head": head["w"].half()[None]}
    for k, v in t.items():
        name, side = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", k).groups()
        files[f"{name}.{side}"] = v.bfloat16()[None].contiguous()
    os.makedirs(out, exist_ok=True)
    save_file(files, os.path.join(out, "detector.safetensors"))
    with open(os.path.join(out, "detector.json"), "w", encoding="utf-8") as o:
        json.dump({"base": "@".join(map(str, runtime.BASES["qwen3b"])), "top": TOP, "scale": cfg["lora_alpha"] / cfg["r"], "bias": [head["b"] + shift]}, o)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("data", "train", "export"))
    ap.add_argument("out", nargs="?", default="my-detector", help="export: folder for the two files")
    ap.add_argument("--work", default="training/work")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=1200)
    ap.add_argument("--traps", type=float, default=.35, help="share of the answered questions that also give a trap question")
    ap.add_argument("--shift", type=float, default=0.)
    a = ap.parse_args()
    trained = os.path.join(a.work, f"seed-{a.seed}")
    if a.step == "data":
        data(a.work)
    elif a.step == "train":
        train(a.work, trained, a.seed, a.episodes, a.traps)
    else:
        export(trained, a.out, a.shift)
