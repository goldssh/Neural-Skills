"""Neural Skills runtime: install and verify .nskill packages, pick the skills a query needs (no model call), answer from the precise plane when a
declarative rule applies, otherwise from the model with the skill active.

Activation writes W0 + B·A·scale into the base weights and keeps W0 in host memory. An active skill therefore costs nothing per token (an unmerged LoRA costs
about 2.5x on this GPU) and deactivation restores the base bit for bit, which adding and subtracting a delta in bf16 does not.
"""
import collections, json, math, os, re, time
import torch
from safetensors.torch import load_file
from nskills import context, coverage, decode, detector, nformat, selector
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASES = {"qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"), "qwen3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"), "smol": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}


class Incompatible(Exception):
    pass


FOUR_BIT = {"qwen3b"}  # does not fit into 8 GB otherwise; a weights-plane skill cannot be added to 4-bit weights, the context plane does not touch them


def load_base(key, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid, rev = BASES[key]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, padding_side="left")
    if key in FOUR_BIT:
        from transformers import BitsAndBytesConfig
        # only the MLPs (80 % of the weights): with 4-bit attention too, one token takes 99 ms instead of 54 (src/r13_speed.py)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["lm_head"] + [f"model.layers.{i}.self_attn" for i in range(36)])
        return tok, AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, quantization_config=q, device_map={"": device}).eval()
    return tok, AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16).to(device).eval()


def bm25_top(docs, q, k=3):
    """Same ranking as src/gen.bm25_top, which built the training contexts."""
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    D = [tok(d) for d in docs]
    N, avg = len(D), sum(map(len, D)) / max(1, len(D))
    df = collections.Counter(w for d in D for w in set(d))
    sc = [sum(math.log(1 + (N - df[w] + .5) / (df[w] + .5)) * d.count(w) * 2.2 / (d.count(w) + 1.2 * (.25 + .75 * len(d) / avg)) for w in set(tok(q)) if w in df) for d in D]
    return [docs[i] for i in sorted(range(N), key=lambda i: -sc[i])[:k]]


class SemanticIndex:
    def __init__(self, embed, docs):
        self.embed, self.docs, self.x = embed, docs, embed(docs)

    def rank(self, q):
        s = self.x @ self.embed([q])[0]
        return sorted(range(len(s)), key=lambda i: -s[i])

    def top(self, q, k=3):
        return [self.docs[i] for i in self.rank(q)[:k]]


def reference_text(docs, retrieved, facts, q):
    demos = "\n\nWorked examples:\n" + docs["demos"] if docs.get("demos") else ""
    return "Reference:\n" + "\n".join(docs["rules"] + retrieved + facts) + demos + f"\n\nQuestion: {q}"


def lora_pairs(adapter_dir):
    """{module path: (A, B)} and the scale of a plain LoRA adapter; anything that a weight delta cannot express is refused."""
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8"))
    odd = [k for k in ("use_dora", "fan_in_fan_out", "modules_to_save", "rank_pattern", "alpha_pattern", "use_rslora", "lora_bias") if cfg.get(k)]
    if cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none" or odd:
        raise Incompatible(f"unsupported adapter: {cfg.get('peft_type')} {odd}")
    t, pairs = load_file(os.path.join(adapter_dir, "adapter_model.safetensors")), {}
    for k, a in t.items():
        if k.endswith("lora_A.weight"):
            pairs[k[:-len(".lora_A.weight")].removeprefix("base_model.model.")] = (a, t[k.replace("lora_A", "lora_B")])
    if 2 * len(pairs) != len(t):
        raise Incompatible("adapter holds tensors other than LoRA A/B pairs")
    return pairs, cfg["lora_alpha"] / cfg["r"]


class Runtime:
    def __init__(self, base="qwen3b", cache=None, tok=None, model=None, embed=None):
        self.base_id = BASES.get(base, (base, None))
        self.tok, self.model = (tok, model) if model is not None else load_base(base)
        self.device = next(self.model.parameters()).device
        eos = self.model.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.cache = cache or os.path.join(ROOT, "runsD", "nskill_cache")
        self.skills, self.active, self.w0 = {}, None, {}
        self.selector, self.accepted = selector.Selector(embed), None  # accepted: (skill, question) the router has just checked
        self.states, self.detector = context.Store(self.model, self.tok), detector.load(self.model, self.tok, self.base_id)
        self.gate = None if self.detector else context.load_probe(self.base_id, self.device)  # the probe only stands in where there is no detector
        if self.detector:
            self.selector.check, self.everyday, self.visitor = self._holder, selector.everyday_filter(), selector.visitor_reader()

    def _holder(self, q, picks):
        """Routing for compiled documents: of the nearest ones, the first the detector accepts. If it accepts none, the nearest of the selector's own picks stays,
        so that a question about a document that does not answer it meets a denial instead of the bare model. An everyday question needs a sure detector and has no such fallback.
        A visitor's question ("Do you take cards?") names no subject, so no selector picks it: it goes to the nearest document,
        those in the language of the question first: two shops may say the same in two languages.
        shortcut: one compiled document per question, split two needs into two questions; upgrade when mixed questions are measured."""
        pool = {n: s for n, s in self.skills.items() if s["docs"].get("mode") == "compiled" and s["index"]}
        if not pool:
            return picks
        x = self.selector.embedder()([q])[0]
        sim = {n: float((s["index"].x @ x).max()) for n, s in pool.items()}
        near = sorted(pool, key=lambda n: -sim[n])
        visitor = self.visitor(x, sim[near[0]])
        everyday = self.everyday(x) and not visitor
        if visitor and (lang := selector.question_language(q)):
            near.sort(key=lambda n: pool[n]["manifest"].get("language", "en") != lang)
        for n in near[:context.SHORTLIST]:
            if not self._denied(q, n) and not (everyday and self.detector.last > -context.SURE):
                self.accepted = (n, q)
                return [p for p in picks if p not in pool] + [n]
        return [p for p in picks if p not in pool] + [n for n in near if visitor or (n in picks and not everyday)][:1]

    def _denied(self, q, name):
        self.deactivate()  # the kept state belongs to the base weights
        before, after = context.parts(self.tok, self.skills[name]["docs"], self.skills[name]["index"], q)
        return self.detector(name, before, self.tok([after], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device))

    # ---- packages
    def install(self, path):
        problems = nformat.verify(path)
        if problems:
            raise Incompatible("integrity: " + "; ".join(problems))
        m = nformat.read_manifest(path)
        bm = (m["base_model"]["id"], m["base_model"]["revision"])
        if bm != self.base_id:
            raise Incompatible(f"skill compiled for {bm[0]}@{bm[1]}, runtime base is {self.base_id[0]}@{self.base_id[1]}")
        d = os.path.join(self.cache, f"{m['name']}-{m['version']}-{m['digest'][:16]}")
        files = nformat.read_files(path)
        for k, v in files.items():
            p = os.path.join(d, k)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(v)
        J = lambda k, default: json.loads(files[k]) if k in files else default
        pairs, scale = lora_pairs(os.path.join(d, "adapter")) if any(k.startswith("adapter/") for k in files) else ({}, 0.0)
        for name, (a, b) in pairs.items():
            w = self.model.get_submodule(name).weight
            if w.shape != (b.shape[0], a.shape[1]):
                raise Incompatible(f"adapter shape does not fit {name}")
        if self.active == m["name"]:
            self.deactivate()
        store = decode.NgramIndex(self.tok(t, add_special_tokens=False)["input_ids"] for t in J("context/drafts.json", []))
        docs = J("context/docs.json", {})
        index = SemanticIndex(self.selector.embedder(), docs["statements"]) if docs.get("retrieval") == "semantic" else None
        self.skills[m["name"]] = {"manifest": m, "docs": docs, "index": index, "rules": J("precise/rules.json", []), "lookup": J("precise/lookup.json", []), "lora": pairs, "scale": scale, "store": store, "coverage": coverage.Coverage(docs.get("statements", []), J("context/coverage.json", {}).get("practice"), index)}
        self.accepted = None
        self.selector.add(m["name"], J("selector/selector.json", None) or selector.legacy(m["selector"]["terms"]))
        return m["name"]

    def uninstall(self, name):
        if self.active == name:
            self.deactivate()
        self.states.drop(name)
        if self.detector:
            self.detector.states.drop(name)
        del self.skills[name], self.selector.skills[name]

    # ---- activation
    @torch.no_grad()
    def activate(self, name):
        """Returns the seconds spent; 0 when the skill is already active."""
        if self.active == name:
            return 0.0
        t = self._now()
        s = self.skills[name]
        self.deactivate()
        self.active = name  # set first: a failure half way still restores every touched weight on deactivate()
        for mod, (a, b) in s["lora"].items():
            w = self.model.get_submodule(mod).weight
            if mod not in self.w0:
                self.w0[mod] = w.detach().to("cpu", copy=True)
            w.copy_(w + (b.to(self.device).float() @ a.to(self.device).float()) * s["scale"])
        return self._now() - t

    @torch.no_grad()
    def deactivate(self):
        if self.active is not None:
            for mod in self.skills[self.active]["lora"]:
                if mod in self.w0:
                    self.model.get_submodule(mod).weight.copy_(self.w0[mod])
            self.active = None

    def _now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    # ---- answering
    def covers(self, name, q):
        """Should the skill's weights answer q, or only its context? See coverage.py."""
        def read(q, lines):
            self.deactivate()
            return coverage.read(self.tok, self.model, q, lines)
        return self.skills[name]["coverage"](q, read)

    def precise(self, name, q):
        ql = q.lower()
        hit = [r for r in self.skills[name]["rules"] if all(a in ql for a in r["all"]) and any(c in ql for c in r["any"]) and not any(x in q for x in r["none"])]
        return hit[0]["answer"] if len(hit) == 1 else None

    def user_text(self, name, q):
        s = self.skills[name]
        facts = [e["line"] for e in s["lookup"] if any(re.search(rf"\b{re.escape(t)}\b", q) for t in e["terms"])]
        docs = s["docs"]["statements"]
        return reference_text(s["docs"], s["index"].top(q) if s["index"] else bm25_top(docs, q), facts, q)

    def prompt(self, name, q):
        """name None: the bare question under the base model's own chat template, i.e. exactly what the base model would get without this runtime."""
        msgs = [{"role": "user", "content": q}] if name is None else [{"role": "system", "content": self.skills[name]["manifest"]["system_prompt"]}, {"role": "user", "content": self.user_text(name, q)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def answer_one(self, q, name, use_precise=True, max_new=192):
        t0 = self._now()
        if name is not None and use_precise:
            a = self.precise(name, q)
            if a is not None:
                return {"q": q, "skill": name, "plane": "precise", "out": f"Answer: {a}", "s": self._now() - t0, "tokens": 0, "passes": 0}
        if name is not None and self.skills[name]["docs"].get("mode") == "compiled":
            return self._from_compiled(q, name, t0, max_new)
        covered, why = self.covers(name, q) if name is not None else (False, None)
        if covered:
            self.activate(name)
        else:
            self.deactivate()
        ids = self.tok([self.prompt(name, q)], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        out, passes = decode.generate(self.model, ids, self.eos, max_new, store=self.skills[name]["store"] if name else None, penalty=1.0)
        return {"q": q, "skill": name, "plane": "neural" if covered else "context" if name else "base", "why": why, "out": self.tok.decode(out, skip_special_tokens=True), "s": self._now() - t0, "tokens": len(out), "passes": passes}

    def _from_compiled(self, q, name, t0, max_new):
        s = self.skills[name]
        self.deactivate()  # the kept state and the probe belong to the base weights
        before, after = context.parts(self.tok, s["docs"], s["index"], q)
        ids = self.tok([after], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        if self.detector and self.accepted != (name, q) and self.detector(name, before, ids):
            out, passes = [], 1
        else:
            out, passes = decode.generate(self.model, ids, self.eos, max_new, store=s["store"], prefix=self.states.get(name, context.brief(before) if self.detector else before), gate=self.gate)
        text = self.tok.decode(out, skip_special_tokens=True) if out else context.DENIAL[s["manifest"].get("language", "en")]
        return {"q": q, "skill": name, "plane": "context", "why": None if out else context.NO_ANSWER, "out": text, "s": self._now() - t0, "tokens": len(out), "passes": passes}

    def answer(self, q, use_precise=True, max_new=192, skill=None):
        """Routes the query, answers every part with the skill it needs, and returns {"out": text, "parts": [...]}. skill: the user names it, no routing."""
        self.accepted = None
        parts = [self.answer_one(p, n, use_precise, max_new) for p, n in ([(q, skill)] if skill else self.selector.plan(q))]
        self.accepted = None
        # several skills may be asked the same thing, strongest first: those whose document does not answer are silent when another one does, and one denial is enough
        answered, kept = {p["q"] for p in parts if p.get("why") != context.NO_ANSWER}, []
        for p in parts:
            if p.get("why") != context.NO_ANSWER or not (p["q"] in answered or any(k["q"] == p["q"] for k in kept)):
                kept.append(p)
        parts = kept
        return {"out": "\n".join(p["out"].strip() for p in parts), "parts": parts}
