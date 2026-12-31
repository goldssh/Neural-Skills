"""Neural Skills runtime: install and verify .nskill packages, pick the skills a query needs (no model call), answer from the precise plane when a
declarative rule applies, otherwise from the model with the skill active.

Activation adds B·A·x·scale to the outputs of the adapted layers through hooks. No weight of the base is ever written, so there is nothing to restore and an
adapter also fits a 4-bit base. The price: one token takes 1.94 times as long on the 4-bit base.
"""
import collections, functools, hashlib, json, math, os, re, threading, time, types, weakref
import torch
import safetensors.torch
from nskills import context, coverage, decode, detector, nformat, selector, limits
NO_SKILL = {"en": "No installed skill is about this question.", "pt": "Nenhuma skill instalada trata dessa pergunta."}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASES = {"qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"), "qwen3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"), "smol": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}


class Incompatible(Exception):
    pass


FOUR_BIT = {"qwen3b"}  # does not fit into 8 GB otherwise


def load_base(key, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    native = getattr(torch.backends, "python_native", None)
    if native and "triton" in native.available_dsls:
        native.triton.enabled = False  # on Linux it builds C code at the first question and fails without a compiler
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


# settings that may hold a value: they describe the training or repeat what the tensors say. Any other one may change the calculation, also one that a later PEFT adds
INERT = frozenset("peft_type task_type peft_version auto_mapping base_model_name_or_path revision inference_mode r lora_alpha lora_dropout bias target_modules exclude_modules layers_to_transform layers_pattern init_lora_weights eva_config megatron_config megatron_core qalora_group_size runtime_config ensure_weight_tying".split())


def lora_pairs(files):
    """{module path: (A, B)} and the scale of a plain LoRA adapter; anything that two matrices per layer cannot express is refused."""
    cfg = json.loads(files["adapter/adapter_config.json"])
    odd = sorted(k for k, v in cfg.items() if v and k not in INERT)
    if cfg.get("init_lora_weights", True) not in (True, False, None, "gaussian", "orthogonal", "eva"):  # the others change the base weights as well
        odd.append("init_lora_weights")
    if cfg.get("peft_type") != "LORA" or cfg.get("task_type") not in (None, "CAUSAL_LM") or cfg.get("bias", "none") != "none" or isinstance(cfg.get("r"), bool) or odd:
        raise Incompatible(f"unsupported adapter: {cfg.get('peft_type')} {odd}")
    t, pairs = safetensors.torch.load(files["adapter/adapter_model.safetensors"]), {}
    for k, a in t.items():
        if k.endswith("lora_A.weight"):
            pairs[k[:-len(".lora_A.weight")].removeprefix("base_model.model.")] = (a, t[k.replace("lora_A", "lora_B")])
    if not pairs or 2 * len(pairs) != len(t):
        raise Incompatible("adapter holds no LoRA A/B pairs, or other tensors")
    if not all(x.is_floating_point() for x in t.values()):
        raise Incompatible("adapter weights are not real numbers")
    if not all(torch.isfinite(x).all() for x in t.values()):
        raise Incompatible("adapter holds values that are not finite")
    if any(a.ndim != 2 or b.ndim != 2 or a.shape[0] != cfg["r"] or b.shape[1] != cfg["r"] for a, b in pairs.values()):
        raise Incompatible("adapter rank differs from its settings")  # the scale is computed from it
    scale = cfg["lora_alpha"] / cfg["r"]
    if not 0 < scale < 1e3:
        raise Incompatible(f"adapter scale {scale}")
    return pairs, scale


def fingerprint(tok, model):
    """What an adapter was trained on beyond the name of the base: another tokenizer, chat template, shape or quantization gives other activations."""
    c, sha = model.config, lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:16]
    kinds = collections.Counter(type(m).__name__ for m in model.modules() if isinstance(m, torch.nn.Linear))
    return {"tokenizer": sha(tok.get_vocab()), "chat_template": sha(tok.chat_template), "layers": c.num_hidden_layers, "hidden": c.hidden_size, "linear": dict(sorted(kinds.items()))}


_SHARED = weakref.WeakKeyDictionary()  # per model, not per runtime: two runtimes on one model share its layers


def shared(model):
    return _SHARED.setdefault(model, types.SimpleNamespace(lock=threading.RLock(), hooks=[], owner=None))


def locked(f):
    """One caller at a time: detector, kept states and adapters all act on the one model."""
    @functools.wraps(f)
    def g(self, *a, **k):
        with self.lock:
            return f(self, *a, **k)
    return g


MAX_DRAFTS = 200_000  # tokens; drafts only save time, and the index takes about 1 KB of memory for each


class Runtime:
    def __init__(self, base="qwen3b", tok=None, model=None, embed=None):
        self.base_id = BASES.get(base, (base, None))
        self.tok, self.model = (tok, model) if model is not None else load_base(base)
        self.device = next(self.model.parameters()).device
        eos = self.model.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        self.skills, self.foreign, self.print = {}, None, None
        self.shared, self.me = shared(self.model), object()
        self.lock = self.shared.lock
        self.selector, self.accepted = selector.Selector(embed), {}  # accepted: (skill, question) the router has just checked -> detector score
        self.states, self.detector = context.Store(self.model, self.tok), detector.load(self.model, self.tok, self.base_id)
        self.gate = None if self.detector else context.load_probe(self.base_id, self.device)  # the probe only stands in where there is no detector
        trained = self.detector is not None
        if not trained and not self.gate and self.tok.chat_template:
            self.detector = detector.Asker(self.model, self.tok, self.base_id)
        if trained:  # its scores are what the routing was fitted on
            self.selector.check, self.asked, self.about = self._holder, selector.asked_reader(), selector.about_reader(self.base_id)
            if self.about and self.about["layer"] != self.detector.top:  # another detector may stop at another layer
                self.about = None
            if self.about:
                self.about["w"] = torch.tensor(self.about["w"], device=self.device)

    @property
    def active(self):
        """The skill of this runtime whose adapter is on the model now, or None."""
        o = self.shared.owner
        return o[1] if o and o[0] is self.me else None

    def _holder(self, q, picks):
        """Routing for compiled documents. A question meant for a skill goes to the nearest ones that the detector accepts; several shops may answer "How long does it take?", so all that hold an answer
        give theirs. If none is accepted, the nearest answers with a denial. Any other question wakes the nearest one, and only when the detector is sure.
        Documents in the language of the question come first: two shops may say the same in two languages.
        shortcut: one compiled document per question, split two needs into two questions; upgrade when mixed questions are measured."""
        pool = {n: s for n, s in self.skills.items() if s["docs"].get("mode") == "compiled" and s["index"]}
        if not pool:
            return picks
        x = self.selector.embedder()([q])[0]
        sim = {n: float((s["index"].x @ x).max()) for n, s in pool.items()}
        near = sorted(pool, key=lambda n: -sim[n])
        words = [selector.shares_word(q, [pool[n]["docs"].get("title") or "", pool[n]["docs"]["text"]]) for n in near[:context.SHORTLIST]]
        score = self.asked(x, sim[near[0]], words[0], any(words))
        if self.about and score > self.about["low"]:
            score += self._about(q, near[0])
        asked = score >= 0
        lang = selector.question_language(q) if asked else None
        if lang:
            near.sort(key=lambda n: pool[n]["manifest"].get("language", "en") != lang)
        far = self.about and score <= self.about["low"]
        for n in near[:context.SHORTLIST if asked else 0 if far else 1]:  # an everyday question is not worth four readings
            if lang and any(p == q for _, p in self.accepted) and pool[n]["manifest"].get("language", "en") != lang:
                break
            if not self._denied(q, n) and (asked or self.detector.last <= -context.SURE):
                self.accepted[n, q] = self.detector.last
                if not asked:
                    break
        held = [n for n, p in self.accepted if p == q] or (near[:1] if asked else [])
        return [p for p in picks if p not in pool] + held

    @torch.no_grad()
    def _about(self, q, name):
        """How much the question belongs to this text, answered there or not. Uses the state kept for the reply and the detector's shortened model, without the detector's weights."""
        from transformers import DynamicCache
        self.deactivate()
        before, after = context.parts(self.tok, self.skills[name]["docs"], self.skills[name]["index"], q, about=True)
        c = DynamicCache()
        for i, (k, v) in enumerate(self.states.get(name, context.brief(before))[1][:self.about["layer"]]):
            c.update(k, v, i)
        h = self.detector.short(input_ids=self._ids(after), past_key_values=c, use_cache=True).last_hidden_state[0, -1]
        return float(h.float() @ self.about["w"]) + self.about["b"]

    def _denied(self, q, name):
        """Does the detector find no answer in this document? A question about a limit is read in several wordings, the surest one counts and stays in detector.last."""
        self.deactivate()  # the kept state belongs to the base weights
        s, best = self.skills[name], float("inf")
        for w in limits.wordings(q, s["manifest"].get("language", "en")) if limits.value(q) else [q]:
            before, after = context.parts(self.tok, s["docs"], s["index"], w)
            self.detector(name, before, after)
            best = min(best, self.detector.last)
            if best <= -context.SURE:
                break
        self.detector.last = best
        return best > (limits.SLACK if limits.value(q) else 0)

    def _foreign(self):
        """Tokens with Chinese, Japanese or Korean characters. The base slips into Chinese on some Portuguese words ("Vocês"); a skill in English or Portuguese never needs them."""
        if self.foreign is None:
            texts = self.tok.batch_decode([[i] for i in range(len(self.tok))])
            self.foreign = torch.tensor([i for i, t in enumerate(texts) if re.search("[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]", t)], dtype=torch.long, device=self.device)
        return self.foreign

    def _ids(self, text):
        return self.tok([text], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)

    # ---- packages
    def install(self, path):
        """Reads and checks the whole package before anything changes: a refused package leaves the runtime as it was."""
        m, files, problems = nformat.read_package(path)
        if problems:
            raise Incompatible("integrity: " + "; ".join(problems))
        if m.get("language", "en") not in context.DENIAL:
            raise Incompatible(f"unknown language {m['language']!r}")
        bm = (m["base_model"]["id"], m["base_model"].get("revision"))
        plain = m.get("adapter") is None and not any(k.startswith("adapter/") for k in files) and json.loads(files.get("context/docs.json", b"{}")).get("mode") == "compiled"
        if bm != self.base_id and not plain:  # text, statements and selector serve any base; weights only the one they were trained on
            raise Incompatible(f"skill compiled for {bm[0]}@{bm[1]}, runtime base is {self.base_id[0]}@{self.base_id[1]}")
        try:
            skill, sel = self._build(m, files)
        except Incompatible:
            raise
        except Exception as e:  # contents of a form nobody foresaw
            raise Incompatible(f"malformed skill: {type(e).__name__}: {e}") from e
        with self.lock:
            if m["name"] in self.skills:
                self.uninstall(m["name"])
            self.selector.add(m["name"], sel)
            self.skills[m["name"]] = skill
            self.accepted = {}
        return m["name"]

    def _build(self, m, files):
        J = lambda k, default: json.loads(files[k]) if k in files else default
        pairs, scale = lora_pairs(files) if any(k.startswith("adapter/") for k in files) else ({}, 0.0)
        for name, (a, b) in pairs.items():
            try:
                layer = self.model.get_submodule(name)
            except AttributeError:
                raise Incompatible(f"the base has no layer {name}") from None
            if not isinstance(layer, torch.nn.Linear) or (layer.out_features, layer.in_features) != (b.shape[0], a.shape[1]) or a.shape[0] != b.shape[1]:
                raise Incompatible(f"adapter shape does not fit {name}")
        if pairs and "target" in m:
            self.print = self.print or fingerprint(self.tok, self.model)
            if odd := [k for k, v in self.print.items() if m["target"].get(k) != v]:
                raise Incompatible(f"adapter trained on another build of the base: {', '.join(odd)}")
        store, left = decode.NgramIndex(), MAX_DRAFTS
        for t in J("context/drafts.json", []):
            ids = self.tok(t, add_special_tokens=False)["input_ids"]
            left -= len(ids)
            if left < 0:
                break
            store.add(ids)
        docs = J("context/docs.json", {})
        if docs.get("mode") == "compiled":
            docs["tokens"] = len(self.tok(docs["text"], add_special_tokens=False)["input_ids"])  # counted here: it decides how much memory a question may take
        sel = J("selector/selector.json", None) or selector.legacy(m["selector"]["terms"])
        if sel.get("coef") is not None and len(sel["coef"]) != len(self.selector.embedder()(["x"])[0]):
            raise Incompatible("selector made for another sentence embedder")
        index = SemanticIndex(self.selector.embedder(), docs["statements"]) if docs.get("retrieval") == "semantic" else None
        return ({"manifest": m, "docs": docs, "index": index, "rules": J("precise/rules.json", []), "lookup": J("precise/lookup.json", []), "lora": pairs, "scale": scale, "store": store,
                 "coverage": coverage.Coverage(docs.get("statements", []), J("context/coverage.json", {}).get("practice"), index)}, sel)

    @locked
    def uninstall(self, name):
        if self.active == name:
            self.deactivate()
        self.states.drop(name)
        if self.detector:
            self.detector.states.drop(name)
        del self.skills[name], self.selector.skills[name]

    # ---- activation: the adapter is added to the layer outputs, no weight of the model is ever written; so it also fits 4-bit weights
    @locked
    def activate(self, name):
        """Returns the seconds spent; 0 when the skill is already active."""
        if self.active == name:
            return 0.0
        t = self._now()
        s = self.skills[name]
        self.deactivate()
        self.shared.owner = (self.me, name)  # set first: after a failure half way deactivate() still removes every hook
        for mod, (a, b) in s["lora"].items():
            a, b = a.to(self.device), b.to(self.device)
            self.shared.hooks.append(self.model.get_submodule(mod).register_forward_hook(lambda _, i, o, a=a, b=b, k=s["scale"]: (o + i[0].to(a.dtype) @ a.T @ b.T * k).to(o.dtype)))
        return self._now() - t

    @locked
    def deactivate(self):
        """Takes off whatever adapter is on the model, also one that another runtime put there."""
        for h in self.shared.hooks:
            h.remove()
        self.shared.hooks, self.shared.owner = [], None

    def _now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    # ---- answering
    @locked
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
        msgs = [{"role": "user", "content": q}] if name is None else [{"role": "system", "content": context.clean(self.tok, self.skills[name]["manifest"]["system_prompt"])}, {"role": "user", "content": context.clean(self.tok, self.user_text(name, q))}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @locked
    def answer_one(self, q, name, use_precise=True, max_new=192):
        """plane: precise = a rule of the package decided, no model; context = the base model read the skill's text; hybrid = the same with the skill's adapter on; base = no skill."""
        t0 = self._now()
        if name is not None and use_precise:
            a = self.precise(name, q)
            if a is not None:
                return {"q": q, "skill": name, "plane": "precise", "out": f"Answer: {a}", "s": self._now() - t0, "tokens": 0, "passes": 0}
        if name is not None and self.skills[name]["docs"].get("mode") == "compiled":
            return self._from_compiled(q, name, t0, max_new)
        covered, why = self.covers(name, q) if name is not None and self.skills[name]["lora"] else (False, None)
        if covered:
            self.activate(name)
        else:
            self.deactivate()
        ids = self.tok([self.prompt(name, q)], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        out, passes = decode.generate(self.model, ids, self.eos, max_new, store=self.skills[name]["store"] if name else None, penalty=1.0)
        return {"q": q, "skill": name, "plane": "hybrid" if covered else "context" if name else "base", "why": why, "out": self.tok.decode(out, skip_special_tokens=True), "s": self._now() - t0, "tokens": len(out), "passes": passes}

    def _from_compiled(self, q, name, t0, max_new):
        s = self.skills[name]
        self.deactivate()  # the kept state and the probe belong to the base weights
        lang, out, passes, text = s["manifest"].get("language", "en"), [], 1, None
        whole, asked = s["docs"]["tokens"] <= context.ROOM, context.clean(self.tok, q)
        sure = True
        if self.detector:
            score = self.accepted[name, q] if (name, q) in self.accepted else float("inf") if self._denied(q, name) and not (limits.opening(q) and self.detector.last <= limits.HOURS) else self.detector.last
            sure = score <= 0  # else a limit question that only counts when a rule of the text decides it
        if sure or score < float("inf"):
            before, after = context.parts(self.tok, s["docs"], s["index"], q)
            ban = None if re.search("[\u2e80-\u9fff\uac00-\ud7af]", s["docs"]["text"] + q) else self._foreign()
            if self.detector and limits.value(q):
                rule, _ = decode.generate(self.model, self._ids(after.replace(f"Question: {asked}", limits.pick(asked, lang)) + limits.PICK[lang][1] + ":"), self.eos, 60, store=s["store"], prefix=self.states.get(name, context.brief(before)))
                text = limits.reply(q, self.tok.decode(rule, skip_special_tokens=True).strip().split("\n")[0], s["docs"]["statements"], self.tok, self.model, lang, by_code=score > limits.SLACK)
                out = rule if text else []
            if text is None and sure:
                out, passes = decode.generate(self.model, self._ids(after), self.eos, max_new, store=s["store"], prefix=self.states.get(name, context.brief(before) if self.detector else before), gate=self.gate, ban=ban)
                text = self.tok.decode(out, skip_special_tokens=True) if out else None
        return {"q": q, "skill": name, "plane": "context", "why": None if text else context.NO_ANSWER, "read": "whole" if whole else "parts", "out": text or (context.DENIAL if whole else context.DENIAL_PART)[lang], "s": self._now() - t0, "tokens": len(out), "passes": passes}

    def answer(self, q, use_precise=True, max_new=192, skill=None, only_skills=False):
        """Routes the query, answers every part with the skill it needs, and returns {"out": text, "parts": [...]}. skill: the user names it, no routing.
        only_skills: what no skill is for is not answered from the model's memory."""
        with self.lock:
            return self._answer(q, use_precise, max_new, skill, only_skills)

    def _two_texts(self, q):
        """"Which is cheaper, A or B?" when no text answers the whole: each half from the one text that surely holds it, or None. Gives the two facts; which is more is left to the reader."""
        if not self.detector:
            return None
        self.accepted, parts = {}, []
        for half in selector.compared(q):
            self.selector(half)
            held = [(score, n) for (n, p), score in self.accepted.items() if p == half]
            if not held:
                return None
            parts.append(self.answer_one(half, min(held)[1]))
        return parts if parts[0]["skill"] != parts[1]["skill"] and all(p.get("why") != context.NO_ANSWER for p in parts) else None

    def _answer(self, q, use_precise, max_new, skill, only_skills=False):
        self.accepted = {}
        plan = [(q, skill)] if skill else self.selector.plan(q)
        several = [n for n, p in self.accepted if p == q]
        if len(several) > 1:
            plan = [(q, n) for n in several]
        parts = [{"q": p, "skill": None, "plane": "none", "why": "no skill", "out": NO_SKILL[selector.question_language(p) or "en"], "s": 0.0, "tokens": 0, "passes": 0} if only_skills and n is None else self.answer_one(p, n, use_precise, max_new) for p, n in plan]
        both = None if skill or any(p.get("why") != context.NO_ANSWER for p in parts) else self._two_texts(q) if selector.compared(q) else None
        parts = both or parts
        self.accepted = {}
        # several skills may be asked the same thing, strongest first: those whose document does not answer are silent when another one does, and one denial is enough
        answered, kept = {p["q"] for p in parts if p.get("why") != context.NO_ANSWER}, []
        for p in parts:
            if p.get("why") != context.NO_ANSWER or not (p["q"] in answered or any(k["q"] == p["q"] for k in kept)):
                kept.append(p)
        parts = kept
        named = both or len(several) > 1 and len(parts) > 1  # one question, several documents: the reader must see whose answer is whose
        return {"out": "\n".join((f"{p['skill']}: " if named else "") + p["out"].strip() for p in parts), "parts": parts}
