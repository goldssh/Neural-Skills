"""The shared neural detector: does the document answer this question at all? A low-rank adapter on the attention of the first `top` layers and a linear read-out behind them, trained once on public documents with matched pairs (the
same question with its evidence in the text and with the evidence cut out; src/r14_det.py). Several trained separately read side by side, as one batch, and
their scores are added. It is the same for every skill and every document, reads the same compiled context as the answer, and never writes a word.

It is added to the layer outputs only inside `with self.on():` and only for the thread that is inside; no weight and no setting of the base model is ever written, so there is nothing to
restore. It keeps its own key/value state of the document, since its attention differs from the base model's."""
import contextlib, copy, json, os, threading
import torch
from safetensors.torch import load_file
from nskills import context

HERE = os.path.dirname(os.path.abspath(__file__))


def load(model, tok, base_id, folder=None):
    """None when there is no trained detector for this base model; the runtime then takes an Asker."""
    d = folder or os.path.join(HERE, "detector")
    f = os.path.join(d, "detector.json")
    if not os.path.exists(f) or json.load(open(f, encoding="utf-8"))["base"] != "@".join(map(str, base_id)):
        return None
    return Detector(model, tok, d)


class Detector:
    def __init__(self, model, tok, folder):
        c, dev = json.load(open(os.path.join(folder, "detector.json"), encoding="utf-8")), next(model.parameters()).device
        t = {k: v.to(dev) for k, v in load_file(os.path.join(folder, "detector.safetensors")).items()}
        self.tok, self.model, self.top, self.scale, self.bias = tok, model, c["top"], c["scale"], sum(c["bias"])
        self.head = t.pop("head").float()  # readings x width; A is readings x rank x in, B is readings x out x rank
        self.pairs = {k[:-2]: (v, t[k[:-2] + ".B"]) for k, v in t.items() if k.endswith(".A")}
        m = model.model
        self.short = copy.copy(m)  # the same layers under a settings object of its own: those above the read-out are not needed
        self.short._modules, self.short.config = dict(m._modules, norm=torch.nn.Identity()), copy.copy(m.config)
        self.short.config.num_hidden_layers = self.top
        self.states = context.Store(self.short, tok, len(self.head))
        self.last, self.inside = None, threading.local()

    @contextlib.contextmanager
    def on(self):
        hooks = []
        add = lambda i, o, a, b: o + (i[0].to(a.dtype) @ a.mT @ b.mT).to(o.dtype) * self.scale if getattr(self.inside, "on", False) else o
        try:
            self.inside.on = True
            for name, (a, b) in self.pairs.items():
                hooks.append(self.model.get_submodule(name).register_forward_hook(lambda _, i, o, a=a, b=b: add(i, o, a, b)))
            yield
        finally:
            self.inside.on = False
            for h in hooks:
                h.remove()

    @torch.no_grad()
    def __call__(self, name, before, after):
        """True: the document does not hold the answer. before: the text up to the kept state; after: the text behind it."""
        from transformers import DynamicCache
        after_ids = self.tok([after], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.head.device)
        with self.on():
            _, kept = self.states.get(name, before)
            c = DynamicCache()
            for i, (k, v) in enumerate(kept):
                c.update(k, v, i)
            h = self.short(input_ids=after_ids.expand(len(self.head), -1), past_key_values=c, use_cache=True).last_hidden_state[:, -1]
        self.last = float((h.float() * self.head).sum()) + self.bias
        return self.last > 0


ASK = "\n\nDoes the reference above contain the answer to this question? Reply with one word, yes or no."
ASK_BIAS = {}  # base model -> added to the score; 0 where nothing was measured


class Asker:
    """The stand-in for a base model without a trained detector: the model itself is asked whether the reference holds the answer. Nothing is trained and any chat model can do it, but it is weaker."""
    def __init__(self, model, tok, base_id):
        self.model, self.tok, self.bias, self.last = model, tok, ASK_BIAS.get("@".join(map(str, base_id)), 0.0), None
        self.states = context.Store(model, tok)
        self.close = tok.apply_chat_template([{"role": "user", "content": "\0"}], tokenize=False, add_generation_prompt=True).split("\0")[1]
        self.words = [sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in ws}) for ws in (("no", "No"), ("yes", "Yes"))]

    @torch.no_grad()
    def __call__(self, name, before, after):
        """True: the document does not hold the answer."""
        from transformers import DynamicCache
        _, kept = self.states.get(name, before)
        c = DynamicCache()
        for i, (k, v) in enumerate(kept):
            c.update(k, v, i)
        ids = self.tok([after.removesuffix(self.close) + ASK + self.close], return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.model.device)
        p = self.model(input_ids=ids, past_key_values=c, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        no, yes = (p[w].logsumexp(0) for w in self.words)
        self.last = float(no - yes) + self.bias
        return self.last > 0
