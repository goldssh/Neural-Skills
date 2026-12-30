"""Compiled context: the whole document goes through the untouched base model once, its key/value state is kept, and a question costs only its own tokens plus the
nearest statements, repeated next to it (coverage from the document, focus from the statements). A linear probe on a middle layer at the end of the prompt decides
whether the document answers the question at all; it replaces the instruction "say so if the text does not tell", which makes a small model deny facts it was given.

probe.json holds one weight vector per base model, the same for every skill (src/r12_probefit2.py). It is fitted on matched pairs: one question with its evidence in the
text and with the evidence cut out. Fitted on plausible questions alone it learns their wording instead (it then sees 16 % of the cut answers).
"""
import functools, json, os, re
import torch
SYSTEM = "You are a helpful assistant."
BRIEF = SYSTEM + " Answer briefly and exactly, with the names and numbers of the text."  # for the reply only: the detector was trained on, and keeps reading, SYSTEM
ROOM = 9000     # tokens of a document that is kept whole; measured up to 8,337, where it finds answers that need two places more often (16 against 6 of 24) and peaks at 4.3 GB; about 36 KB of GPU memory per token for Qwen2.5-3B
KEEP = 16000    # tokens of all kept states together
NEAR = 8
SHORTLIST = 4   # documents the detector reads to route a question nobody named a skill for
SURE = 3.0      # detector score that wakes a skill for a question that looks everyday; 0 is enough for any other
NO_ANSWER = "the document does not answer this"
DENIAL = {"en": "The source does not say.", "pt": "A fonte não diz."}
DENIAL_PART = {"en": "The parts of the source I read do not say.", "pt": "As partes da fonte que li não dizem."}  # a document over ROOM: not found is not the same as not there
ABOUT = "Is this question about the subject of the reference above, even if the reference does not answer it? Reply with one word, yes or no."  # never answered: about.json reads the state behind it
PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe.json")


@functools.lru_cache(maxsize=8)
def _marks(tok):
    names = sorted({t.content for t in tok.added_tokens_decoder.values() if t.special}, key=len, reverse=True)
    return re.compile("|".join(map(re.escape, names)) or r"(?!)")


def clean(tok, s):
    """Text from a document or a user cannot open a turn of its own: "<|im_start|>" written in it stays text. Any other text comes back unchanged."""
    return _marks(tok).sub(lambda m: m[0][0] + " " + m[0][1:], s.replace("\0", " "))


def load_probe(base_id, device):
    """-> f(hidden states of all layers) = True when the document does not hold the answer, or None for a base model without a probe."""
    p = json.load(open(PROBE, encoding="utf-8")).get("@".join(map(str, base_id))) if os.path.exists(PROBE) else None
    if p is None:
        return None
    w = torch.tensor(p["w"], device=device)
    return lambda h: float(h[p["layer"]].float() @ w) + p["b"] > 0


def parts(tok, docs, index, q, about=False):
    """-> (text before, text after) the point where the kept state ends. A document over ROOM tokens is not kept: its three nearest passages take its place. about: ask whether the question belongs to the text, not for its answer."""
    near, q = [clean(tok, s) for s in index.top(q, NEAR)], clean(tok, q)
    if docs["tokens"] <= ROOM:
        body, tail = clean(tok, docs["text"]), ""
    else:
        body, tail = None, clean(tok, "\n\n".join(passages(docs, index, q))) + "\n\nMost relevant parts:\n"
    head = "Reference:\n" + (body + "\n\nMost relevant parts:\n" if body else "")
    a, b = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\0"}], tokenize=False, add_generation_prompt=True).split("\0")
    return a + head, tail + (f"\n\nMessage: {q}\n\n{ABOUT}" if about else "\n".join(near) + f"\n\nQuestion: {q}") + b


def brief(before):
    """The text before the kept state with the system prompt of the reply."""
    return before.replace(SYSTEM, BRIEF, 1)


def passages(docs, index, q, n=3):
    where = [i for i, k in enumerate(docs["passages"]) for _ in range(k)]
    pick = sorted(list(dict.fromkeys(where[i] for i in index.rank(q)))[:n])
    return [" ".join(s for s, w in zip(docs["statements"], where) if w == i) for i in pick]


class Store:
    """Kept key/value states, oldest dropped first. They belong to the base weights, so the runtime must run them with no skill active."""
    def __init__(self, model, tok, batch=1):
        self.model, self.tok, self.batch, self.kept = model, tok, batch, {}

    @torch.no_grad()
    def get(self, name, text):
        from transformers import DynamicCache
        if name in self.kept and self.kept[name][0] == text:
            self.kept[name] = self.kept.pop(name)
            return self.kept[name][1:]
        self.kept.pop(name, None)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        while self.kept and sum(len(v[1]) for v in self.kept.values()) + len(ids) > KEEP:
            del self.kept[next(iter(self.kept))]
        c = DynamicCache()
        getattr(self.model, "model", self.model)(input_ids=torch.tensor([ids] * self.batch, device=next(self.model.parameters()).device), past_key_values=c, use_cache=True)
        self.kept[name] = (text, ids, [(l.keys, l.values) for l in c.layers])
        return self.kept[name][1:]

    def drop(self, name):
        self.kept.pop(name, None)
