"""Was the part of the source a query relies on ever practised in training? If not, the adapter tends to answer with a trained neighbour, so the runtime
keeps the skill's context but uses the base weights.

Nothing here is written by hand per skill. The compiler counts the training examples behind every source statement. At run time the statements a query
relies on are found by the names it uses like code or, for a request in plain words, by the base model, which reads the lines and picks one (a small sentence
embedder could not do this: at most half of the unpractised requests were recognised, PILOT11 11.7).
"""
import collections, re
import numpy as np
import torch
from nskills import context
MIN_PRACTICE = 3
SHORTLIST = 10
_ID = re.compile(r"[^\W\d]\w*")
_CALL = re.compile(r"([^\W\d]\w*)\(|`([^\W\d]\w*)`|\w\.([^\W\d]\w*)")
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ASK = "Lines of a manual:\n{lines}\n\nRequest: {q}\n\nWhich line is needed to handle the request? Reply with its letter only."


@torch.no_grad()
def read(tok, model, q, lines):
    """Probability that each line is the one the request needs: one forward pass over the lines in both orders, which cancels the preference for early letters."""
    n, q, lines = len(lines), context.clean(tok, q), [context.clean(tok, s) for s in lines]
    ids = [tok(x, add_special_tokens=False)["input_ids"][0] for x in _LETTERS[:n]]
    P = [ASK.format(lines="\n".join(f"{a}. {s}" for a, s in zip(_LETTERS, o)), q=q) for o in (lines, lines[::-1])]
    enc = tok([tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in P], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    lo = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()[:, ids]
    return torch.softmax((lo[0] + lo[1].flip(0)) / 2, -1).cpu().numpy()


class Coverage:
    def __init__(self, statements, practice, index=None):
        """index: SemanticIndex over the statements, needed only for sources with more than SHORTLIST statements."""
        self.statements, self.practice, self.index = statements, practice, index
        self.new = {i for i, n in enumerate(practice or []) if n < MIN_PRACTICE}
        self.known = practice is not None and len(practice) == len(statements)  # without a full record nothing counts as practised
        owners = collections.defaultdict(set)
        for i, s in enumerate(statements):
            for w in _ID.findall(s):
                owners[w].add(i)
        self.words, self.owner = set(owners), {w: next(iter(o)) for w, o in owners.items() if len(o) == 1}

    def named(self, q):
        """-> (statements whose own names q uses like code, names used like code that the source does not contain)"""
        called = {w for m in _CALL.findall(q) for w in m if w}
        return {self.owner[w] for w in called if w in self.owner}, called - self.words

    def __call__(self, q, read):
        """(practised?, how it was decided). read(q, lines) -> probabilities; called only when names do not settle it and it can change the answer."""
        if not self.known:
            return False, "no practice record"
        own, unknown = self.named(q)
        if unknown:  # also next to a known name: one step that was never trained is enough to go wrong
            return False, "unknown name"
        if own:
            return not own & self.new, "name"
        if not self.new:
            return True, "all practised"
        cand = list(range(len(self.statements))) if len(self.statements) <= SHORTLIST or self.index is None else self.index.rank(q)[:SHORTLIST]
        if not self.new & set(cand):
            return True, "no unpractised line near"
        p = np.asarray(read(q, [self.statements[i] for i in cand]))
        return float(sum(x for x, i in zip(p, cand) if i in self.new)) < 0.5, "read"


def count(statements, examples):
    """Practice per statement from the names the training examples use (for skills whose examples do not record the statement they came from)."""
    c, n = Coverage(statements, None), collections.Counter()
    for t in examples:
        n.update(c.named(t)[0])
    return [n[i] for i in range(len(statements))]
