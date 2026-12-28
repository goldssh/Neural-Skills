"""Greedy decoding with n-gram drafts (single stream, no draft model).

A draft is copied from the longest suffix match in (a) the prompt and the text generated so far, then (b) an optional per-skill store of token
sequences (the skill's own worked derivations). The model checks the whole draft in one forward pass and keeps the prefix that equals its own argmax,
so the output is the model's greedy output, up to bf16 rounding differences between one-token and multi-token passes.
"""
import torch

MAX_N, MIN_N = 6, 2


class NgramIndex:
    """Maps every n-gram (MIN_N..MAX_N) of the added token sequences to the position after its latest occurrence."""

    def __init__(self, seqs=()):
        self.toks, self.pos = [], {}
        for s in seqs:
            self.add(s)

    def add(self, s):
        self.extend(s)
        self.toks.append(-1)  # separator: never a real token, so no match or draft crosses two sequences

    def extend(self, new):
        for t in new:
            self.toks.append(t)
            end = len(self.toks)
            for n in range(MIN_N, MAX_N + 1):
                if end < n or self.toks[end - n] == -1:
                    break
                self.pos.setdefault(tuple(self.toks[end - n:end]), []).append(end)

    def draft(self, suffix, k):
        """(match length, continuation) for the longest n-gram that ends `suffix`; a match at the very end of the index has no continuation."""
        for n in range(min(MAX_N, len(suffix)), MIN_N - 1, -1):
            for p in reversed(self.pos.get(tuple(suffix[-n:]), ())):
                if p < len(self.toks) and self.toks[p] != -1:
                    out = self.toks[p:p + k]
                    return n, out[:out.index(-1)] if -1 in out else out
        return 0, []


def _penalize(logits, seen, draft, penalty):
    """HF repetition penalty for every row: row j also counts the first j draft tokens as seen."""
    logits = logits.float()
    mask = seen.expand_as(logits).clone()
    for j, t in enumerate(draft):
        mask[j + 1:, t] = True
    return torch.where(mask, torch.where(logits < 0, logits * penalty, logits / penalty), logits)


@torch.no_grad()
def generate(model, input_ids, eos_ids, max_new=192, k=32, store=None, penalty=1.0, prefix=None, gate=None, ban=None):
    """Returns (new token ids including the final eos, number of forward passes). input_ids: 1 x L tensor.
    penalty: repetition penalty with HF semantics. HF generate() silently takes it from generation_config (1.1 for Qwen2.5) even when greedy; here it is off
    unless asked for.
    prefix: (token ids, [(keys, values)]) that came before input_ids and is already computed; it is copied, never changed.
    ban: 1-d tensor of token ids that are never written.
    gate: called with the hidden states of the last prompt token (one per layer, embedding first, the last one normed); when it returns True nothing is generated and the result is ([], 1)."""
    from transformers import DynamicCache
    if input_ids.shape[0] != 1:
        raise ValueError("n-gram drafting is single stream")
    eos_ids, dev = set(eos_ids), input_ids.device
    ctx = (list(prefix[0]) if prefix else []) + input_ids[0].tolist()
    local, cache = NgramIndex(), DynamicCache()
    for i, (key, value) in enumerate(prefix[1] if prefix else []):
        cache.update(key, value, i)
    local.extend(ctx)
    out, feed, draft, passes, seen = [], input_ids, [], 0, None
    while True:
        asked = gate is not None and passes == 0
        o = model.model(input_ids=feed, past_key_values=cache, use_cache=True, output_hidden_states=asked)
        h = o.last_hidden_state[0]
        passes += 1
        if asked and gate([x[0, -1] for x in o.hidden_states]):
            return [], 1
        logits = model.lm_head(h[-len(draft) - 1:])
        if penalty != 1.0:
            if seen is None:
                seen = torch.zeros(logits.shape[-1], dtype=torch.bool, device=dev)
                seen[torch.tensor(ctx, device=dev)] = True
            logits = _penalize(logits, seen, draft, penalty)
        if ban is not None:
            logits[:, ban] = -float("inf")
        pred = logits.argmax(-1).tolist()
        n = 0
        while n < len(draft) and draft[n] == pred[n]:
            n += 1
        new = pred[:n + 1]  # accepted draft tokens plus the model's own next token
        stop = next((i for i, t in enumerate(new) if t in eos_ids), None)
        if stop is not None:
            new = new[:stop + 1]
        new = new[:max_new - len(out)]
        out += new
        if stop is not None or len(out) >= max_new:
            return out, passes
        if n < len(draft):
            cache.crop(len(ctx) + len(out) - 1)  # drop the rejected draft; the last new token is not in the cache yet
        local.extend(new)
        if seen is not None:
            seen[torch.tensor(new, device=dev)] = True
        room = min(k, max_new - len(out) - 1)
        suffix = (ctx + out)[-MAX_N:]
        draft = []
        if room > 0:
            m, draft = local.draft(suffix, room)
            if store is not None and m < MAX_N:
                m2, d2 = store.draft(suffix, room)
                if m2 > m:
                    draft = d2
        feed = torch.tensor([[out[-1]] + draft], device=dev)
