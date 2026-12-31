"""Which installed skills does a query need? CPU only, no LLM call. Each skill ships its own selector, so installing one never retrains another.

Evidence per skill (rule R11, PILOT10): strong = a distinctive term of the skill or a code-like use of any term -> active; weak = a namespace word, two
ordinary terms or one ambiguous term -> active if the skill's classifier over a sentence embedding reaches `lo`; none -> active only above `hi`.

selector/selector.json: {"strong": [], "weak": [], "namespace": [], "ambiguous": [], "coef": [...], "intercept": b, "hi": x, "lo": y, "embedder": {...}}
"""
import json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBEDDERS = {"multilingual-e5-small": {"path": os.path.join(ROOT, "models", "emb", "e5s"), "prefix": "query: "}}
_CLAUSE = re.compile(r"(?<=[.?!;])\s+|,?\s+(?:and|also|then|e|também|depois)\s+(?=\S)", re.I)

_EDGE = re.compile(r"^(?:[\s,]*\b(?:and|also|then|e|também|depois)\b)*[\s,]+|^(?:(?:and|also|then|e|também|depois)\b[\s,]*)+|(?:[\s,]*\b(?:and|also|then|e|também|depois)\b)*[\s,]*$", re.I)

_OPENS = re.compile(r"\s*(?:also|then|and|second|next|another|e|também|depois|segunda|outra)\b", re.I)
MARGIN = 0.06

_ASKS = r"(?:what|when|where|who|how|which|why|is|are|do|does|did|can|could|may|will|would|should|o que|que|qual|quais|quando|quanto|quanta|quantos|quantas|onde|como|quem|posso|pode|podem|podemos|vocês|tem|há|é|dá|preciso|(?:a|até|em|de|com|para|por) (?:que|qual|quem|quando|quanto|onde))\b"
_JOINED = re.compile(rf",?\s+(?:and|e)\s+(?={_ASKS})", re.I)

_BACK = re.compile(r"\b(?:it|its|they|them|their|he|him|his|she|her|this|that|these|those|el[ea]s?|del[ea]s?|nel[ea]s?|iss?o|ess[ea]s?|est[ea]s?|aquel[ea]s?|lá)\b|^(?:a |até |em |de )?(?:quando|quanto|quantos|quantas|que|qual|onde|como)(?: (?:tempo|horas?|dias?))? (?:custa|leva|demora|dura|fica|abre|fecha|começa|termina|acaba|vale|vence|funciona|é|são)m?(?: pront[oa]s?)?\?*$", re.I)  # Portuguese may leave the subject out: "e quanto tempo leva?"


def questions(q):
    """The questions of a message, one by one: "What does it cost? And when do you open?", and also "What does it cost, and when do you open?"."""
    out = []
    for t in (t.strip() for t in re.findall(r"[^?]*\?+|[^?]+$", q) if t.strip()):
        cut = _JOINED.split(t) if t.endswith("?") and re.match(rf"\W*{_ASKS}", t, re.I) else [t]
        if len(cut[0].split()) < 3 or any(len(c.split()) < 3 or _BACK.search(c) for c in cut[1:]):  # "and why?", "and how long does it take?", "e quanto tempo leva?" mean nothing without the first half
            cut = [t]
        out += [c.rstrip(" ,") + "?" for c in cut[:-1]] + cut[-1:]
    return out


class Embedder:
    def __init__(self, name="multilingual-e5-small"):
        from sentence_transformers import SentenceTransformer
        e = EMBEDDERS[name]
        self.name, self.prefix = name, e["prefix"]
        self.model = SentenceTransformer(e["path"], device="cpu", trust_remote_code=False)

    def __call__(self, texts):
        return self.model.encode([self.prefix + t for t in texts], normalize_embeddings=True, batch_size=64, show_progress_bar=False)



def asked_reader():
    """-> f(embedding of a question, similarity of the nearest statement, does the nearest text share a word with it, does any near one) = how much the question sounds meant for a skill:
    from 0 on a visitor's "Do you take cards?" or one about the text, below it small talk and general knowledge. Fitted on own visitor questions and RepLiQA (CC BY 4.0) against everyday questions
    by people (OpenAssistant, Apache 2.0) and own ones, in English and Portuguese (research files r21_reader.py)."""
    import numpy as np  # here, not above: `export` must run on Python alone
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "asked.json"), encoding="utf-8") as o:
        f = json.load(o)
    return lambda x, near, word, any_word: float(np.dot(f["coef"], x)) + f["near"] * near + f["word"] * word + f["any_word"] * any_word + f["intercept"]


def about_reader(base_id):
    """What about.json holds for this base model, or None: a linear reading of its inner state with the nearest text and the question in view, added to asked_reader's score. "How deep is the river?" is
    everyday on its own and belongs to the skill once the kayak rental is in view. Below `low` the question is everyday whatever the text says. Fitted on own question sets, RepLiQA (CC BY 4.0) and
    Doc2Dial (CC BY 3.0) against OpenAssistant (Apache 2.0); research files r22_fit.py."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "about.json"), encoding="utf-8") as o:
        return json.load(o).get("@".join(map(str, base_id)))


PT = frozenset("o os um uma da dos das na nas em para pra por que qual quais quando quanto quanta quantos quantas como onde quem são tem posso pode podem vocês você eu meu minha se com ao vou preciso precisa".split())
EN = frozenset("the an is are you your what when where how who which can does did i my to of and for if it have has there much many long will at in on".split())


SMALL = {w[:5] for w in PT | EN | set("""this that with from open close not one two three day days week hour hours time get keep still use pay cost price does work need want people person year years old new good best way make sure
aberto aberta fecha abre dia dias hora horas tempo custa preço pagar levar fazer faz ainda depois antes mais menos tudo bem anos ano
fica ficam ficar está estão isso esse essa este esta muito mesmo outro outra todo toda cada pessoa pessoas noite manhã tarde hoje significa suficiente
enough water night morning today same other every each them they their also then than more most some only into after before""".split())}


def shares_word(q, statements):
    """A question and a text have a word of content in common ("How deep is the lake?" and a boat hire on a lake). The first five letters count, so that plurals and endings do not matter."""
    words = lambda t: {w[:5] for w in re.findall(r"[a-zà-ÿ]{4,}", t.lower())} - SMALL
    asked = words(q)
    return any(asked & words(s) for s in statements)


def question_language(q):
    """"pt", "en", or None when the words do not tell."""
    w = re.findall(r"[a-zà-ÿ]+", q.lower())
    pt, en = sum(x in PT or bool(re.search("[à-ÿ]", x)) for x in w), sum(x in EN for x in w)
    return "pt" if pt > en else "en" if en > pt else None


_THAN = {"en": r"\b(?:than|as)\b", "pt": r"\b(?:(?:do )?que|quanto)\b"}
_OR = {"en": r"\s+or\s+", "pt": r"\s+ou\s+"}
_COMPARED = {  # (what the comparison is about, the plain question about one thing); {0} is the thing, {1} a noun of the message
    "en": [(r"(?:(?:costs?|pay|spend) (?:more|less)\b|set me back (?:more|less)|(?:more|less|as) (?:expensive|costly)|cheaper|dearer|pricier)", "How much does {0} cost?"),
           (r"(?:closes?|shuts?|(?:stays? )?open(?: until)?) (?:later|earlier|sooner|longer|first|last)", "What time does {0} close?"), (r"opens (?:later|earlier|sooner|first|last)", "What time does {0} open?"),
           (r"(?:has|have|with) (?:the |a )?(?:higher|lower|bigger|larger|smaller|greater|longer|shorter) (?P<n>[a-z]+(?: [a-z]+)?)", "What is the {1} of {0}?"),
           (r"(?:(?:takes?|lasts?|runs?) )?(?:(?:for )?(?:longer|shorter)|quicker|faster|(?:more|less) time)", "How long does {0} take?"),
           (r"(?:higher|lower|bigger|larger|smaller)", "What is {0}?"), (r"(?:more|fewer) (?P<n>[a-z]+)", "How many {1} for {0}?")],
    "pt": [(r"(?:(?:é|são|sai|saem|fica|ficam) )?(?:mais|menos|tão) (?:car[oa]s?|barat[oa]s?|em conta)|(?:cust(?:a|am|ar)|pag(?:o|a|ar)|gast(?:o|a|ar)) (?:mais|menos)\b", "Quanto custa {0}?"),
           (r"(?:fecham?|(?:fica|ficam|está|estão) abert[oa]s?(?: até)?) (?:mais (?:tarde|cedo)|depois|antes|primeiro|por último)", "A que horas fecha {0}?"), (r"abrem? (?:mais (?:tarde|cedo)|depois|antes|primeiro|por último)", "A que horas abre {0}?"),
           (r"(?:tem|têm) (?P<n>(?:[oa] )?[a-zà-ÿ]{3,}(?: [a-zà-ÿ]+)?) (?:maior|menor|mais (?:alt|baix|long|curt)[oa])", "Qual é {1} de {0}?"),
           (r"(?:(?:demora|leva|dura)m? (?:mais|menos)(?: tempo)?|(?:(?:é|são) )?mais (?:rápid|demorad|long|curt)[oa]s?|(?:mais|menos) tempo)", "Quanto tempo leva {0}?"),
           (r"(?:(?:é|são) )?(?:maior|menor|mais (?:alt|baix)[oa])(?:es)?", "Qual é {0}?"), (r"(?:mais|menos) (?P<n>[a-zà-ÿ]+)", "Quantos {1} para {0}?")]}
_LEAD = re.compile(r"^(?:(?:and|so|e|então|is it true that|é verdade que|será que|between|entre|out of|of|is|are|does|do|did|will|would|é|são|sai|fica|it|for|on|com|pel[oa]|to have)\b[\s,]*)+|\s+(?:usually|normally|really|actually|geralmente|normalmente|realmente|is|are)$", re.I)


def compared(q):
    """"Which is cheaper, A or B?", "Is A cheaper than B?" -> ("How much does A cost?", "How much does B cost?"); None when the message does not compare two named things.
    shortcut: the forms of _COMPARED only, by rule; other comparisons stay whole and are refused as before."""
    lang, t = question_language(q) or "en", q.strip().rstrip("? .")
    t = re.sub(r"^how much (?:more(?: expensive)?|less|cheaper) (?:does|do|is|are) (.+?)(?: costs?)? than ", r"\1 cheaper than ", t, flags=re.I)
    t = re.sub(r"^.*\b(?:difference in (?:price|cost)|(?:price|cost) difference) between (.+)", r"between \1, cheaper", t, flags=re.I)
    t = re.sub(r"^.*\bdiferença de (?:preço|valor) entre (.+)", r"entre \1, mais caro", t, flags=re.I)
    t, when = re.split(r"(?<=[.!?])\s+", t)[-1], ""
    if lead := re.match(r"((?:on|at|in|for|n[oa]s?|aos?|à|em|num|numa|par?a|pra) [^,]{2,30}),\s+", t, re.I):  # "On Sundays, is A cheaper than B?"
        t, when = t[lead.end():], " " + lead[1][0].lower() + lead[1][1:]
    for about, plain in _COMPARED[lang]:
        if m := re.search(rf"\b{about}", t, re.I):
            break
    else:
        return None
    before, after = t[:m.start()], t[m.end():]
    if len(x := re.split(_THAN[lang], after, flags=re.I)) == 2:
        two = [_LEAD.sub("", before.split(", ")[-1].strip()) or x[0], x[1]]
        short = re.match(r"\s*(?:(?:[oa]s?|that|the one) )?(for|of|at|d[eao]s?)\s", two[1], re.I)  # "the minimum age for A ... than for B", "a idade mínima da pista ... que a do observatório"
        if short and (full := re.match(rf"(.*?\w)\s+{'(?:for|of|at)' if lang == 'en' else 'd[eao]s?'}\s", two[0], re.I)):
            two[1] = f"{full[1]} {two[1][short.start(1):]}"
    elif re.search(_OR[lang], after, re.I):
        *head, tail = re.split(r"[,:]\s", after, maxsplit=1)
        two = re.split(_OR[lang], tail, flags=re.I)
        when = head[0].rstrip() if head and re.match(r"\s(?:on|in|for|at|n?[oa]s?|aos?|em|para|de|d[ao])\s", head[0], re.I) else when  # "open later on Fridays, A or B": the day belongs to both halves
    elif c := re.match(r"(.+)[,:]\s", before) or re.match(rf"(?:does|do|is|are|will)\s(.+{_OR['en']}.+)", before, re.I):
        two = re.split(_OR[lang] + ("|\\s+(?:and|e)\\s+" if re.match(r"\W*(?:between|entre|of|out of)\b", before, re.I) else ""), c[1], flags=re.I)
    else:
        return None
    two = [_LEAD.sub("", x.strip(" ,:")) for x in two]
    if len(two) != 2 or any(not re.search(r"[a-zà-ÿ]{3}", x, re.I) or len(x.split()) > 14 or len(x.split()) < 3 and _BACK.search(x) or re.match(r"\d", x) for x in two):
        return None
    two = [re.sub(r"^(?:A|An|The|O|Os|As|Um|Uma)\b", lambda a: a[0].lower(), x) for x in two]
    return tuple(f"How much does it cost {x}{when}?" if plain == "How much does {0} cost?" and x.startswith("to ") else plain.format(x, m.groupdict().get("n"))[:-1] + when + "?" for x in two)


def _word(t, q):
    return re.search(rf"\b{re.escape(t)}\b", q, re.I) is not None


def _code(t, q):
    t = re.escape(t)
    return re.search(rf"\b{t}\(|`{t}`|\w\.{t}\b", q, re.I) is not None


def evidence(sel, q):
    """2 strong, 1 weak, 0 none."""
    terms = sel["strong"] + sel["weak"] + sel["namespace"] + sel["ambiguous"]
    if any(_word(t, q) for t in sel["strong"]) or any(_code(t, q) for t in terms):
        return 2
    if any(_word(t, q) for t in sel["namespace"] + sel["ambiguous"]) or sum(_word(t, q) for t in sel["weak"]) >= 2:
        return 1
    return 0


def legacy(terms):
    """Selector for v1 packages, which carry only a word list: whole-word matching, ordinary words never decide alone."""
    strong = [t for t in terms if not t.islower()]
    return {"strong": strong, "weak": [t for t in terms if t.islower()], "namespace": [], "ambiguous": [], "coef": None}


class Selector:
    """skills: {name: selector dict}. embed: callable(list of str) -> array; needed only when a skill ships a classifier.
    check: callable(query, names picked here) -> names; the runtime lets the detector read the nearest documents before a pick counts."""

    def __init__(self, embed=None, check=None):
        self.skills, self.embed, self.check = {}, embed, check

    def add(self, name, sel):
        self.skills[name] = sel

    def embedder(self):
        self.embed = self.embed or Embedder()
        return self.embed

    def _probs(self, q):
        import numpy as np  # here, not above: `export` must run on Python alone
        sem = {n: s for n, s in self.skills.items() if s.get("coef") is not None}
        if not sem:
            return {}
        x = self.embedder()([q])[0]
        return {n: float(1 / (1 + np.exp(-(np.dot(s["coef"], x) + s["intercept"])))) for n, s in sem.items()}

    def scores(self, q):
        """{skill: (evidence, probability or None)}"""
        p = self._probs(q)
        return {n: (evidence(s, q), p.get(n)) for n, s in self.skills.items()}

    def __call__(self, q):
        """Names of the skills the query needs, strongest evidence first."""
        hit = []
        for n, (e, p) in self.scores(q).items():
            s = self.skills[n]
            if e == 2 or (p is None and e == 1) or (p is not None and (p >= s["hi"] or (e == 1 and p >= s["lo"]))):
                hit.append((-e, -(p or 0.0), n))
        names = [n for _, _, n in sorted(hit)]
        return self.check(q, names) if self.check else names

    def _adopt(self, clauses):
        """Give every clause without a skill the skill of a neighbour. Between two skills there is one boundary: before a clause that opens a new question ("Also, ...",
        "Second question: ...", a new line); else a question completes the statement before it; else the closer meaning decides, in doubt the clause before."""
        known = [i for i, (_, n) in enumerate(clauses) if n]
        for i in range(known[0]):
            clauses[i][1] = clauses[known[0]][1]
        for u, v in zip(known, known[1:] + [None]):
            gap = range(u + 1, len(clauses) if v is None else v)
            cut = gap.stop  # clauses before the cut go to u, the others to v
            if v is not None and clauses[u][1] != clauses[v][1]:
                cut = next((i for i in gap if _OPENS.match(clauses[i][0]) or clauses[i - 1][0].endswith("\n")), None)
                if cut is None:
                    cut = gap.stop
                    for i in gap:
                        if "?" in clauses[i][0] and "?" not in "".join(t for t, _ in clauses[u:i]):
                            continue
                        if self.embed is not None:
                            x, a, b = self.embed([clauses[k][0] for k in (i, u, v)])
                            if x @ b > x @ a + MARGIN:
                                cut = i
                                break
            for i in gap:
                clauses[i][1] = clauses[u if i < cut else v][1]

    def plan(self, q):
        """[(sub-question, skill or None)]. A query that needs one skill, or none, stays whole. Otherwise it is cut at sentence ends and conjunctions, a
        clause without evidence of its own goes to one of its neighbours, and neighbours that need the same skill are joined again."""
        asks = questions(q)
        if len(asks) > 1:  # several questions in a row: each is routed by itself, one that needs no skill stays with the question before it
            hits = [self(t) for t in asks]
            if len({h[0] for h in hits if h}) > 1:
                parts = []
                for t, h in zip(asks, hits):
                    if parts and (not h or set(h) & set(parts[-1][1])):
                        parts[-1] = [f"{parts[-1][0]} {t}", [n for n in parts[-1][1] if n in h] or parts[-1][1]]
                    else:
                        parts.append([t, h])
                return [(_EDGE.sub("", t), n) for t, h in parts for n in (h or [None])]
        names = self(q)
        if len(names) < 2:
            return [(q, names[0] if names else None)]
        cuts = [0] + [m.end() for m in _CLAUSE.finditer(q)] + [len(q)]
        clauses = []  # [text, skill or None]
        for a, b in zip(cuts, cuts[1:]):
            e = {n: evidence(self.skills[n], q[a:b]) for n in names}
            top = max(e.values())
            own = [n for n in names if e[n] == top] if top else []
            clauses.append([q[a:b], own[0] if len(own) == 1 else None])
        if all(n is None for _, n in clauses):
            return [(q, n) for n in names]
        self._adopt(clauses)
        parts = []
        for text, skill in clauses:
            if parts and parts[-1][1] == skill:
                parts[-1][0] += text
            else:
                parts.append([text, skill])
        if {p[1] for p in parts} != set(names):
            return [(q, n) for n in names]  # not separable: every needed skill sees the whole query
        return [(_EDGE.sub("", t), n) for t, n in parts]


def fit(embed, positives, negatives, dev, terms, C=100.0):
    """One-vs-rest classifier of one skill. dev: [(text, is_positive)], used only for the thresholds: `hi` lies above 99.5 % of the dev negatives (min 0.5), `lo` at
    the 2nd percentile of dev positives that carry lexical evidence. terms: dict with strong/weak/namespace/ambiguous."""
    import numpy as np  # here, not above: `export` must run on Python alone
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(embed(positives + negatives), [1] * len(positives) + [0] * len(negatives))
    p = m.predict_proba(embed([t for t, _ in dev]))[:, 1]
    no = [x for x, (_, y) in zip(p, dev) if not y]
    hi = max(0.5, float(np.quantile(no, .995))) if no else 0.5
    lex = [x for x, (t, y) in zip(p, dev) if y and evidence(terms, t)]
    lo = min(float(np.percentile(lex, 2)), hi) if lex else hi
    return dict(terms, coef=[float(x) for x in m.coef_[0]], intercept=float(m.intercept_[0]), hi=hi, lo=lo, embedder={"name": "multilingual-e5-small"})
