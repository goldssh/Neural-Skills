"""Turns a package into a folder that Claude Code and other agents open as an Agent Skill. No model and no installation: Python's standard library is enough.
A short text goes into SKILL.md whole. Of a long one the agent sees the headings and asks lookup.py for the passages it needs."""
import json, os, re
from nskills import nformat

SHORT = 6000  # characters: below, a tool call costs more than the text itself
BODY = {"en": ("Use it for every question about: {topics}.", "Answer only from the text of this skill. Compare numbers, days, hours and conditions exactly, and read exceptions before you say yes or no. "
               "If the text does not give the answer, say that the source does not say it, and add nothing from general knowledge.",
               "The text is long. Do not open it whole. Run `python \"{folder}/lookup.py\" \"the question\"`, in the language of the text; it prints the passages that fit best. "
               "Ask once for each thing you need. If nothing fits, try once more in other words before you say that the source does not say it."),
        "pt": ("Use para toda pergunta sobre: {topics}.", "Responda só pelo texto desta skill. Compare números, dias, horários e condições com exatidão, e leia as exceções antes de dizer sim ou não. "
               "Se o texto não dá a resposta, diga que a fonte não diz, e não acrescente nada de conhecimento geral.",
               "O texto é longo. Não o abra inteiro. Rode `python \"{folder}/lookup.py\" \"a pergunta\"`, no idioma do texto; ele mostra os trechos que mais combinam. "
               "Pergunte uma vez por coisa de que precisa. Se nada servir, tente mais uma vez com outras palavras antes de dizer que a fonte não diz.")}
def passages(text, title, heads):
    """The paragraphs of the text, each with the heading above it."""
    out, head = [], ""
    for b in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = b.strip().split("\n")
        if lines[0].strip("#* ").strip() in heads:
            head = lines.pop(0).strip("#* ").strip()
        if b := " ".join(" ".join(lines).split()):
            out.append((head + ": " if head and head != title else "") + b)
    return out


LOOKUP = '''"""usage: python lookup.py "question" [number of passages]   Prints the passages of text.json that fit a question best (BM25 on word beginnings)."""
import collections, json, math, os, re, sys, unicodedata


def words(t):
    t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if not unicodedata.combining(c))
    return [w if w.isdigit() else w[:5] for w in re.findall(r"[a-z]+|[0-9]+", t)]


def top(passages, q, k=5):
    D = [collections.Counter(words(p)) for p in passages]
    n, mean = len(D), sum(sum(d.values()) for d in D) / max(1, len(D))
    seen = collections.Counter(w for d in D for w in d)
    def score(d):
        return sum(math.log(1 + (n - seen[w] + .5) / (seen[w] + .5)) * d[w] * 2.2 / (d[w] + 1.2 * (.25 + .75 * sum(d.values()) / mean)) for w in set(words(q)) if w in d)
    s = [score(d) for d in D]
    best = sorted(range(n), key=lambda i: -s[i])[:k]
    return [passages[i] for i in sorted(best) if s[i] > 0]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "text.json"), encoding="utf-8") as f:
        found = top(json.load(f), sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    print("\\n\\n".join(found) or "no passage fits")
'''


def export(path, folder):
    """Writes the skill folder; an existing one is left alone. -> "whole" or "lookup"."""
    if problems := nformat.verify(path):
        raise ValueError("; ".join(problems))
    m, f = nformat.read_manifest(path), nformat.read_files(path, "context/")
    d = json.loads(f["context/docs.json"])
    text = json.loads(f["context/source.json"])["text"] if "context/source.json" in f else d["text"]
    from nskills import source
    title, _, heads = source.read(text)
    use, rule, long = BODY[m.get("language", "en")]
    one = lambda s: " ".join(s.split())
    topics = [one(h) for h in dict.fromkeys(h for h in heads if h and h != title)]
    about = use.format(topics=one(title) + (f" ({', '.join(topics)})" if topics else ""))
    whole = len(text) <= SHORT
    body = text.strip() if whole else long.format(folder="${CLAUDE_SKILL_DIR}") + ("\n\n" + "\n".join("- " + t for t in topics) if topics else "")
    os.makedirs(folder)
    with open(os.path.join(folder, "SKILL.md"), "w", encoding="utf-8", newline="\n") as o:
        o.write(f"---\nname: {m['name']}\ndescription: {json.dumps(about[:1000], ensure_ascii=False)}\n---\n\n{rule}\n\n{body}\n")
    if not whole:
        with open(os.path.join(folder, "lookup.py"), "w", encoding="utf-8", newline="\n") as o:
            o.write(LOOKUP)
        with open(os.path.join(folder, "text.json"), "w", encoding="utf-8", newline="\n") as o:
            json.dump(passages(text, title, heads), o, ensure_ascii=False, indent=0)
    return "whole" if whole else "lookup"
