"""Turns a package, or a text file, into a folder that Claude Code and other agents open as an Agent Skill. No model and no installation: Python's standard library is enough.
A short text goes into SKILL.md whole. Of a long one the agent sees the headings and asks lookup.py for the passages it needs."""
import collections, json, math, os, re, secrets, unicodedata
from nskills import nformat, selector, source

PY = "python" if os.name == "nt" else "python3"  # Linux often has no "python", and on Windows "python3" can be a link to the store: export on the kind of system that will use the skill
SHORT = 6000  # characters: below, a tool call costs more than the text itself
BODY = {"en": ("Use it for every question about: {topics}.", "Answer only from the text of this skill. Compare numbers, days, hours and conditions exactly, and read exceptions before you say yes or no. "
               "If the text does not give the answer, say that the source does not say it, and add nothing from general knowledge.",
               " Pass the full question as the argument: the skill then opens with the passages that answer it.",
               "The passages of the text that fit the question best:", "The text is long, do not open text.json whole. If the passages above are about the thing asked and the detail is not in them, the source does not say it: answer at once. "
               "Only if they are about something else, or none are shown, run `{py} \"{folder}/lookup.py\" \"other words for it\"` once, in the language of the text. Sections of the text:"),
        "pt": ("Use para toda pergunta sobre: {topics}.", "Responda só pelo texto desta skill. Compare números, dias, horários e condições com exatidão, e leia as exceções antes de dizer sim ou não. "
               "Se o texto não dá a resposta, diga que a fonte não diz, e não acrescente nada de conhecimento geral.",
               " Passe a pergunta inteira como argumento: a skill já abre com os trechos que respondem.",
               "Os trechos do texto que mais combinam com a pergunta:", "O texto é longo, não abra text.json inteiro. Se os trechos acima são sobre o assunto perguntado e o detalhe não está neles, a fonte não diz: responda logo. "
               "Só se forem sobre outra coisa, ou se nenhum aparecer, rode `{py} \"{folder}/lookup.py\" \"outras palavras\"` uma vez, no idioma do texto. Seções do texto:")}
# Claude Code runs a ```! block when the skill opens and puts its output there: the passages arrive without another round. The question is data for the shell only inside
# a quoted here-document; its end mark is random, so no question can close it. Other agents see the block as text: UNRUN tells them that they have not
# seen the text yet. Without it GPT in Codex read only this far and said "the source does not say it" (0 of 13 right, against 11 of 12 when it did search).
UNRUN = {"en": "If a command stands above instead of passages, your program did not run it and you have not seen the text yet. Then run it yourself before you answer, from the folder of this file: `{py} lookup.py \"the full question\"`.",
         "pt": "Se acima aparece um comando em vez de trechos, o seu programa não o executou e você ainda não viu o texto. Então rode você mesmo antes de responder, na pasta deste arquivo: `{py} lookup.py \"a pergunta inteira\"`."}
HOOK = {"en": ("Passages of \"{title}\" (skill {name}, already looked up) that fit the message best. If the question is about this text, answer only from them; compare numbers, days, hours and conditions exactly, and read exceptions before you say yes or no. Some questions need two passages: if one is missing, because these name the person, place or work the question leads to but do not describe it, or describe only one of the two things compared, open the skill with the missing name before you answer. "
               "If they are about the thing asked and the detail is not in them, do not search again: say that the source does not say it, and add nothing from general knowledge. If the message has nothing to do with this text, ignore them.",
               "More passages of \"{title}\", under the same rules. Those sent earlier in this conversation count too.",
               "The passages of \"{title}\" that fit this message best were sent earlier in this conversation. If you no longer see them, open the skill {name}.",
               "Passages of \"{title}\" (skill {name}, already looked up) that fit the message best. If the task is about this text, follow every sentence of them that applies, exceptions included: nothing here is a mere example. Before you start, open the skill once for each term, table or rule that they use but do not define; "
               "do not fill it in from general knowledge, and say so if the source does not define it. If the message has nothing to do with this text, ignore them."),
        "pt": ("Trechos de \"{title}\" (skill {name}, já consultada) que mais combinam com a mensagem. Se a pergunta é sobre este texto, responda só por eles; compare números, dias, horários e condições com exatidão, e leia as exceções antes de dizer sim ou não. Algumas perguntas precisam de dois trechos: se falta um, porque estes citam a pessoa, o lugar ou a obra a que a pergunta leva mas não a descrevem, ou descrevem só uma das duas coisas comparadas, abra a skill com o nome que falta antes de responder. "
               "Se eles são sobre o assunto perguntado e o detalhe não está neles, não busque de novo: diga que a fonte não diz, e não acrescente nada de conhecimento geral. Se a mensagem não tem a ver com este texto, ignore-os.",
               "Mais trechos de \"{title}\", com as mesmas regras. Os enviados antes nesta conversa também valem.",
               "Os trechos de \"{title}\" que mais combinam com esta mensagem já foram enviados nesta conversa. Se você não os vê mais, abra a skill {name}.",
               "Trechos de \"{title}\" (skill {name}, já consultada) que mais combinam com a mensagem. Se a tarefa é sobre este texto, siga cada frase deles que se aplica, inclusive as exceções: nada aqui é só um exemplo. Antes de começar, abra a skill uma vez para cada termo, tabela ou regra que eles usam e não definem; "
               "não complete com conhecimento geral, e avise se a fonte não define. Se a mensagem não tem a ver com este texto, ignore-os.")}
OPEN = """```!
{py} "${{CLAUDE_SKILL_DIR}}/lookup.py" - <<'{mark}'
$ARGUMENTS
{mark}
```"""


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


LOOKUP = '''"""usage: python lookup.py "question" [number of passages]   ("-" reads the question from the input)   Prints the passages of text.json that fit a question best (BM25 on word beginnings).
python lookup.py --hook   reads a Claude Code event and prints passages only when the message seems to be about the text."""
import collections, hashlib, json, math, os, re, sys, tempfile, time, unicodedata


def words(t):
    t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if not unicodedata.combining(c))
    return [w if w.isdigit() else w[:5] for w in re.findall(r"[a-z]+|[0-9]+", t)]


def top(passages, q, k=12, room=5000, work=False):
    # at most k passages and about room characters, but never fewer than 3; work: a task, not a question: a heading of several words counts as named in small letters too
    D = [collections.Counter(words(p)) for p in passages]
    n, mean = len(D), sum(sum(d.values()) for d in D) / max(1, len(D))
    seen = collections.Counter(w for d in D for w in d)
    W = {w: math.log(1 + (n - seen[w] + .5) / (seen[w] + .5)) for w in set(words(q)) if w in seen}
    X = [{w: v * d[w] * 2.2 / (d[w] + 1.2 * (.25 + .75 * sum(d.values()) / mean)) for w, v in W.items() if w in d} for d in D]
    s = [sum(x.values()) for x in X]
    # a question can need two passages: what a good one names in a heading of its own ("Head: text") is raised with it
    heads, more = collections.defaultdict(list), [0] * n
    for i, p in enumerate(passages):
        h = re.sub(r" \\(.*\\)$", "", p[:90].split(": ")[0]) if ": " in p[:90] else ""
        if len(h) > 3:
            heads[h].append(i)
    def follow(j):
        for h, own in heads.items():
            if len(own) <= 3 and j not in own and (h in passages[j] or work and " " in h and h.lower() in passages[j].lower()):
                for i in own:
                    more[i] = max(more[i], .6 * s[j])
    for j in sorted(range(n), key=lambda i: -s[i])[:3]:
        follow(j)
    # chosen one by one: a word that a chosen passage holds counts less for the next, or one half of the question takes every place
    best, used, left = [], 0, dict.fromkeys(W, 1.0)
    while len(best) < min(k, n):
        worth, i = max((sum(v * left[w] for w, v in X[i].items()) + more[i], -i) for i in range(n) if i not in best)
        used += len(passages[-i])
        if worth <= 0 or used > room and len(best) >= 3:
            break
        best.append(-i)
        follow(-i)
        for w in X[-i]:
            left[w] *= .85
    return [passages[i] for i in sorted(best)]


ASKING = set(words("the of and a to in is was for what which who whom whose how did does do why when where are were be by on that it an with from can i my you me this "
                   "o a os as um uma de do da dos das em no na nos nas e ou que qual quais quem como onde quando quanto quantos por para com se eu me meu minha voce isso esta este sao foi ser tem"))


def likeness(W, rel, where):
    """How much more the words W belong to the text than to everyday messages. rel: the weight of each word of the text; where: the passages that hold it. The best single passage counts once more."""
    held = collections.Counter()
    for w in W:
        for i in where.get(w, ()) if rel.get(w, 0) > 0 else ():
            held[i] += rel[w]
    return (sum(rel.get(w, 0) for w in W) + max(held.values(), default=0)) / (len(W) + 4)


def places(passages):
    where = collections.defaultdict(list)
    for i, p in enumerate(passages):
        for w in set(words(p)):
            where[w].append(i)
    return where


def about(passages, q, gate, again=False):
    """Is the message about this text? The cuts were set for this text when it was exported (gate.json): 2 % of everyday messages pass the first. Once the conversation has been about the text,
    the second lets 10 % through, because later questions name their subject less."""
    return likeness(set(words(q)) - ASKING, gate["words"], places(passages)) > gate["cuts"][bool(again)]


def hook(event):
    """Prints the passages that fit the message and were not sent before in this conversation. What was sent is forgotten when the conversation starts, is resumed, cleared or
    summarised, because the passages may be gone from it; without a place to remember, everything is sent each time."""
    here, home = os.path.dirname(os.path.abspath(__file__)), os.environ.get("CLAUDE_PLUGIN_DATA") or tempfile.gettempdir()
    memory = os.path.join(home, f"{os.path.basename(here)}-{re.sub('[^A-Za-z0-9-]', '', str(event.get('session_id')))[:64]}.sent.json")
    if event.get("hook_event_name") == "SessionStart":
        for name in os.listdir(home) if os.path.isdir(home) else ():
            p = os.path.join(home, name)
            if p == memory or name.startswith(os.path.basename(here) + "-") and name.endswith(".sent.json") and time.time() - os.path.getmtime(p) > 30 * 86400:
                os.remove(p)
        return
    q = str(event.get("prompt") or "")
    work = "?" not in q
    q = " ".join(s[:s.rfind("?") + 1][-600:] for s in q.split("\\n") if "?" in s) or q  # the other lines of a message mislead the search
    P, (first, later, nothing, task), gate = (json.load(open(os.path.join(here, name + ".json"), encoding="utf-8")) for name in ("text", "hook", "gate"))
    try:
        with open(memory, encoding="utf-8") as f:
            sent = [k for k in json.load(f) if isinstance(k, str)]
    except (OSError, ValueError, TypeError):  # missing, cut off, or something else in its place
        sent = []
    if q.startswith("/") or not about(P, q, gate, sent):
        return
    key = lambda p: hashlib.sha256(p.encode()).hexdigest()[:16]
    new, room = [], 9000  # Claude Code hands over at most 10,000 characters
    for p in top(P, q, *((24, 8000, True) if work else (8, 5000))):
        if key(p) not in sent and room > 200:
            new.append(p[:room])
            room -= len(p)
    print("\\n\\n".join([(later if new else nothing) if sent else task if work else first] + new))
    try:
        os.makedirs(home, exist_ok=True)
        with open(memory, "w", encoding="utf-8") as f:
            json.dump(sent + [key(p) for p in new], f)
    except OSError:
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "--hook":
        try:
            event = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace"))
        except ValueError:
            event = None
        sys.exit(hook(event) if isinstance(event, dict) else 0)  # an event of another form is not the user's problem
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "text.json"), encoding="utf-8") as f:
        found = top(json.load(f), sys.stdin.buffer.read().decode("utf-8", "replace") if sys.argv[1] == "-" else sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    print("\\n\\n".join(found) or "no passage fits")
'''


def gate(P, language):
    """What tells a message about the passages P from an everyday one: a weight for each word of the text, and two cuts. everyday.json holds the word beginnings of messages that people sent to assistants;
    they give the counts and set the cuts, each one left out of its own count."""
    ns = {"__name__": "lookup"}
    exec(LOOKUP, ns)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "everyday.json"), encoding="utf-8") as f:
        every = [set(m.split()) for m in json.load(f)[language]]
    where, common = ns["places"](P), collections.Counter(w for m in every for w in m)
    rel = lambda w, own=0: math.log((len(where[w]) + .5) / (len(P) + 1) * (len(every) + 1) / (common[w] - own + .5))
    s = sorted(ns["likeness"](m, {w: rel(w, 1) for w in m if w in where}, where) for m in every)
    return {"words": {w: round(rel(w), 3) for w in sorted(where) if w not in ns["ASKING"]}, "cuts": [round(s[int(share * len(s))], 4) for share in (.98, .9)]}


def load(path):
    """-> name, version, language and text of a package, or of a plain text file: a large model needs nothing that the compiler makes."""
    if os.path.splitext(path)[1].lower() in (".txt", ".md"):
        with open(path, encoding="utf-8-sig") as f:
            text = f.read()
        name = "".join(c for c in unicodedata.normalize("NFD", os.path.splitext(os.path.basename(path))[0].lower()) if not unicodedata.combining(c))
        name = re.sub(r"[^a-z0-9]+", "-", name).strip("-")[:64].strip("-") or "skill"
        return {"name": name, "version": "0.1.0", "language": selector.question_language(text) or "en"}, text
    m, f, problems = nformat.read_package(path)  # read once: what was checked is what is exported
    if problems:
        raise ValueError("; ".join(problems))
    return m, json.loads(f["context/source.json"] if "context/source.json" in f else f["context/docs.json"])["text"]


def export(path, folder, hook=False):
    """Writes the skill folder from a package or a text file; an existing folder is left alone. -> "whole" or "lookup".
    hook: writes a Claude Code plugin instead, for a long text: the passages come with the question, without a tool call. The skill inside it is for what the hook lets pass."""
    m, text = load(path)
    title, _, heads = source.read(text)
    use, rule, args, fit, long = BODY[m.get("language", "en")]
    one = lambda s: " ".join(s.split())
    topics = [one(h) for h in dict.fromkeys(h for h in heads if h and h != title)]
    about = use.format(topics=one(title) + (f" ({', '.join(topics)})" if topics else ""))
    whole = len(text) <= SHORT
    if whole:
        body, extra = text.strip(), ""
    else:
        body = fit + "\n\n" + OPEN.format(py=PY, mark="Q" + secrets.token_hex(12)) + ("" if hook else "\n\n" + UNRUN[m.get("language", "en")].format(py=PY)) + "\n\n" + long.format(py=PY, folder="${CLAUDE_SKILL_DIR}") + "\n\n" + "\n".join("- " + t for t in topics)
        extra = f"allowed-tools: Bash({PY}:*)\n"
    if hook and whole:
        raise ValueError("the text is short and goes into SKILL.md whole: export it without the hook")
    os.makedirs(folder)
    if hook:
        for name, o in ((".claude-plugin/plugin.json", {"name": m["name"], "version": m["version"], "description": about[:300]}),
                        ("hooks/hooks.json", {"hooks": {e: [{"hooks": [{"type": "command", "command": f'{PY} "${{CLAUDE_PLUGIN_ROOT}}/skills/{m["name"]}/lookup.py" --hook', "timeout": 20}]}] for e in ("UserPromptSubmit", "SessionStart")}})):
            os.makedirs(os.path.dirname(os.path.join(folder, name)))
            with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
                json.dump(o, f, ensure_ascii=False, indent=1)
        folder = os.path.join(folder, "skills", m["name"])
        os.makedirs(folder)
        with open(os.path.join(folder, "hook.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump([t.format(title=one(title), name=m["name"]) for t in HOOK[m.get("language", "en")]], f, ensure_ascii=False, indent=0)
    with open(os.path.join(folder, "SKILL.md"), "w", encoding="utf-8", newline="\n") as o:
        o.write(f"---\nname: {m['name']}\ndescription: {json.dumps(about[:900] + ("" if whole else args), ensure_ascii=False)}\n{extra}---\n\n{rule}\n\n{body}\n")
    if hook:
        with open(os.path.join(folder, "gate.json"), "w", encoding="utf-8", newline="\n") as o:
            json.dump(gate(passages(text, title, heads), m.get("language", "en")), o, ensure_ascii=False, separators=(",", ":"))
    if not whole:
        with open(os.path.join(folder, "lookup.py"), "w", encoding="utf-8", newline="\n") as o:
            o.write(LOOKUP)
        with open(os.path.join(folder, "text.json"), "w", encoding="utf-8", newline="\n") as o:
            json.dump(passages(text, title, heads), o, ensure_ascii=False, indent=0)
    return "whole" if whole else "lookup"
