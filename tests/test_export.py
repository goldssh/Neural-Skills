"""Packages as agent skill folders."""
import json, os, re, shutil, subprocess, sys
import pytest
from nskills import export, nformat

J = lambda o: json.dumps(o).encode()


def packed(tmp_path, text, lang="en"):
    p = str(tmp_path / "x.nskill")
    nformat.pack(p, {"name": "demo", "version": "1", "language": lang, "base_model": {"id": "a/b", "revision": "1"}, "system_prompt": "s"},
                 {"selector/selector.json": J({"strong": [], "weak": [], "namespace": [], "ambiguous": []}), "context/docs.json": J({"mode": "compiled", "title": "T", "text": text, "statements": ["a"], "passages": [1], "retrieval": "semantic", "tokens": 1}),
                  "context/source.json": J({"text": text})})
    return p


def test_a_short_text_is_whole_in_the_skill(tmp_path):
    p, out = packed(tmp_path, "Town Pool\n\nPrices\n\nA ticket costs 4 dollars: \"cheap\".\n"), tmp_path / "s"
    assert export.export(p, str(out)) == "whole"
    s = (out / "SKILL.md").read_text(encoding="utf-8")
    assert "A ticket costs 4 dollars" in s and "Prices" in s.split("---")[1] and [f.name for f in out.iterdir()] == ["SKILL.md"]
    with pytest.raises(FileExistsError):
        export.export(p, str(out))


def test_a_long_text_is_looked_up(tmp_path):
    text = "Guia\n\n" + "\n\n".join(f"Loja {i}\n\nA loja {i} vende produto{i} e fica na rua {i * 7}." + " Aberta todos os dias da semana." * 8 for i in range(40)) + "\n\nEstação\n\nO trem para Évora sai às 9h.\n"
    out = tmp_path / "s"
    assert export.export(packed(tmp_path, text, "pt"), str(out)) == "lookup"
    ask = lambda q: subprocess.run([sys.executable, "-I", str(out / "lookup.py"), q, "2"], capture_output=True).stdout.decode("utf-8")
    assert "Estação: O trem para Évora" in ask("que horas sai o trem para evora?") and "xyz" not in ask("xyz") and "no passage" in ask("xyz")
    evil = "x' $(echo HACKED) `echo HACKED`\nEOF\necho HACKED \"; echo HACKED\nque horas sai o trem"
    r = subprocess.run([sys.executable, "-I", str(out / "lookup.py"), "-", "1"], input=evil.encode(), capture_output=True).stdout.decode("utf-8")
    assert "Estação" in r and "HACKED" not in r
    md = (out / "SKILL.md").read_text(encoding="utf-8")
    mark = re.search(r"<<'(Q[0-9a-f]{24})'\n\$ARGUMENTS\n\1\n```", md)
    assert mark and f"allowed-tools: Bash({export.PY}:*)" in md
    if sh := shutil.which("bash"):  # the block itself, as the agent's shell gets it
        block = re.search(r"```!\n(.*?)\n```", md, re.S)[1].replace("${CLAUDE_SKILL_DIR}", out.as_posix()).replace("$ARGUMENTS", evil).replace(export.PY + " ", f'"{sys.executable.replace(chr(92), "/")}" ', 1)
        r = subprocess.run([sh], input=block.encode(), capture_output=True).stdout.decode("utf-8", "replace")
        assert "HACKED" not in r and ("Loja" in r or "Esta" in r)
    assert "Loja 33: " in ask("Onde fica a loja 33?") and "produto5 " not in (out / "SKILL.md").read_text(encoding="utf-8")


def test_a_plugin_brings_the_passages_with_the_question(tmp_path):
    text = "Guia\n\n" + "\n\n".join(f"Loja {i}\n\nA loja {i} vende produto{i} e fica na rua {i * 7}." + " Aberta todos os dias da semana." * 8 for i in range(40)) + "\n\nEstação\n\nO trem para Évora sai às 9h.\n"
    out = tmp_path / "p"
    assert export.export(packed(tmp_path, text, "pt"), str(out), hook=True) == "lookup"
    assert json.loads((out / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["name"] == "demo" and (out / "skills" / "demo" / "SKILL.md").exists()
    cmd = json.loads((out / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert cmd == export.PY + ' "${CLAUDE_PLUGIN_ROOT}/skills/demo/lookup.py" --hook'
    env = dict(os.environ, CLAUDE_PLUGIN_DATA=str(tmp_path / "data"))
    event = lambda **e: subprocess.run([sys.executable, "-I", str(out / "skills" / "demo" / "lookup.py"), "--hook"], input=json.dumps(e).encode(), capture_output=True, check=True, env=env).stdout.decode("utf-8")
    say = lambda q, s="a": event(hook_event_name="UserPromptSubmit", prompt=q, session_id=s)
    train = "Que horas sai o trem para Évora?"
    one = say(train)
    assert "Trechos de" in one and "sai às 9h" in one
    assert "sai às 9h" not in say(train) and "já foram enviados" in say(train) and "sai às 9h" in say(train, "b")
    assert "produto31" in say("O que a loja 31 vende, produto31?") and "Mais trechos" in say("O que a loja 22 vende, produto22?")
    event(hook_event_name="SessionStart", source="compact", session_id="a")
    assert say(train) == one and "já foram enviados" in say(train, "b")
    assert say(train + "\n\n(Responda em uma frase. A loja 3 e a loja 5 não interessam.)", "../../c") == one and sorted(f.name for f in (tmp_path / "data").iterdir()) == ["demo-a.sent.json", "demo-b.sent.json", "demo-c.sent.json"]
    assert say("continue") == say("fix the failing test in app.py") == say("/clear") == say("") == ""
    (tmp_path / "file").write_text("x")
    env["CLAUDE_PLUGIN_DATA"] = str(tmp_path / "file")  # nowhere to remember: sent each time
    assert say(train) == say(train) == one
    with pytest.raises(ValueError, match="short"):
        export.export(packed(tmp_path, "Town Pool\n\nA ticket costs 4 dollars.\n"), str(tmp_path / "q"), hook=True)


def test_a_plugin_stays_under_what_claude_code_hands_over(tmp_path):
    text = "Guide\n\n" + "\n\n".join(f"Harbour {i}\n\nThe harbour number {i} has a crane. " + f"Ships wait at quay{i}. " * 300 for i in range(6))
    out = tmp_path / "p"
    export.export(packed(tmp_path, text), str(out), hook=True)
    r = subprocess.run([sys.executable, "-I", str(out / "skills" / "demo" / "lookup.py"), "--hook"], input=json.dumps({"prompt": "Which harbour has a crane and ships at quay3?", "session_id": "x"}).encode(), capture_output=True, check=True, env=dict(os.environ, CLAUDE_PLUGIN_DATA=str(tmp_path / "d"))).stdout.decode("utf-8")
    assert 5000 < len(r) < 10000


def test_a_text_file_needs_no_compiler(tmp_path):
    text = "Guia da Cidade\n\n" + "\n\n".join(f"Loja {i}\n\nA loja {i} vende produto{i} e fica na rua {i * 7}." + " Aberta todos os dias da semana." * 8 for i in range(40))
    (tmp_path / "Guia da Cidade São João.txt").write_text(text, encoding="utf-8-sig")
    assert export.export(str(tmp_path / "Guia da Cidade São João.txt"), str(tmp_path / "a"), hook=True) == "lookup"
    export.export(packed(tmp_path, text, "pt"), str(tmp_path / "b"), hook=True)
    a, b = (next((tmp_path / x / "skills").iterdir()) for x in "ab")
    assert a.name == "guia-da-cidade-sao-joao" and "Responda só pelo texto" in (a / "SKILL.md").read_text(encoding="utf-8")
    assert (a / "text.json").read_bytes() == (b / "text.json").read_bytes() and (a / "lookup.py").read_bytes() == (b / "lookup.py").read_bytes()
    (tmp_path / "x.txt").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError):
        export.export(str(tmp_path / "x.txt"), str(tmp_path / "c"))
    assert not (tmp_path / "c").exists()


def lookup():
    ns = {"__name__": "x"}
    exec(export.LOOKUP, ns)
    return ns


def test_the_search_finds_both_things_a_question_compares():
    """Passages about one of them must not take every place: found on HotpotQA, where a thing named in the question was ninth."""
    P = [f"Root Beer {i}: The Hires root beer date number {i}, a root beer sold by date and brand before others." for i in range(12)] + ["Lucozade: A soft drink made in England, first sold in 1927 in glass bottles, and marketed for the sick for many years."] + [f"Town {i}: A quiet place." for i in range(30)]
    assert P[12] in lookup()["top"](P, "Does Lucozade pre-date the date of the Hires root beer brand, a root beer?", 8, 5000)


@pytest.mark.parametrize("message,kept", [('Who directed the film "Aaina?"', "Aaina"), ("Which car is in the film directed by F. Gary Gray and written by Chris Morgan?", "directed by F. Gary"),
                                          ("Peter Dhao created a website. What was its slogan ?", "Peter Dhao")])
def test_the_hook_reads_the_whole_question(tmp_path, monkeypatch, message, kept):
    """A quotation mark after the question mark, initials and a sentence before the question must not cut the search short."""
    ns, asked = lookup(), []
    (tmp_path / "text.json").write_text(json.dumps(["a", "b"]), encoding="utf-8")
    (tmp_path / "hook.json").write_text(json.dumps(["1", "2", "3", "4"]), encoding="utf-8")
    ns["__file__"] = str(tmp_path / "lookup.py")
    (tmp_path / "gate.json").write_text("{}", encoding="utf-8")
    ns["about"] = lambda P, q, gate, again: asked.append(q)
    ns["hook"]({"prompt": message + "\n\n(Reply in one sentence.)", "session_id": "a"})
    assert kept in asked[0] and "Reply" not in asked[0]


def test_a_task_gets_its_own_wording_and_the_section_that_a_passage_names(tmp_path, capsys):
    """A question keeps its wording and its passages; a task also gets the section whose heading a passage names in small letters."""
    ns = lookup()
    P = ["Order keys: The key of an order is the shop and the checksum of the canonical body.", "Canonical body: JSON without spaces."] + [f"Rule {i}: The clerk {i} files paper {i} at noon." for i in range(40)]
    (tmp_path / "text.json").write_text(json.dumps(P), encoding="utf-8")
    (tmp_path / "hook.json").write_text(json.dumps(["ASK", "LATER", "NOTHING", "WORK"]), encoding="utf-8")
    (tmp_path / "gate.json").write_text(json.dumps(export.gate(P, "en")), encoding="utf-8")
    ns["__file__"] = str(tmp_path / "lookup.py")
    os.environ["CLAUDE_PLUGIN_DATA"] = str(tmp_path / "data")
    try:
        ns["hook"]({"prompt": "Write a function for the key of an order", "session_id": "a"})
        out = capsys.readouterr().out
        assert out.startswith("WORK") and P[0] in out and P[1] in out
        ns["hook"]({"prompt": "What is the key of an order?", "session_id": "b"})
        out = capsys.readouterr().out
        assert out.startswith("ASK") and P[1] not in out
    finally:
        del os.environ["CLAUDE_PLUGIN_DATA"]


def test_the_plugin_leaves_everyday_messages_alone():
    """The old bar let 7 of 10 everyday messages through on long texts: a word that is rare in the text but common everywhere counted as evidence."""
    P = [f"Permit {i}: The harbour master writes permit {i} for a crane at quay{i}." for i in range(60)] + ["Mooring fee: A boat of 12 metres pays 30 dollars.", "Visits: A good way to make friends. The best time to visit is spring.", "Repairs: Fix the rail first. Write a list."]
    ns, g = lookup(), export.gate(P, "en")
    about = lambda q, again=False: ns["about"](P, q, g, again)
    assert about("What is the mooring fee for a boat?") and about("Does the harbour master need a permit for the crane?")
    assert not any(map(about, ("What is a good way to make bread?", "Fix the failing test in app.py", "What is the best time to visit Rome?", "Write a function that sorts a list", "continue", "")))
    assert g["cuts"][1] < g["cuts"][0] and about("And for a boat of 20 metres?", True)
