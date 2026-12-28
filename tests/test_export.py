"""Packages as agent skill folders."""
import json, re, shutil, subprocess, sys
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
    assert mark and "allowed-tools: Bash(python:*)" in md
    if sh := shutil.which("bash"):  # the block itself, as the agent's shell gets it
        block = re.search(r"```!\n(.*?)\n```", md, re.S)[1].replace("${CLAUDE_SKILL_DIR}", out.as_posix()).replace("$ARGUMENTS", evil).replace("python ", f'"{sys.executable.replace(chr(92), "/")}" ', 1)
        r = subprocess.run([sh], input=block.encode(), capture_output=True).stdout.decode("utf-8", "replace")
        assert "HACKED" not in r and ("Loja" in r or "Esta" in r)
    assert "Loja 33: " in ask("Onde fica a loja 33?") and "produto5 " not in (out / "SKILL.md").read_text(encoding="utf-8")


def test_a_plugin_brings_the_passages_with_the_question(tmp_path):
    text = "Guia\n\n" + "\n\n".join(f"Loja {i}\n\nA loja {i} vende produto{i} e fica na rua {i * 7}." + " Aberta todos os dias da semana." * 8 for i in range(40)) + "\n\nEstação\n\nO trem para Évora sai às 9h.\n"
    out = tmp_path / "p"
    assert export.export(packed(tmp_path, text, "pt"), str(out), hook=True) == "lookup"
    assert json.loads((out / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["name"] == "demo" and (out / "skills" / "demo" / "SKILL.md").exists()
    cmd = json.loads((out / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert cmd == 'python "${CLAUDE_PLUGIN_ROOT}/skills/demo/lookup.py" --hook'
    say = lambda q: subprocess.run([sys.executable, "-I", str(out / "skills" / "demo" / "lookup.py"), "--hook"], input=json.dumps({"prompt": q}).encode(), capture_output=True, check=True).stdout.decode("utf-8")
    assert "Trechos de" in say("Que horas sai o trem para Évora?") and "sai às 9h" in say("Que horas sai o trem para Évora?")
    assert say("Que horas sai o trem para Évora?\n\n(Responda em uma frase. A loja 3 e a loja 5 não interessam.)") == say("Que horas sai o trem para Évora?")
    assert say("continue") == say("fix the failing test in app.py") == say("/clear") == say("") == ""
    with pytest.raises(ValueError, match="short"):
        export.export(packed(tmp_path, "Town Pool\n\nA ticket costs 4 dollars.\n"), str(tmp_path / "q"), hook=True)
