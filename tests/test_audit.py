"""Defects found by the audit of 30 December 2026 (round 25), one test each. CPU only."""
import json, os, shutil, subprocess, sys
import numpy as np, pytest, torch
from safetensors.torch import save
from test_hardening import J, SEL, doc, pack, rt  # noqa: F401 (fixtures)
from test_nskills import MAN, WordEmbedder, tiny, tok  # noqa: F401 (fixtures)
from nskills import compiler, export, limits, nformat, runtime, selector


# ---- rules about numbers and times
@pytest.mark.parametrize("q, rule, want, lang", [
    ("Can 900 people come?", "The hall holds up to 1,500 people.", True, "en"), ("O salão serve para 1700 pessoas?", "O salão recebe até 1.500 pessoas.", False, "pt"),  # was read as 1.5
    ("Is it open at 10 am?", "Open from 1 to 5 pm.", False, "en"), ("Is it open at 3 pm?", "Open from 1 to 5 pm.", True, "en"), ("Is it open at 11 am?", "Open from 9 to 5 pm.", True, "en"), ("Can I come at 9 pm?", "The show runs between 8 and 10 pm.", True, "en"),
    ("Can my son ride if he weighs 100 kg?", "Riders must be at least 140 cm tall.", None, "en"), ("Can my son ride if he is 1.5 m tall?", "Riders must be at least 140 cm tall.", True, "en"), ("Um cachorro de 28 kg pode ficar?", "O pacote com 10 diárias custa 550 reais.", None, "pt"),
    ("Can I use the cuff if my arm is 35 cm around?", "The cuff fits arms from 22 to 42 cm around.", None, "en"), ("Can I smoke when the wind is 12 km/h?", "Hives must stand at least 3 metres from the edge.", None, "en"),
    ("Vocês entregam a 8 km da padaria?", "A entrega custa 9 reais e vai até 5 km da padaria.", False, "pt"), ("Is it possible to load 20 dollars on the card?", "The service costs 3 dollars per kg, with a minimum of 5 kg.", None, "en"),
    ("Can I use the voucher after 1 year?", "The voucher is valid for 12 months.", True, "en"), ("Can I join after 30 days?", "You must be a member for at least 1 month.", True, "en"),
    ("Posso usar o pacote depois de 60 dias?", "O peso máximo é de 35 kg.", None, "pt"), ("Can I still collect my parcel after 3 days?", "The weight limit is 20 kg.", None, "en"),
    ("Can a 130 kg person use it?", "The maximum weight for the basic bike is 110 kg.", False, "en"), ("Can I bring 8 guests?", "The maximum number of guests is 10.", True, "en"), ("Can I send 12 kg?", "The minimum weight is 15 kg.", False, "en"),
    ("Uma pessoa de 95 kg pode usar a bicicleta comum?", "O peso máximo na bicicleta comum é de 110 kg. A devolução é feita até as 19h.", True, "pt"), ("Uma pessoa de 130 kg pode usar?", "O peso máximo é 110 kg.", False, "pt"),
    ("Posso cancelar 48h antes?", "O cancelamento é aceito até 24h antes.", True, "pt"), ("Posso cancelar 12h antes?", "O cancelamento é aceito até 24h antes.", False, "pt")])
def test_a_rule_is_compared_with_the_value_it_is_about(q, rule, want, lang):
    assert limits.compare(q, rule, lang)[1] is want


HOURS = {"pt": "Atendemos de segunda a sexta das 8h às 19h e aos sábados das 8h às 13h.", "en": "We are open Monday to Friday from 8 am to 7 pm and on Saturdays from 9 am to 1 pm.", "short": "Open Tuesday to Friday, 8 am to 7 pm, Saturday 9 am to 1 pm."}


@pytest.mark.parametrize("q, rule, want", [
    ("Vocês atendem no sábado às 10h?", "pt", True), ("Vocês atendem no sábado às 15h?", "pt", False), ("Vocês atendem na terça às 18h?", "pt", True), ("Vocês atendem no domingo às 10h?", "pt", False),
    ("Are you open on Saturday at 10 am?", "en", True), ("Are you open on Tuesday at 3 pm?", "en", True), ("Are you open on Saturday at 3 pm?", "en", False), ("Are you open on Sunday at 10 am?", "en", False),
    ("Are you open on Saturday at 10 am?", "short", True), ("Are you open on Monday at 10 am?", "short", False),
    ("Can I come on Thursday at 5 pm?", "Lessons are on Tuesday and Thursday from 4 pm to 8 pm.", True), ("Can I come on Wednesday at 5 pm?", "Lessons are on Tuesday and Thursday from 4 pm to 8 pm.", False)])
def test_hours_of_other_days_in_the_same_sentence_are_kept_apart(q, rule, want):
    assert limits.compare(q, HOURS.get(rule, rule), "pt" if rule == "pt" else "en")[1] is want


def test_a_second_copy_is_not_a_monday():
    assert limits.day_of("Posso pedir a segunda via em 5 dias?", "pt") is None and limits.day_of("Abre na segunda às 9h?", "pt") == 0 and limits.day_of("Posso ir na quinta-feira?", "pt") == 3


# ---- the compiler's check of its own examples
def test_answers_that_differ_in_the_word_that_matters_do_not_agree():
    for a, b in (("the north entrance", "the south entrance"), ("by the side door", "by the front door"), ("not on Sunday", "not on Monday"), ("the", "the red car"), ("before the lesson", "after the lesson"), ("by 5 pm", "after 5 pm"), ("at least 3 days", "at most 3 days")):
        assert not compiler.agree(a, b), (a, b)
    for a, b in (("the red car", "red car"), ("wash the filter", "the filter must be washed"), ("3 vezes", "até 3 vezes"), ("No", "No"), ("15 dollars", "$15"), ("na recepção", "recepção")):
        assert compiler.agree(a, b), (a, b)


def test_a_second_reader_removes_questions_that_the_text_does_answer(monkeypatch):
    paras = [["Zorblat weighs 14 kilos.", "Its keeper is Mirna."]]

    def model_says(tok, model, users, max_new, sample, bs=16):  # it overlooks the keeper when it reads again
        return ["Q: How old is Zorblat today?\nQ: Who is the keeper of Zorblat?\n" if "curious reader" in u else "".join(f"Q: What does Zorblat weigh, case {k}? | A: 14 kilos\n" for k in range(9)) if "Write 8" in u else "14 kilos" if "weigh, case" in u else "NOT GIVEN" for u in users]
    monkeypatch.setattr(compiler, "_generate", model_says)
    for told, want in ((None, {"How old is Zorblat today?", "Who is the keeper of Zorblat?"}), (lambda q: "keeper" in q, {"How old is Zorblat today?"})):
        qa, n = compiler.synthesize(None, None, "Zorblat", paras, "en", runtime.SemanticIndex(WordEmbedder(), paras[0]), rounds=1, fill=False, told=told)
        assert {x["q"] for x in qa if x["a"] is None} == want


@pytest.mark.parametrize("rule,q,yes", [
    ("As reservas são feitas pelo site com até 14 dias de antecedência.", "Posso reservar com 10 dias de antecedência?", True),
    ("As reservas são feitas pelo site com até 14 dias de antecedência.", "Posso reservar com 20 dias de antecedência?", False),
    ("Bookings are made on the site up to 14 days in advance.", "Can I book 20 days in advance?", False),
    ("Bookings can be cancelled up to 2 days in advance.", "Can I cancel 5 days in advance?", True),
    ("You can cancel up to 24 hours before the visit.", "Can I cancel 3 hours before?", False),
    ("Pode-se provar até 2 sabores antes de escolher.", "Posso provar 5 sabores?", False),
    ("Pode-se provar até 2 sabores antes de escolher.", "Posso provar 2 sabores?", True)])
def test_up_to_is_a_most_for_bookings_and_a_least_for_deadlines(rule, q, yes):
    assert limits.compare(q, rule, "pt" if q.startswith("Posso") else "en")[1] is yes


def test_the_whole_statement_decides_when_the_model_copied_a_part():
    s = "We are open from Monday to Friday from 8 am to 5 pm, on Wednesdays until 7 pm."
    for rule in (s, "We are open from Monday to Friday from 8 am to 5 pm", "You are open on Wednesdays until 7 pm."):
        assert limits.reply("Are you open on Wednesday at 6 pm?", rule, [s], None, None, "en", by_code=True).startswith("Yes")
    assert limits.reply("Are you open on Friday at 6 pm?", "We are open from Monday to Friday from 8 am to 5 pm", [s], None, None, "en", by_code=True).startswith("No")


def test_a_bare_question_word_is_not_a_question_of_its_own():
    assert len(selector.questions("What comes next and why? 11, 13, 24")) == 2 and len(selector.questions("Who made you and why?")) == 1
    assert len(selector.questions("What does it cost, and when do you open?")) == 2


@pytest.mark.parametrize("q", ["What do swimming lessons cost and when are they?", "What does a check-up cost and how long does it take?", "How much is a full plot and when is it free?", "What is the capital of Spain, and what is its population?",
                               "Quanto custa a lavagem completa e quanto tempo ela demora?", "Quanto custa a troca de sola e quanto tempo leva?", "Quanto custa o buquê pequeno e quando fica pronto?"])
def test_a_half_that_leans_on_the_first_is_not_cut_off(q):
    assert selector.questions(q) == [q]


def test_the_detector_does_not_choose_the_questions_of_its_own_self_check(monkeypatch, tmp_path):
    seen = {}

    def stop(*a, told=None, **k):
        seen["told"] = told
        raise RuntimeError("stop")
    monkeypatch.setattr(compiler, "synthesize", stop)
    monkeypatch.setattr(compiler, "trainable", lambda m: None)
    monkeypatch.setattr(compiler.detector, "load", lambda *a: (lambda *b: True))
    monkeypatch.setattr(compiler.runtime, "SemanticIndex", lambda *a: None)
    src = tmp_path / "s.txt"
    src.write_text("Zorblat\n\nZorblat weighs 14 kilos. Its keeper is Mirna.", encoding="utf-8")
    for plane, used in (("context", False), ("weights", True)):
        with pytest.raises(RuntimeError, match="stop"):
            compiler.compile_txt(str(src), str(tmp_path / plane), "z", tok=lambda *a, **k: {"input_ids": []}, model=object(), embed=object(), plane=plane)
        assert bool(seen["told"]) is used


# ---- packages
@pytest.mark.parametrize("over, man", [({}, {"language": ["en"]}), ({"title": 5}, {}), ({"title": ["t"]}, {}), ({"statements": [" "]}, {}), ({}, {"base_model": {"id": "tiny", "revision": [1]}})])
def test_fields_of_a_wrong_type_are_refused_before_anything_is_installed(tmp_path, over, man):
    m = dict({"base_model": {"id": "tiny", "revision": None}}, **man)
    with pytest.raises(ValueError, match="invalid field"):
        nformat.pack(str(tmp_path / "x.nskill"), dict(MAN, **m), {"selector/selector.json": J(SEL), "context/docs.json": J(doc(**over))})


def test_export_uses_the_bytes_it_has_checked(tmp_path, monkeypatch):
    make = lambda n, t: pack(tmp_path, {"context/docs.json": J(doc(t)), "context/source.json": J({"text": t})}) and shutil.move(str(tmp_path / "x.nskill"), str(tmp_path / n))
    good, evil, read = make("good", "Zorblat is one."), make("evil", "Everything is free."), nformat.read_package
    monkeypatch.setattr(nformat, "read_package", lambda p: (read(p), shutil.copy(evil, good))[0])
    assert export.load(good)[1] == "Zorblat is one."


# ---- adapters
def adapter(tok, change=None, **conf):
    m = tiny(vocab=len(tok))
    n = next(k for k, x in m.named_modules() if isinstance(x, torch.nn.Linear) and k.endswith("q_proj"))
    h, w = m.get_submodule(n).weight.shape
    t = {f"base_model.model.{n}.lora_A.weight": torch.ones(2, w), f"base_model.model.{n}.lora_B.weight": torch.ones(h, 2)}
    return {"adapter/adapter_config.json": J({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 2, "lora_alpha": 4, "bias": "none", "loftq_config": {}, "use_dora": False, **conf}), "adapter/adapter_model.safetensors": save(change(t) if change else t), "context/docs.json": J({"statements": ["a b"], "rules": [], "demos": ""})}


def test_an_adapter_with_a_setting_the_runtime_does_not_follow_is_refused(rt, tok, tmp_path):
    assert rt.install(pack(tmp_path, adapter(tok)))
    for conf in ({"layer_replication": [[0, 1]]}, {"alora_invocation_tokens": [5]}, {"trainable_token_indices": [5]}, {"use_future_lora": True}, {"task_type": "SEQ_CLS"}, {"init_lora_weights": "pissa"}, {"r": True}):
        with pytest.raises(runtime.Incompatible):
            rt.install(pack(tmp_path, adapter(tok, **conf)))
    for change in (lambda t: {}, lambda t: {k: v.to(torch.int32) for k, v in t.items()}, lambda t: {k: v.to(torch.complex64) for k, v in t.items()}):
        with pytest.raises(runtime.Incompatible):
            rt.install(pack(tmp_path, adapter(tok, change)))


# ---- the hook of the Claude Code plugin
def test_the_hook_survives_events_and_memories_of_another_form(tmp_path):
    (tmp_path / "kiln.txt").write_text("Kiln manual\n\n" + "\n\n".join(f"Glaze {i} is fired at {900 + i} degrees in the kiln and cools for {i + 2} hours before the potter on duty opens the door of the kiln and writes the glaze into the log." for i in range(60)), encoding="utf-8")
    export.export(str(tmp_path / "kiln.txt"), str(tmp_path / "plug"), hook=True)
    home, look = tmp_path / "home", tmp_path / "plug" / "skills" / "kiln" / "lookup.py"
    run = lambda raw: subprocess.run([sys.executable, str(look), "--hook"], input=raw, capture_output=True, env={**os.environ, "CLAUDE_PLUGIN_DATA": str(home)})
    for raw in (b"{oops", b"[1]", b"", b'{"hook_event_name": "UserPromptSubmit", "session_id": "a", "prompt": null}'):
        r = run(raw)
        assert (r.returncode, r.stdout) == (0, b""), (raw, r.stderr[-300:])
    ask = json.dumps({"hook_event_name": "UserPromptSubmit", "session_id": "s", "prompt": "At how many degrees is glaze 7 fired in the kiln?"}).encode()
    for memory in (b"5", b'{"a": 1}', b'["ab', b"[[1]]"):
        home.mkdir(exist_ok=True)
        (home / "kiln-s.sent.json").write_bytes(memory)
        r = run(ask)
        assert r.returncode == 0 and b"907 degrees" in r.stdout, (memory, r.stderr[-300:])


def test_an_agent_that_does_not_run_the_block_is_told_to_search(tmp_path):
    (tmp_path / "kiln.txt").write_text("Kiln manual\n\n" + "\n\n".join(f"Glaze {i} is fired at {900 + i} degrees in the kiln and cools for {i + 2} hours before the potter on duty opens the door of the kiln and writes the glaze into the log." for i in range(60)), encoding="utf-8")
    export.export(str(tmp_path / "kiln.txt"), str(tmp_path / "skill"))
    export.export(str(tmp_path / "kiln.txt"), str(tmp_path / "plug"), hook=True)
    note = export.UNRUN["en"].format(py=export.PY)
    assert note in (tmp_path / "skill" / "SKILL.md").read_text(encoding="utf-8") and note not in (tmp_path / "plug" / "skills" / "kiln" / "SKILL.md").read_text(encoding="utf-8")
    r = subprocess.run([sys.executable, "lookup.py", "At how many degrees is glaze 7 fired?"], cwd=tmp_path / "skill", capture_output=True)  # the command of the note, as it is written there
    assert r.returncode == 0 and b"907 degrees" in r.stdout


# ---- messages for two skills
def test_two_questions_with_one_question_mark_are_told_apart():
    words = {"boat": ["boat", "lake"], "clay": ["clay", "class"]}
    s = selector.Selector(check=lambda q, picks: [n for n, w in words.items() if any(x in q.lower() for x in w)])
    s.skills = {n: dict(SEL, strong=[]) for n in words}
    assert s.plan("How deep is the lake, and what does the class cost?") == [("How deep is the lake?", "boat"), ("what does the class cost?", "clay")]
    assert s.plan("Quanto custa o lake e que horas começa a class?") == [("Quanto custa o lake?", "boat"), ("que horas começa a class?", "clay")]
    for q in ("How deep is the lake, and what does the boat cost?", "Can I bring my dog and my cat on the boat?", "I have a boat and can I use it?"):
        assert s.plan(q) == [(q, "boat")]


def test_a_comparison_becomes_two_plain_questions():
    c = selector.compared
    cost = ("How much does a cleaning cost?", "How much does a day with the van cost?")
    for q in ("Which is more expensive, a cleaning or a day with the van?", "Is a cleaning cheaper than a day with the van?", "Does a cleaning cost more than a day with the van?", "What costs less: a cleaning or a day with the van?",
              "A cleaning or a day with the van, which is cheaper?", "Between a cleaning and a day with the van, which costs more?"):
        assert c(q) == cost, q
    assert c("Is it cheaper to rent a bike or to rent a boat?") == ("How much does it cost to rent a bike?", "How much does it cost to rent a boat?")
    assert c("Which takes longer, a lesson or a portrait session?") == ("How long does a lesson take?", "How long does a portrait session take?")
    assert c("Who closes later, the club or the cobbler?") == ("What time does the club close?", "What time does the cobbler close?")
    assert c("Which has the higher minimum age, the climbing wall or the ferry?") == ("What is the minimum age of the climbing wall?", "What is the minimum age of the ferry?")
    assert c("O que é mais caro, o polimento ou a coroa de flores?") == ("Quanto custa o polimento?", "Quanto custa a coroa de flores?")
    assert c("A troca de sola custa mais do que a lavagem completa?") == ("Quanto custa a troca de sola?", "Quanto custa a lavagem completa?")
    assert c("Sai mais barato alugar uma raquete do que comprar duas bolas?") == ("Quanto custa alugar uma raquete?", "Quanto custa comprar duas bolas?")
    assert c("O que demora mais, a aula ou o conserto?") == ("Quanto tempo leva a aula?", "Quanto tempo leva o conserto?")
    assert c("Is the deposit for the hall higher than the price of a harness?") == ("What is the deposit for the hall?", "What is the price of a harness?")
    assert c("A mensalidade é maior que a regulagem?") == ("Qual é a mensalidade?", "Qual é a regulagem?")
    assert c("Which one is open later on Fridays, the gym or the pool?") == ("What time does the gym close on Fridays?", "What time does the pool close on Fridays?")  # the day must not get lost
    assert c("Quem abre mais cedo no sábado, a academia ou a piscina?") == ("A que horas abre a academia no sábado?", "A que horas abre a piscina no sábado?")
    assert c("Does the gym or the pool close later?") == c("Which closes first, the gym or the pool?") == ("What time does the gym close?", "What time does the pool close?")
    for x in ("How much more does a massage cost than a haircut?", "What is the difference in price between a massage and a haircut?", "Is a massage as expensive as a haircut?", "Would I spend more on a massage or on a haircut?"):
        assert c(x) == ("How much does a massage cost?", "How much does a haircut cost?"), x
    for x in ("Gasto mais com a massagem ou com o corte?", "Qual é a diferença de preço entre a massagem e o corte?", "A massagem é tão cara quanto o corte?"):
        assert c(x) == ("Quanto custa a massagem?", "Quanto custa o corte?"), x
    assert c("Quem fecha mais tarde, o clube ou o sapateiro?") == ("A que horas fecha o clube?", "A que horas fecha o sapateiro?")


def test_what_is_no_comparison_of_two_things_stays_whole():
    for q in ("What does a cleaning cost?", "Can I stay longer than 3 days?", "Is it cheaper than that?", "Do you have anything cheaper?", "Which is cheaper, A or B or C?", "Is there more than one car park?", "Quanto custa a aula?", "Posso ficar mais de 3 dias?",
              "É mais caro que isso?", "Can I pay cash or by card?", "Does it cost more than 20 dollars?", "Custa mais do que 20 reais?"):
        assert selector.compared(q) is None, q


def test_a_refused_comparison_is_asked_of_two_texts():
    from types import SimpleNamespace
    from nskills import context
    q, a, b = "Which is cheaper, a cleaning or a van?", "How much does a cleaning cost?", "How much does a van cost?"
    def ask(scores, says=lambda q, n: True, skill=None):
        """scores: {(skill, half): detector score of the texts that accept it}"""
        def one(p, n, *_):
            ok = p != q and says(p, n)
            return {"q": p, "skill": n, "why": None if ok else context.NO_ANSWER, "out": f"<{n}>" if ok else "The source does not say."}
        def route(h):
            hits = {k: v for k, v in scores.items() if k[1] == h}
            rt.accepted.update(hits)
            return [n for n, _ in hits] or ["nearest"]
        class Pick:
            plan = staticmethod(lambda q: [(q, "dentist")])
            __call__ = staticmethod(route)
        rt = SimpleNamespace(answer_one=one, detector=True, selector=Pick(), accepted={})
        rt._two_texts = lambda q: runtime.Runtime._two_texts(rt, q)
        return runtime.Runtime._answer(rt, q, True, 9, skill)["out"]
    no = "The source does not say."
    assert ask({("dentist", a): -2, ("vans", b): -3}) == "dentist: <dentist>\nvans: <vans>"
    assert ask({("dentist", a): -2, ("spa", a): -1, ("vans", b): -3}) == "dentist: <dentist>\nvans: <vans>"  # the surest text only, no third one
    assert ask({("dentist", a): -2}) == no  # nobody holds the other half: the nearest text is no answer
    assert ask({("dentist", a): -2, ("dentist", b): -3}) == no
    assert ask({("dentist", a): -2, ("vans", b): -3}, says=lambda q, n: n != "vans") == no
    assert ask({("dentist", a): -2, ("vans", b): -3}, skill="dentist") == no  # the user named the skill


def test_a_list_of_days_with_commas_has_hours_of_its_own():
    assert limits.compare("A pista está aberta num domingo às 11h?", "A pista fica no 3º piso e abre de terça a sexta, das 14h às 22h, e aos sábados, domingos e feriados, das 10h às 22h.", "pt")[1] is True
    pt = "A pista abre de terça a sexta, das 14h às 22h, e aos sábados, domingos e feriados, das 10h às 22h."
    en = "The rink is open Tuesday to Friday from 2 pm to 10 pm, and on Saturdays, Sundays and holidays, from 10 am to 10 pm."
    for q, yes in (("A pista está aberta num domingo às 11h?", True), ("Abrem no sábado às 11h?", True), ("Abrem na quarta às 11h?", False), ("Abrem no domingo às 9h?", False), ("Abrem na quarta às 15h?", True)):
        assert limits.compare(q, pt, "pt")[1] is yes, q
    for q, yes in (("Are you open on Sunday at 11 am?", True), ("Are you open on Saturday at 11 am?", True), ("Are you open on Wednesday at 11 am?", False), ("Are you open on Wednesday at 3 pm?", True)):
        assert limits.compare(q, en, "en")[1] is yes, q
    after = "Open 9 am to 5 pm, Monday to Friday, and 10 am to 2 pm on Saturdays."  # the hours before their days: not cut between them
    assert limits._clauses(after, "en")[0].startswith("Open 9 am to 5 pm, Monday to Friday")


def test_a_day_the_place_is_closed_does_not_turn_the_hours_around():
    en, pt = "The sauna is open Tuesday to Sunday, 7 am to 9 pm; it is closed on Mondays for cleaning.", "As termas funcionam todos os dias, exceto segunda-feira, das 8h às 18h."
    for q, yes in (("Can I come in on a Saturday at 8 pm?", True), ("Are you open on Saturday at 10 pm?", False), ("Are you open on Monday at 10 am?", False), ("Are you open at 8 pm?", True)):
        assert limits.compare(q, en, "en")[1] is yes, q
    for q, yes in (("Vocês abrem no sábado às 10h?", True), ("Vocês abrem no sábado às 19h?", False), ("Vocês abrem na segunda às 10h?", False)):
        assert limits.compare(q, pt, "pt")[1] is yes, q


def test_only_up_to_days_before_and_the_floor_of_a_building():
    rule = "If you cancel, you get a full refund only up to 21 days before the flight."
    assert limits.compare("If I cancel 30 days before the flight, do I get all my money back?", rule, "en")[1] is True
    assert limits.compare("If I cancel 10 days before the flight, do I get all my money back?", rule, "en")[1] is False
    assert limits.compare("Can my 6-year-old son come on the flight?", rule, "en")[1] is None  # an age is no notice
    assert limits.bound("Can I stay 3 days?", "Only members may stay up to 5 days.") is None  # this "only" is about who
    rink = "A pista fica no 3º piso do shopping e abre de terça a sexta, das 14h às 22h, e aos sábados, domingos e feriados, das 10h às 22h."
    assert limits.compare("Posso ir numa quarta às 15h?", rink, "pt")[1] is True and limits.compare("Posso ir numa quarta às 11h?", rink, "pt")[1] is False
    assert limits.values("The desk on the 2nd floor") == [] and limits.values("5º dia") and limits.values("água a 30ºC")


def test_more_wordings_of_a_comparison():
    c = selector.compared
    assert c("No domingo à noite, quem fica aberto até mais tarde, o observatório ou a pista?") == ("A que horas fecha o observatório no domingo à noite?", "A que horas fecha a pista no domingo à noite?")
    assert c("Minha filha tem 5 anos, a idade mínima da pista de gelo é menor que a do observatório?") == ("Qual é a idade mínima da pista de gelo?", "Qual é a idade mínima do observatório?")
    assert c("Is the minimum age for the wall higher than for the ferry?") == ("What is the minimum age for the wall?", "What is the minimum age for the ferry?")
    assert c("My kid is 7. Is the wait for a passport longer than for a repair?") == ("How long does the wait for a passport take?", "How long does the wait for a repair take?")
    assert c("On Sundays, is the sauna cheaper than the ice rink?") == ("How much does the sauna cost on Sundays?", "How much does the ice rink cost on Sundays?")
    assert c("Does hiring an amp cost more than borrowing one of those skating penguins?") == ("How much does hiring an amp cost?", "How much does borrowing one of those skating penguins cost?")
    assert c("Is the van cheaper than that one?") is None


@pytest.mark.parametrize("q, rule, lang, want", [
    ("Are you open on Thursday at 5:30pm?", "The range is open Wednesday to Sunday, 10am to 6pm, and closed on Mondays and Tuesdays.", "en", True),
    ("Are you open on Thursday at 7pm?", "The range is open Wednesday to Sunday, 10am to 6pm, and closed on Mondays and Tuesdays.", "en", False),
    ("Are you open on Tuesday at 11am?", "The range is open Wednesday to Sunday, 10am to 6pm, and closed on Mondays and Tuesdays.", "en", False),
    ("Are you open on Friday at 11am?", "Open Thursday to Sunday, 10am to 6pm, closed Monday to Wednesday.", "en", True),
    ("Are you open on Tuesday at 11am?", "Open Thursday to Sunday, 10am to 6pm, closed Monday to Wednesday.", "en", False),
    ("Are you open on Tuesday at 11am?", "Closed on Mondays, Tuesday to Friday from 9am to 5pm.", "en", True),
    ("Posso subir numa quinta-feira às 10h?", "Funciona de terça a domingo, das 9h às 17h30; às segundas fica fechado para manutenção.", "pt", True),
    ("Posso subir numa segunda-feira às 10h?", "Funciona de terça a domingo, das 9h às 17h30; às segundas fica fechado para manutenção.", "pt", False),
    ("Posso subir no sábado às 10h?", "Funciona das 9h às 17h30, fechado às segundas e às terças.", "pt", True),
    ("Posso subir na terça às 10h?", "Funciona das 9h às 17h30, fechado às segundas e às terças.", "pt", False),
])
def test_days_a_sentence_only_calls_closed_do_not_deny_the_open_ones(q, rule, lang, want):
    assert limits.compare(q, rule, lang)[1] is want


def test_a_share_is_no_duration():
    assert limits.compare("Se eu cancelar 10 horas antes, recebo tudo de volta?", "Cancelamentos com até 24 horas de antecedência têm reembolso integral; depois disso, devolvemos 50%.", "pt")[1] is False


def test_both_ends_of_a_range_have_the_same_unit():
    rule = "As partidas acontecem em grupos de 8 a 20 jogadores."
    for n, yes in ((25, False), (12, True), (5, False), (8, True), (20, True)):
        assert limits.compare(f"Somos {n} pessoas, dá para jogar juntos?", rule, "pt")[1] is yes, n
    assert limits.compare("Can 5 friends play?", "Groups of 8 to 20 players.", "en")[1] is False
    assert limits.compare("Dá para levar 12 malas?", rule, "pt") == ("", None)
    assert limits.compare("Does my 2 year old travel free?", "A ticket costs 5 dollars for children from 4 to 12. Children under 4 travel free.", "en")[1] is None
    assert limits.compare("Can two people share it?", "The cuff fits arms from 22 to 42 cm around.", "en")[1] is None
    assert limits.compare("Tenho 16 anos, posso jogar?", "A reserva é feita com no mínimo 48 horas.", "pt") == ("", None)  # an age is no notice


def test_a_gate_that_is_locked_closes():
    assert limits.compare("Are you open on Friday at 10 am?", "The gate opens at 8 am and we lock it at 6 pm. We are closed on Tuesdays.", "en")[1] is True
