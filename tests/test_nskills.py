"""CPU tests of the nskills package on a tiny random Qwen2 (no GPU, no LLM download). Run: python -m pytest tests -q"""
import json, os, sys, zipfile
import numpy as np, pytest, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf"))
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ROOT)
from nskills import compiler, context, coverage, decode, nformat, runtime, selector, source, validator

VOCAB = 64


def tiny(vocab=VOCAB, seed=0, dtype=torch.float32):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    c = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    return Qwen2ForCausalLM(c).to(dtype).eval()


# ---- decoder: identical to HF greedy in float32, with and without the repetition penalty, with good and with useless drafts
@pytest.mark.parametrize("penalty", [1.0, 1.1])
@pytest.mark.parametrize("k", [0, 1, 5, 12])
def test_decoder_equals_hf_greedy(penalty, k):
    drafted = 0
    for seed in range(6):
        m = tiny(seed=seed)
        g = torch.Generator().manual_seed(seed)
        ids = torch.randint(3, VOCAB, (1, 30), generator=g)
        ref = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=60, do_sample=False, repetition_penalty=penalty, pad_token_id=0)[0, 30:].tolist()
        for store in (None, decode.NgramIndex([ref]), decode.NgramIndex([torch.randint(3, VOCAB, (400,), generator=g).tolist()])):
            out, passes = decode.generate(m, ids, [2], 60, k=k, store=store, penalty=penalty)
            assert out == ref
            drafted += passes < len(out)
    assert (drafted > 0) == (k > 0)


def test_decoder_stops_at_eos_inside_a_draft():
    m = tiny(seed=1)
    ids = torch.tensor([[5, 6, 7, 8]])
    free, _ = decode.generate(m, ids, [], 20, penalty=1.0)
    eos = free[9]
    out, _ = decode.generate(m, ids, [eos], 20, store=decode.NgramIndex([[5, 6, 7, 8] + free]), penalty=1.0)
    assert out == free[:free.index(eos) + 1]


def test_index_never_drafts_across_sequences():
    ix = decode.NgramIndex([[1, 2, 3], [4, 5, 6]])
    assert ix.draft([1, 2], 5) == (2, [3]) and ix.draft([2, 3], 5) == (0, [])


# ---- package format
MAN = {"name": "demo", "version": "1.0", "base_model": {"id": "tiny", "revision": None}, "system_prompt": "s"}


def rewrite(src, dst, manifest=None, extra=()):
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst, "w") as b:
        for n in a.namelist():
            b.writestr(n, json.dumps(manifest) if manifest and n == "manifest.json" else a.read(n))
        for n, d in extra:
            b.writestr(n, d)


def test_format_roundtrip_and_manifest_edits(tmp_path):
    p, q = str(tmp_path / "a.nskill"), str(tmp_path / "b.nskill")
    nformat.pack(p, MAN, {"context/docs.json": b"{}"})
    assert nformat.verify(p) == []
    for key, val in (("system_prompt", "evil"), ("base_model", {"id": "other", "revision": None}), ("version", "2.0")):
        rewrite(p, q, dict(nformat.read_manifest(p), **{key: val}))
        assert "manifest digest mismatch" in nformat.verify(q)
    raw = bytearray(open(p, "rb").read())
    raw[raw.find(b"{}")] ^= 1
    open(q, "wb").write(raw)
    assert nformat.verify(q)


@pytest.mark.parametrize("bad", ["../../evil.json", "/abs.json", "C:/x.json", "a\\b.json", "a/../b.json", "run.py", "w.pkl", "CON"])
def test_unsafe_entries_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        nformat.pack(str(tmp_path / "x.nskill"), MAN, {bad: b"{}"})
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("name", ["../../x", "a/b", "", "a b"])
def test_unsafe_skill_names_are_refused(tmp_path, name):
    with pytest.raises(ValueError):
        nformat.pack(str(tmp_path / "x.nskill"), dict(MAN, name=name), {})


def test_unlisted_duplicate_and_compressed_entries(tmp_path):
    p, q = str(tmp_path / "a.nskill"), str(tmp_path / "b.nskill")
    nformat.pack(p, MAN, {"context/docs.json": b"{}"})
    rewrite(p, q, extra=[("more.json", b"{}")])
    assert any("unlisted" in x for x in nformat.verify(q))
    with pytest.warns(UserWarning):
        rewrite(p, q, extra=[("context/docs.json", b"[]")])
    assert "duplicate entries" in nformat.verify(q)
    with zipfile.ZipFile(p) as a, zipfile.ZipFile(q, "w", zipfile.ZIP_DEFLATED) as b:
        for n in a.namelist():
            b.writestr(n, a.read(n))
    assert nformat.verify(q) == ["compressed entries are not allowed"]
    open(q, "wb").write(b"not a zip")
    assert nformat.verify(q)[0].startswith("unreadable")


# ---- runtime
@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(*runtime.BASES["qwen3b"][:1], revision=runtime.BASES["qwen3b"][1])


def make_skill(path, model, tmp, name, seed, words, base="tiny"):
    from peft import LoraConfig, get_peft_model
    import copy
    torch.manual_seed(seed)
    pm = get_peft_model(copy.deepcopy(model), LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"]))
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=.3)
    d = str(tmp / name)
    pm.save_pretrained(d)
    rd = lambda f: open(os.path.join(d, f), "rb").read()
    sel = {"strong": words, "weak": [], "namespace": [], "ambiguous": [], "coef": None}
    nformat.pack(path, dict(MAN, name=name, base_model={"id": base, "revision": None}), {
        "adapter/adapter_model.safetensors": rd("adapter_model.safetensors"), "adapter/adapter_config.json": rd("adapter_config.json"),
        "context/docs.json": json.dumps({"statements": [f"{words[0]} is one.", "b"], "rules": [], "demos": ""}).encode(),
        "precise/rules.json": json.dumps([{"id": "r", "all": [words[0].lower()], "any": ["color"], "none": ["`"], "answer": "blue"}]).encode(),
        "selector/selector.json": json.dumps(sel).encode()})
    return pm.eval()


@pytest.fixture()
def two(tmp_path, tok):
    model = tiny(vocab=len(tok), dtype=torch.bfloat16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rt = runtime.Runtime("tiny", cache=str(tmp_path / "cache"), tok=tok, model=model)
    refs = {}
    for name, seed, w in (("one", 1, ["Zorblat"]), ("two", 2, ["Quimbly"])):
        refs[name] = make_skill(str(tmp_path / f"{name}.nskill"), model, tmp_path, name, seed, w)
        rt.install(str(tmp_path / f"{name}.nskill"))
    return rt, before, refs, tmp_path


def same(model, before):
    return all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_activation_equals_peft_merge_and_restores_bits(two):
    import copy
    rt, before, refs, _ = two
    merged = {n: copy.deepcopy(r).merge_and_unload().state_dict() for n, r in refs.items()}
    for _ in range(3):
        for n in ("one", "two"):
            rt.activate(n)
            assert same(rt.model, merged[n]) and not same(rt.model, before)
        rt.deactivate()
        assert same(rt.model, before)


def test_general_questions_run_on_the_untouched_base(two):
    rt, before, _, _ = two
    rt.answer("What is Zorblat?", max_new=3)
    assert rt.active == "one"
    r = rt.answer("What is the capital of France?", max_new=3)
    assert r["parts"][0]["plane"] == "base" and rt.active is None and same(rt.model, before)
    assert rt.answer("What is the capital of France?", max_new=3, skill="two")["parts"][0]["skill"] == "two"
    assert "Reference" not in rt.prompt(None, "hi") and r["out"] is not None


def test_mixed_question_is_split_and_each_part_uses_its_skill(two):
    rt, before, _, _ = two
    r = rt.answer("What is Zorblat? And how old is Quimbly?", max_new=3)
    assert [(p["q"], p["skill"]) for p in r["parts"]] == [("What is Zorblat?", "one"), ("how old is Quimbly?", "two")]
    rt.deactivate()
    assert same(rt.model, before)


def test_unpractised_parts_use_the_context_but_not_the_weights(two, monkeypatch):
    rt, before, _, _ = two
    lines = ["Zorblat.spin(x) turns x.", "Zorblat.fold(x) halves x."]
    rt.skills["one"]["coverage"] = c = coverage.Coverage(lines, [5, 0])
    ask = lambda q: rt.answer(q, max_new=3)["parts"][0]
    assert (ask("What is Zorblat.spin(3)?")["plane"], rt.active) == ("neural", "one")
    r = ask("What is Zorblat.fold(3)?")
    assert (r["plane"], r["why"], r["skill"]) == ("context", "name", "one") and same(rt.model, before)
    assert ask("What is Zorblat.spin(Zorblat.fold(3))?")["plane"] == "context" and ask("What is Zorblat.warp(3)?")["why"] == "unknown name"
    p = coverage.read(rt.tok, rt.model, "x", lines)
    assert p.shape == (2,) and abs(p.sum() - 1) < 1e-3
    for prob, plane in (([.9, .1], "neural"), ([.2, .8], "context")):
        monkeypatch.setattr(coverage, "read", lambda *a, prob=prob: prob)
        rt.activate("one")
        r = ask("Can Zorblat make it smaller?")
        assert (r["plane"], r["why"]) == (plane, "read")
    assert coverage.count(lines, ["Zorblat.spin(1)", "`spin`", "spin around"]) == [2, 0]


def test_precise_plane_answers_without_the_model(two):
    rt = two[0]
    r = rt.answer("Which color has Zorblat?")
    assert r["parts"][0]["plane"] == "precise" and r["out"] == "Answer: blue" and rt.active is None


def test_wrong_base_corrupt_package_and_uninstall(two):
    rt, before, _, tmp = two
    p = str(tmp / "other.nskill")
    make_skill(p, rt.model, tmp, "other", 3, ["Foo"], base="another-model")
    with pytest.raises(runtime.Incompatible, match="compiled for another-model"):
        rt.install(p)
    open(p, "ab").write(b"x" * 10)
    raw = bytearray(open(str(tmp / "one.nskill"), "rb").read())
    raw[len(raw) // 2] ^= 1
    open(p, "wb").write(raw)
    with pytest.raises(runtime.Incompatible, match="integrity"):
        rt.install(p)
    rt.activate("one")
    rt.uninstall("one")
    assert same(rt.model, before) and rt.selector("What is Zorblat?") == []


# ---- selector
def test_ordinary_words_do_not_activate_a_legacy_skill():
    s = selector.Selector()
    s.add("d", selector.legacy(["tessera", "spread", "tally"]))
    assert s("Spread the butter on the toast.") == [] and s("What does tessera.spread([1]) return?") == ["d"] and s("What is `tally`?") == ["d"]


def test_plan_keeps_inseparable_queries_whole():
    s = selector.Selector()
    for n, w in (("a", "Alphax"), ("b", "Betax")):
        s.add(n, {"strong": [w], "weak": [], "namespace": [], "ambiguous": [], "coef": None})
    q = "Is Alphax bigger than Betax?"
    assert s.plan(q) == [(q, "a"), (q, "b")]
    assert s.plan("Tell me about Alphax, its age and its size, and then Betax.") == [("Tell me about Alphax, its age and its size", "a"), ("Betax.", "b")]
    assert s.plan("O que é Alphax e quanto vale Betax?") == [("O que é Alphax", "a"), ("quanto vale Betax?", "b")]
    assert s.plan("Hello there") == [("Hello there", None)]


def test_plan_gives_a_statement_to_the_question_it_introduces():
    s = selector.Selector()
    for n, w in (("a", "Alphax"), ("b", "Betax")):
        s.add(n, {"strong": [w], "weak": [], "namespace": [], "ambiguous": [], "coef": None})
    assert s.plan("What is Alphax? Also, here is a list. How long is it in Betax?") == [("What is Alphax?", "a"), ("here is a list. How long is it in Betax?", "b")]
    assert s.plan("I bought Alphax. What is the total? What is Betax?") == [("I bought Alphax. What is the total?", "a"), ("What is Betax?", "b")]


# ---- TXT compiler
SOURCE = "Notes on Zorblat\n\nZorblat weighs 14 kilos. It was built by Vexinor in 1987.\n\nThe keeper, Quimblax, feeds Zorblat twice a day.\n"


def test_source_parsing_and_answer_check():
    title, paras, _ = source.read(SOURCE)
    assert title == "Notes on Zorblat" and paras == [["Zorblat weighs 14 kilos.", "It was built by Vexinor in 1987.", "The keeper, Quimblax, feeds Zorblat twice a day."]]
    assert compiler.language(SOURCE) == "en" and compiler.language("O livro que não está na mesa é de uma professora") == "pt"
    assert compiler.agree("14 kilos", "it weighs 14 kilos") and not compiler.agree("14 kilos", "15 kilos") and not compiler.agree("Vexinor", "Quimblax") and not compiler.agree("", "x")
    with pytest.raises(ValueError):
        source.read("only a title")


def test_reader_handles_ordinary_formatting():
    txt = "Pump\n====\n\nThe pump runs\nat 40 bar. Never open it.\n\n**Please do NOT touch the valve.**\n\n## Parts\n\nBefore use, check:\n\n1. the seal\n   and the ring\n2. `a || b`\n\n| Part | Age |\n|---|---|\n| seal | 3 years |\n\n    x = f(\n    1)\n"
    t, ps, heads = source.read(txt)
    s = [x for p in ps for x in p]
    assert t == "Pump" and heads == ["Pump", "Parts"] and source.missing(txt, t, ps, heads) == []
    assert s == ["The pump runs at 40 bar.", "Never open it.", "Please do NOT touch the valve.", "Before use, check:", "Parts: Before use, check: 1. the seal and the ring", "Parts: Before use, check: 2. `a || b`", "Parts: Before use, check: Part: seal; Age: 3 years", "    x = f(\n    1)"]
    assert source.missing(txt, t, [["The pump runs at 40 bar."]], heads)


class WordEmbedder:
    """Bag of hashed words: enough structure for the selector without a download."""
    def __call__(self, texts, bs=64):
        import re, zlib
        import numpy as np
        x = np.zeros((len(texts), 256), "float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                x[i, zlib.crc32(w.encode()) % 256] += 1
        return x / np.maximum(1e-6, np.linalg.norm(x, axis=1, keepdims=True))


def test_txt_to_validated_package(tmp_path, tok, monkeypatch):
    """The whole path with a tiny random model; only the question writing, which needs a real language model, is replaced."""
    qa = [{"q": f"What does Zorblat number {i} weigh?", "a": "14 kilos", "support": "Zorblat weighs 14 kilos."} for i in range(30)] + [{"q": "How old is Quimblax?", "a": None, "support": None}] * 3
    monkeypatch.setattr(compiler, "synthesize", lambda *a, **k: (list(qa), {"kept": 30}))
    src, out = tmp_path / "s.txt", str(tmp_path / "zorblat.nskill")
    src.write_text(SOURCE, encoding="utf-8")
    model = tiny(vocab=len(tok), dtype=torch.bfloat16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    compiler.compile_txt(str(src), out, "zorblat", steps=3, base="qwen", tok=tok, model=model, embed=WordEmbedder(), plane="weights")
    assert list(model.state_dict()) == list(before) and same(model, before)  # compiling leaves the base untouched
    rt = runtime.Runtime("qwen", cache=str(tmp_path / "cache"), tok=tok, model=model, embed=WordEmbedder())
    rep = validator.validate(out, rt, cycles=2)
    g = rep["gates"]
    assert g["source_exact"] and g["intact"] and g["damage_refused"] and g["other_base_refused"] and g["base_restored"] and same(model, before)
    assert not g["selfcheck_ge_80pct"] and not rep["pass"]  # a random model knows nothing, and the validator says so
    assert not os.path.exists(out + ".check") and rt.selector("How heavy is Zorblat?") == ["zorblat"]
    assert "Zorblat weighs 14 kilos." in rt.user_text("zorblat", "What does Zorblat weigh?")


def test_fitted_selector_can_be_written_as_json():
    """A numpy number reached the package when a negative scored above 0.5 and no positive carried one of the skill's own words: the first real compile failed after training."""
    class E32(WordEmbedder):
        def __call__(self, texts):
            return np.asarray(super().__call__(texts), dtype=np.float32)
    neg = ["what is the capital of france", "write a short poem", "how do planes fly"]
    pos = ["how deep is the tank", "who feeds the shrimp", "when is the tank cleaned"]
    s = selector.fit(E32(), pos, neg, [("how deep is it", True), (pos[0], False)], {"strong": [], "weak": [], "namespace": [], "ambiguous": []})
    assert s["hi"] > .5
    json.dumps(s)


def test_synthesis_fills_gaps_and_never_denies_a_given_fact(monkeypatch):
    paras = [["Zorblat weighs 14 kilos.", "Its keeper is Mirna."]]

    def model_says(tok, model, users, max_new, sample, bs=16):
        out = []
        for u in users:
            if "by this sentence of the text" in u:
                out.append("".join(f"Q: Who looks after Zorblat, case {k}? | A: Mirna\n" for k in range(6)))
            elif u.startswith("Text from") and "Write 8" in u:
                out.append("".join(f"Q: What does Zorblat weigh, case {k}? | A: 14 kilos\n" for k in range(9)))
            elif "curious reader" in u:
                out.append("Q: How old is Zorblat today?\nQ: Who is the keeper of Zorblat?\n")
            else:
                out.append("Mirna" if "keeper of" in u or "looks after" in u else "NOT GIVEN" if "How old" in u else "14 kilos")
        return out
    monkeypatch.setattr(compiler, "_generate", model_says)
    qa, n = compiler.synthesize(None, None, "Zorblat", paras, "en", runtime.SemanticIndex(WordEmbedder(), paras[0]))
    support = [x["support"] for x in qa]
    assert support.count(paras[0][0]) == 9 and support.count(paras[0][1]) == 6
    assert [x["q"] for x in qa if x["a"] is None] == ["How old is Zorblat today?"] and n["unanswerable_kept"] == 1


def test_readings_are_kept_only_when_they_give_the_checked_answer(monkeypatch):
    calls = []

    def base_reads(tok, model, users, max_new, sample, bs=16, system=None):
        calls.append(len(users))
        assert system == "S" and all("Zorblat weighs 14 kilos. Its keeper is Mirna.".split(". ")[0] in u for u in users)
        return ["It weighs that. Answer: 14 kilos" if "weigh" in u else "Answer: Quimblax" for u in users]
    monkeypatch.setattr(compiler, "_generate", base_reads)
    qa = [{"q": "What does it weigh?", "a": "14 kilos", "support": "Zorblat weighs 14 kilos."}, {"q": "Who is the keeper?", "a": "Mirna", "support": "Its keeper is Mirna."}, {"q": "How old is it?", "a": None, "support": None}]
    compiler.add_readings(None, None, qa, [["Zorblat weighs 14 kilos.", "Its keeper is Mirna."]], "S")
    assert calls == [2, 1, 1, 1] and [x.get("read") for x in qa] == ["It weighs that. Answer: 14 kilos", None, None]
    assert compiler.target(qa[0], "en", True) == qa[0]["read"] and compiler.target(qa[0], "en") == "Zorblat weighs 14 kilos. Answer: 14 kilos"
    assert compiler.target(qa[1], "en", True) == "Its keeper is Mirna. Answer: Mirna" and compiler.target(qa[2], "en", True) == compiler.UNKNOWN["en"]


def test_answer_loss_equals_the_library_loss():
    model = tiny()
    ids = torch.randint(5, VOCAB, (3, 12))
    att, lab = torch.ones_like(ids), ids.clone()
    att[1, 9:] = 0
    lab[:, :6] = -100
    lab[1, 9:] = -100
    want, got = model(input_ids=ids, attention_mask=att, labels=lab).loss, compiler.answer_loss(model, ids, att, lab)
    assert torch.allclose(want, got, atol=1e-6)


# ---- compiled context
def test_kept_state_gives_the_same_answer_as_the_whole_prompt():
    m = tiny()
    ids = torch.randint(3, VOCAB, (1, 40))
    whole = decode.generate(m, ids, [2], 24)[0]
    from transformers import DynamicCache
    c = DynamicCache()
    m.model(input_ids=ids[:, :30], past_key_values=c, use_cache=True)
    kv = [(l.keys, l.values) for l in c.layers]
    for _ in range(2):  # twice: the kept state must not change
        assert decode.generate(m, ids[:, 30:], [2], 24, prefix=(ids[0, :30].tolist(), kv))[0] == whole
    seen = []
    assert decode.generate(m, ids, [2], 24, gate=lambda h: seen.append(h) or True) == ([], 1)
    whole = m.model(input_ids=ids, output_hidden_states=True).hidden_states
    assert len(seen[0]) == len(whole) and all(torch.allclose(a, b[0, -1], atol=1e-5) for a, b in zip(seen[0], whole))


def test_context_skill_end_to_end(tmp_path, tok, monkeypatch):
    qa = [{"q": f"What does Zorblat number {i} weigh?", "a": "14 kilos", "support": "Zorblat weighs 14 kilos."} for i in range(30)]
    monkeypatch.setattr(compiler, "synthesize", lambda *a, **k: (list(qa), {"kept": 30}))
    src, out = tmp_path / "s.txt", str(tmp_path / "zorblat.nskill")
    src.write_text(SOURCE, encoding="utf-8")
    model = tiny(vocab=len(tok), dtype=torch.bfloat16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    compiler.compile_txt(str(src), out, "zorblat", base="qwen", tok=tok, model=model, embed=WordEmbedder())
    assert os.path.getsize(out) < 100_000
    rt = runtime.Runtime("qwen", cache=str(tmp_path / "cache"), tok=tok, model=model, embed=WordEmbedder())
    rt.gate = rt.detector = None  # both belong to the real model
    rep = validator.validate(out, rt, cycles=2)
    assert rep["gates"]["source_exact"] and rep["gates"]["base_restored"] and rep["gates"]["damage_refused"] and same(model, before)
    s, q = rt.skills["zorblat"], "What does Zorblat weigh?"
    a, b = context.parts(tok, s["docs"], s["index"], q)
    assert "Zorblat weighs 14 kilos." in a and "Zorblat weighs 14 kilos." in b and q in b and q not in a
    r = rt.answer(q, max_new=8)["parts"][0]
    assert r["plane"] == "context" and "zorblat" in rt.states.kept
    rt.gate = lambda h: True
    assert rt.answer(q)["out"] == context.DENIAL["en"]
    monkeypatch.setattr(context, "ROOM", 5)  # too long to keep: the nearest passages stand in
    a, b = context.parts(tok, s["docs"], s["index"], q)
    assert "Zorblat" not in a and "Zorblat weighs 14 kilos." in b
    rt.uninstall("zorblat")
    assert not rt.states.kept


def test_holds_reads_through_wording():
    assert compiler.holds("95373", "The sample size is 95,373.") and compiler.holds("Prevents zombie projects", "It exists to prevent zombie projects.")
    assert not compiler.holds("six weeks", "It takes two weeks.") and not compiler.holds("", "anything")


def test_skills_that_cannot_answer_stay_silent():
    from types import SimpleNamespace
    say = {("q", "a"): None, ("q", "b"): context.NO_ANSWER, ("r", "a"): context.NO_ANSWER, ("r", "b"): context.NO_ANSWER}
    one = lambda q, n, *_: {"q": q, "skill": n, "why": say[q, n], "out": n if say[q, n] is None else "The source does not say."}
    rt = SimpleNamespace(answer_one=one, selector=SimpleNamespace(plan=lambda q: [(q, "b"), (q, "a")]))
    assert runtime.Runtime.answer(rt, "q")["out"] == "a"
    assert runtime.Runtime.answer(rt, "r")["out"] == "The source does not say."


def test_questions_in_a_row_are_routed_one_by_one():
    s = selector.Selector()
    for n, w in (("one", "Zorblat"), ("two", "Quimbly")):
        s.add(n, {"strong": [w], "weak": [], "namespace": [], "ambiguous": [], "coef": None})
    assert s.plan("How heavy is Zorblat? Why? Who owns Quimbly?") == [("How heavy is Zorblat? Why?", "one"), ("Who owns Quimbly?", "two")]
    assert s.plan("How heavy is Zorblat? How old is Zorblat?") == [("How heavy is Zorblat? How old is Zorblat?", "one")]


def test_router_lets_the_detector_read_before_a_pick_counts():
    from types import SimpleNamespace
    import numpy as np
    e = WordEmbedder()
    make = lambda *s, lang="en": {"manifest": {"language": lang}, "docs": {"mode": "compiled", "statements": list(s)}, "index": runtime.SemanticIndex(e, list(s))}
    skills = {"pump": make("The pump runs at 40 bar."), "valve": make("The valve of the pump is red."), "tax": make("Pay before May."), "rules": {"docs": {}, "index": None}}
    holds, small = {("pump", "What bar does the pump run at?")}, [False, False]
    rt = SimpleNamespace(skills=skills, selector=SimpleNamespace(embedder=lambda: e), accepted=None, _denied=lambda q, n: (n, q) not in holds, everyday=lambda x: small[0], visitor=lambda x, near: small[1], detector=SimpleNamespace(last=-1.0))
    route = lambda q, picks: runtime.Runtime._holder(rt, q, picks)
    assert route("What bar does the pump run at?", ["valve"]) == ["pump"] and rt.accepted == ("pump", "What bar does the pump run at?")  # a wrong pick is corrected
    assert route("What does the pump cost?", ["tax", "pump"]) == ["pump"]  # nobody holds it: one denial by the nearest pick, not the bare model
    assert route("Hello there", []) == []  # everyday question: the bare model
    assert route("What bar does the pump run at?", ["rules", "valve"]) == ["rules", "pump"]  # skills without a compiled document are not touched
    small[0] = True  # the shared filter reads the question as everyday
    assert route("What does the pump cost?", ["tax", "pump"]) == [] and route("What bar does the pump run at?", ["rules"]) == ["rules"]  # no fallback, and an unsure yes is not enough
    rt.detector.last = -4.0
    assert route("What bar does the pump run at?", []) == ["pump"]
    small[1] = True  # a visitor's question: the nearest document takes it although no selector picked it and the everyday filter objects
    assert route("How many bar at night?", []) == ["pump"]
    skills["bomba"] = make("A bomba opera a 40 bar at night, how many.", lang="pt")  # nearest by words, but in the other language
    assert route("How many bar at night?", []) == ["pump"]
    assert route("Quantos bar para a bomba?", []) == ["bomba"]
    del skills["pump"], skills["valve"], skills["tax"]
    assert route("How many bar at night?", []) == ["bomba"]  # a preference, not a wall


def test_question_language():
    f = selector.question_language
    assert [f(q) for q in ("Do you take credit cards?", "Aceita cartão?", "Quanto custa a revisão?", "Is it open on Sunday?", "Fazem entrega?")] == ["en", "pt", "pt", "en", None]


def test_command_line_mistakes_get_one_line(tmp_path):
    import subprocess
    (tmp_path / "bad.nskill").write_text("not a package")
    for args, want in ((["compile", "nope.txt", "x.nskill", "--name", "x"], "file not found: nope.txt"), (["ask", "nope.nskill", "-q", "hi"], "file not found: nope.nskill"), (["ask", str(tmp_path / "bad.nskill"), "-q", "hi"], "not a zip file")):
        p = subprocess.run([sys.executable, "-m", "nskills", *args], cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 1 and want in p.stderr and "Traceback" not in p.stderr, p.stderr


def test_a_visitors_question_reaches_the_only_shop_and_others_do_not():
    """The reported fault: with the bike shop installed and not named, "Does the shop take credit cards?" went to the bare model. The detector counts as refusing here."""
    if not os.path.isdir(selector.EMBEDDERS["multilingual-e5-small"]["path"]):
        pytest.skip("the search model is not on this disk")
    from types import SimpleNamespace
    e = selector.Embedder()
    _, paras, _ = source.read(open(os.path.join(ROOT, "examples", "bike-shop.txt"), encoding="utf-8").read())
    shop = {"manifest": {"language": "en"}, "docs": {"mode": "compiled"}, "index": runtime.SemanticIndex(e, [s for p in paras for s in p])}
    rt = SimpleNamespace(skills={"shop": shop}, selector=SimpleNamespace(embedder=lambda: e), accepted=None, _denied=lambda q, n: True, everyday=selector.everyday_filter(), visitor=selector.visitor_reader(), detector=SimpleNamespace(last=9.0))
    route = lambda q: runtime.Runtime._holder(rt, q, [])
    for q in ("Does the shop take credit cards?", "Does the shop sell new bikes?", "Who owns the shop?"):
        assert route(q) == ["shop"], q
    for q in ("What is the capital of France?", "Tell me a joke about cows.", "How many minutes are in an hour?", "Quanto é 7 vezes 8?", "Which command line option sets the cache folder?", "How do I revoke a GnuPG key?"):
        assert route(q) == [], q


def test_everyday_filter_knows_both_languages():
    if not os.path.isdir(selector.EMBEDDERS["multilingual-e5-small"]["path"]):
        pytest.skip("the search model is not on this disk")
    f, e = selector.everyday_filter(), selector.Embedder()
    assert all(f(x) for x in e(["What is the capital of Chile?", "Como faço um bolo de laranja?", "Tell me a joke about cows."]))
    assert not any(f(x) for x in e(["Which command line option sets the cache folder?", "Qual opção define a pasta do cache no arquivo de configuração?"]))


def test_table_columns_without_values_are_kept():
    txt = "# T\n\n| Month | Plan | Actual |\n|---|---|---|\n| Jan | 5 | |\n| Feb | 6 | |\n"
    title, paras, heads = source.read(txt)
    got = [s for p in paras for s in p]
    assert any("Month: Jan; Plan: 5" in s for s in got) and any("Actual" in s for s in got)
    assert not source.missing(txt, title, paras, heads)


def test_detector_leaves_the_base_alone(tmp_path, tok):
    from nskills import detector
    from safetensors.torch import save_file
    m = tiny(vocab=len(tok), dtype=torch.float32)
    torch.manual_seed(0)
    n, w = "model.layers.0.self_attn.q_proj", m.model.layers[0].self_attn.q_proj.weight
    a, b, head = torch.randn(2, 2, w.shape[1]), torch.randn(2, w.shape[0], 2), torch.randn(2, m.config.hidden_size)  # two readings
    save_file({n + ".A": a, n + ".B": b, "head": head}, str(tmp_path / "detector.safetensors"))
    (tmp_path / "detector.json").write_text(json.dumps({"base": "x@y", "top": 1, "scale": 0.5, "bias": [0.25, 0.5]}))
    assert detector.load(m, tok, ("other", "y"), str(tmp_path)) is None
    before, ids = {k: v.clone() for k, v in m.state_dict().items()}, tok(" the end of it", return_tensors="pt")["input_ids"]
    plain = m(input_ids=ids).logits
    d = detector.load(m, tok, ("x", "y"), str(tmp_path))
    verdict = d("doc", "Some text of a document.", ids)
    assert same(m, before) and torch.equal(plain, m(input_ids=ids).logits) and len(d.states.kept["doc"][2]) == 1
    with torch.no_grad():  # the same as writing the change into the weights and reading the state after layer 1
        full, clean, score = tok("Some text of a document.", return_tensors="pt", add_special_tokens=False)["input_ids"], w.clone(), 0.75
        for i in range(2):
            w.copy_(clean + 0.5 * b[i] @ a[i])
            score += float(m.model(input_ids=torch.cat([full, ids], 1), output_hidden_states=True).hidden_states[1][0, -1] @ head[i])
    assert abs(score - d.last) < 1e-3 and verdict == (d.last > 0)
