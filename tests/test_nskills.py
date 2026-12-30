"""CPU tests of the nskills package on a tiny random Qwen2 (no GPU, no LLM download). Run: python -m pytest tests -q"""
import json, os, sys, zipfile
import numpy as np, pytest, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf"))
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ROOT)
from nskills import compiler, context, coverage, decode, limits, nformat, runtime, selector, source, validator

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
        "context/docs.json": json.dumps({"statements": [f"{words[0]} is one.", "b"], "rules": [], "demos": ""}).encode(), "context/coverage.json": b'{"practice": [9, 9]}',
        "precise/rules.json": json.dumps([{"id": "r", "all": [words[0].lower()], "any": ["color"], "none": ["`"], "answer": "blue"}]).encode(),
        "selector/selector.json": json.dumps(sel).encode()})
    return pm.eval()


@pytest.fixture()
def two(tmp_path, tok):
    model = tiny(vocab=len(tok), dtype=torch.bfloat16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rt = runtime.Runtime("tiny", tok=tok, model=model)
    refs = {}
    for name, seed, w in (("one", 1, ["Zorblat"]), ("two", 2, ["Quimbly"])):
        refs[name] = make_skill(str(tmp_path / f"{name}.nskill"), model, tmp_path, name, seed, w)
        rt.install(str(tmp_path / f"{name}.nskill"))
    return rt, before, refs, tmp_path


def same(model, before):
    return all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_activation_equals_peft_and_never_writes_a_weight(two):
    rt, before, refs, _ = two
    ids = torch.arange(5, 25)[None]
    look = lambda m: m(input_ids=ids).logits.float()
    plain = look(rt.model)
    for _ in range(3):
        for n in ("one", "two"):
            rt.activate(n)
            assert torch.allclose(look(rt.model), look(refs[n]), atol=.2) and not torch.allclose(look(rt.model), plain, atol=.2)
            assert same(rt.model, before)
        rt.deactivate()
        assert torch.equal(look(rt.model), plain) and not rt.shared.hooks


def test_a_failure_leaves_no_adapter_behind_and_a_refused_package_changes_nothing(two, monkeypatch):
    rt, before, _, tmp = two
    look = lambda: rt.model(input_ids=torch.arange(5, 25)[None]).logits
    plain, real = look(), rt.model.get_submodule
    calls = []
    monkeypatch.setattr(rt.model, "get_submodule", lambda n: real(n) if calls.append(n) or len(calls) < 3 else 1 / 0)
    with pytest.raises(ZeroDivisionError):
        rt.activate("one")
    monkeypatch.undo()
    assert rt.shared.hooks
    rt.deactivate()
    assert torch.equal(look(), plain)
    # same name, broken contents: the installed skill stays as it was
    old, p = rt.skills["one"], str(tmp / "one.nskill")
    files = nformat.read_files(p)
    for bad in ({"adapter/adapter_model.safetensors": b"x" * 40}, {"adapter/adapter_config.json": b'{"peft_type": "LORA", "use_dora": true}'}, {"adapter/adapter_config.json": b"{}"}, {"selector/selector.json": b"{}"}):
        q = str(tmp / "bad.nskill")
        nformat.pack(q, nformat.read_manifest(p), {**files, **bad})
        with pytest.raises(runtime.Incompatible):
            rt.install(q)
        assert rt.skills["one"] is old and rt.selector("What is Zorblat?") == ["one"], list(bad)


def test_questions_from_several_threads_get_the_answers_they_get_alone(two):
    from concurrent.futures import ThreadPoolExecutor
    rt, _, _, _ = two
    qs = ["What is Zorblat?", "How old is Quimbly?", "What is the capital of France?"] * 4
    alone = [rt.answer(q, max_new=3)["out"] for q in qs]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda q: rt.answer(q, max_new=3)["out"], qs)) == alone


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
    assert (ask("What is Zorblat.spin(3)?")["plane"], rt.active) == ("hybrid", "one")
    r = ask("What is Zorblat.fold(3)?")
    assert (r["plane"], r["why"], r["skill"]) == ("context", "name", "one") and same(rt.model, before)
    assert ask("What is Zorblat.spin(Zorblat.fold(3))?")["plane"] == "context" and ask("What is Zorblat.warp(3)?")["why"] == "unknown name"
    p = coverage.read(rt.tok, rt.model, "x", lines)
    assert p.shape == (2,) and abs(p.sum() - 1) < 1e-3
    for prob, plane in (([.9, .1], "hybrid"), ([.2, .8], "context")):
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
    assert s.plan("O que é Alphax e quanto vale Betax?") == [("O que é Alphax?", "a"), ("quanto vale Betax?", "b")]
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
    rt = runtime.Runtime("qwen", tok=tok, model=model, embed=WordEmbedder())
    rep = validator.validate(out, rt, cycles=2)
    g = rep["gates"]
    assert g["source_exact"] and g["intact"] and g["damage_refused"] and g["other_base_refused"] and g["base_restored"] and same(model, before)
    assert not g["answers"] and not rep["pass"]  # a random model knows nothing, and the validator says so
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
    rt = runtime.Runtime("qwen", tok=tok, model=model, embed=WordEmbedder())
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
    assert runtime.Runtime._answer(rt, "q", True, 9, None)["out"] == "a"
    assert runtime.Runtime._answer(rt, "r", True, 9, None)["out"] == "The source does not say."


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
    make = lambda *s, lang="en": {"manifest": {"language": lang}, "docs": {"mode": "compiled", "text": " ".join(s)}, "index": runtime.SemanticIndex(e, list(s))}
    skills = {"pump": make("The pump runs at 40 bar."), "valve": make("The valve of the pump is red."), "tax": make("Pay before May."), "rules": {"docs": {}, "index": None}}
    holds, asked = {("pump", "What bar does the pump run at?")}, [1.0]
    rt = SimpleNamespace(skills=skills, selector=SimpleNamespace(embedder=lambda: e), accepted={}, _denied=lambda q, n: (n, q) not in holds, asked=lambda x, near, word, any_word: asked[0], about=None, detector=SimpleNamespace(last=-1.0))
    def route(q, picks):
        rt.accepted = {}
        return runtime.Runtime._holder(rt, q, picks)
    assert route("What bar does the pump run at?", ["valve"]) == ["pump"] and list(rt.accepted) == [("pump", "What bar does the pump run at?")]  # a wrong pick is corrected
    assert route("What does the pump cost?", ["tax", "pump"]) == ["valve"]  # nobody holds it: one denial by the nearest, not the bare model
    assert route("What bar does the pump run at?", ["rules", "valve"]) == ["rules", "pump"]  # skills without a compiled document are not touched
    asked[0] = -1.0  # the reader takes the question for small talk or general knowledge: only a sure detector wakes a skill, a pick or a shared word does not
    assert route("What does the pump cost?", ["tax", "pump"]) == []
    assert route("What bar does the pump run at?", ["pump"]) == []
    assert route("What does the pump run on?", ["rules"]) == ["rules"] and not rt.accepted
    rt.detector.last = -4.0
    assert route("What bar does the pump run at?", []) == ["pump"]
    asked[0] = 1.0  # a visitor's question: the nearest document takes it although no selector picked it
    assert route("How many bar at night?", []) == ["pump"]
    asked[0], rt.about, rt.detector.last, seen = -3.0, {"low": -8.0}, -1.0, []  # everyday on its own; the text in view decides
    rt._about = lambda q, n: seen.append(n) or (4.0 if n == "pump" else -4.0)
    assert route("How many bar at night?", []) == ["pump"] and seen == ["pump"]
    assert route("What must be paid before May?", []) == [] and seen == ["pump", "tax"]
    asked[0] = -9.0  # so far below that the text is not read
    assert route("How many bar at night?", []) == [] and len(seen) == 2
    asked[0], rt.about = 1.0, None
    skills["bomba"] = make("A bomba opera a 40 bar at night, how many.", lang="pt")  # nearest by words, but in the other language
    assert route("How many bar at night?", []) == ["pump"]
    assert route("Quantos bar para a bomba?", []) == ["bomba"]
    del skills["pump"], skills["valve"], skills["tax"]
    assert route("How many bar at night?", []) == ["bomba"]  # a preference, not a wall


def test_every_shop_that_holds_the_answer_gives_it():
    from types import SimpleNamespace
    e = WordEmbedder()
    make = lambda t, lang="en": {"manifest": {"language": lang}, "docs": {"mode": "compiled", "text": t}, "index": runtime.SemanticIndex(e, [t])}
    skills = {"barber": make("A cut takes 40 minutes."), "pets": make("A bath takes two hours."), "tax": make("Pay before May."), "pt": make("It takes um dia.", "pt")}
    rt = SimpleNamespace(skills=skills, selector=SimpleNamespace(embedder=lambda: e), accepted={}, _denied=lambda q, n: n == "tax", asked=lambda *_: 1.0, about=None, detector=SimpleNamespace(last=-5.0))
    assert set(runtime.Runtime._holder(rt, "How long does it take?", [])) == {"barber", "pets"}  # not the one that holds nothing, nor the one in another language
    rt = SimpleNamespace(accepted={}, selector=SimpleNamespace(), answer_one=lambda q, n, *_: {"q": q, "skill": n, "why": None, "out": n.upper()})
    rt.selector.plan = lambda q: rt.accepted.update({("barber", q): -1, ("pets", q): -1}) or [(q, "barber")]
    assert runtime.Runtime._answer(rt, "How long does it take?", True, 9, None)["out"] == "barber: BARBER\npets: PETS"
    assert runtime.Runtime._answer(rt, "How long does it take?", True, 9, "pets")["out"] == "PETS"


def test_shares_word():
    boats = ["Lake hire", "Rowing boats cost 12 euros an hour."]
    assert selector.shares_word("How deep is the lake?", boats) and selector.shares_word("Can six people share a rowing boat?", boats)
    assert not selector.shares_word("How long does it take to boil an egg?", boats) and not selector.shares_word("What does it cost?", boats)


def test_language_of_a_short_text():
    assert compiler.language("Ateliê da Rosa. A barra custa 20 reais e a entrega é às 17h. Quem paga antes tem desconto.") == "pt"
    assert compiler.language("The shop opens at 9 am. A repair takes 3 days.") == "en"


def test_limits_reads_and_compares_values():
    v = lambda q: (limits.value(q) or (None, None))[:2]
    assert [v(q) for q in ("Is it open at 7 pm?", "Abre às 20h30?", "Can I come at noon?", "Can a 12 year old go in?", "Posso trocar depois de 2 semanas?", "Can I get it tomorrow?")] == [("clock", 19), ("clock", 20.5), ("clock", 12), ("time", 12 * 8760), ("time", 336), ("time", 24)]
    assert [v(q)[0] for q in ("How much are 3 tickets?", "Is it open on Sunday?", "Quanto custa?", "Is it open from 7 pm to 9 pm?", "Can I bring one cake?")] == [None] * 5
    c = lambda q, r, l="en": limits.compare(q, r, l)
    shop = "The shop is open from Tuesday to Saturday, from 9 am to 6 pm. On Thursdays it stays open until 8 pm."
    assert [c(f"Is it open on {t}?", shop)[1] for t in ("Thursday at 7 pm", "Friday at 7 pm", "Friday at 5 pm", "Monday at 10 am", "Thursday at 9 pm")] == [True, False, True, False, False]
    loja = "A loja abre de terça a sábado, das 9h às 18h. Na quinta fecha às 20h."
    assert [c(f"Está aberta {t}?", loja, "pt")[1] for t in ("na quinta às 19h", "na sexta às 19h", "na segunda às 10h")] == [True, False, False]
    assert [c(f"Is the office open on {d} at 11 am?", "The office is open on weekdays from 9 am to 5 pm.")[1] for d in ("Friday", "Saturday")] == [True, False]
    hours = ["We are open from Monday to Saturday, 10 am to 7 pm.", "On Saturdays we close at 4 pm."]
    assert [limits.reply(f"Are you open on Saturday at {h}?", hours[1], hours, None, None, "en")[:2] for h in ("2 pm", "5 pm", "9 am")] == ["Ye", "No", "No"]
    assert [c(f"Tem aula na {d} às 19h30?", "As aulas são na terça e na quinta, das 19h às 20h30.", "pt")[1] for d in ("terça", "quarta")] == [True, False]
    assert [c(f"Está aberta na {d} às 10h?", "A padaria fecha às 20h e não abre na segunda-feira.", "pt")[1] for d in ("segunda", "terça")] == [False, True]
    # one bound, worded in the text: the code decides; turned around by the question or not worded: the model does
    for q, rule, l, yes in (("Can I cancel 8 days before?", "You can cancel up to 5 days before the course.", "en", True), ("Can I cancel 2 days before?", "You can cancel up to 5 days before the course.", "en", False),
                            ("Can an 18 year old drive?", "Drivers must be at least 16 years old.", "en", True), ("Is it valid after 30 months?", "Vouchers are valid for 24 months.", "en", False),
                            ("Posso trancar por 5 meses?", "Pode trancar por até 3 meses.", "pt", False), ("Posso entrar às 16h?", "A última entrada é às 15h.", "pt", False),
                            ("Can a 16 year old train without a coach?", "Children under 14 may only train with a coach.", "en", None), ("Do I have to pay for 3 bags?", "You can bring up to 2 bags.", "en", None)):
        assert c(q, rule, l)[1] is yes, q
    for q, rule in (("Can I get a 10 percent discount?", "You get a 10 percent discount up to 5 days before."), ("Do 5 ladders get a discount?", "The deposit is 40% of the price.")):
        assert limits.reply(q, rule, ["You can cancel for free up to 5 days before.", "The deposit is 40% of the price."], None, None, "en") is None
    pap = ["Abrimos de segunda a sábado, das 8h às 18h.", "No sábado fechamos às 13h."]
    assert [limits.reply(f"Está aberta {d} às {h}h?", pap[0], pap, None, None, "pt")[:3] for d, h in (("no sábado", 11), ("no sábado", 15), ("na sexta", 15))] == ["Sim", "Não", "Sim"]
    sab = ["O ateliê abre de segunda a sexta, das 8h às 17h.", "No sábado fecha às 12h."]
    assert [limits.reply(f"Está aberto no sábado às {h}h?", sab[0], sab, None, None, "pt")[:3] for h in (11, 14)] == ["Sim", "Não"]
    # the model may copy only the sentence of that day: the opening hour then comes from the statement before it
    assert limits.reply("Is it open on Thursday at 7 pm?", "On Thursdays it stays open until 8 pm.", shop.replace(". On", ".|On").split("|"), None, None, "en") == 'Yes. The text says: "On Thursdays it stays open until 8 pm."'
    assert c("Do quiet hours apply at 6 am?", "Quiet hours are from 10 pm to 7 am.") == ("06:00 is inside 22:00 to 07:00.", True)
    assert [c(q, "Laptops are not allowed between noon and 2 pm.")[1] for q in ("Can I use my laptop at 1 pm?", "Can I use my laptop at 3 pm?")] == [False, True]
    assert c("Can a 16 year old go in?", "Children under 14 may only go in with a parent.") == ("16 years is more than 14 years.", None)
    assert c("Is it covered after 90 days?", "All work has a 60-day warranty.") == ("90 days is more than 60 days.", False)
    assert c("Is it covered after 90 days?", "Repairs and returns: 60 days.") == ("90 days is more than 60 days.", None)
    assert c("Can I bring 12 people?", "A ticket costs 9 dollars.")[0] == ""  # nothing to compare with
    assert limits.source("The shop closes at 6 pm.", ["Bikes cost 9 dollars.", "The shop closes at 6 pm on Mondays."]) == "The shop closes at 6 pm on Mondays."
    assert limits.source("Dragons sleep at noon.", ["Bikes cost 9 dollars."]) is None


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
    shop = {"manifest": {"language": "en"}, "docs": {"mode": "compiled", "text": " ".join(s for p in paras for s in p)}, "index": runtime.SemanticIndex(e, [s for p in paras for s in p])}
    rt = SimpleNamespace(skills={"shop": shop}, selector=SimpleNamespace(embedder=lambda: e), accepted={}, _denied=lambda q, n: True, asked=selector.asked_reader(), about=None, detector=SimpleNamespace(last=9.0))
    route = lambda q: runtime.Runtime._holder(rt, q, [])
    for q in ("Does the shop take credit cards?", "Does the shop sell new bikes?", "Who owns the shop?"):
        assert route(q) == ["shop"], q
    for q in ("What is the capital of France?", "Tell me a joke about cows.", "How many minutes are in an hour?", "Quanto é 7 vezes 8?", "Which command line option sets the cache folder?", "How do I revoke a GnuPG key?"):
        assert route(q) == [], q


def test_the_question_reader_knows_both_languages():
    if not os.path.isdir(selector.EMBEDDERS["multilingual-e5-small"]["path"]):
        pytest.skip("the search model is not on this disk")
    f, e = selector.asked_reader(), selector.Embedder()
    assert all(f(x, .84, False, False) < 0 for x in e(["What is the capital of Chile?", "Como faço um bolo de laranja?", "Tell me a joke about cows."]))
    assert all(f(x, .86, False, False) >= 0 for x in e(["Do you take cards?", "Vocês aceitam cartão?", "How late are you open on Sundays?", "Até que horas abre no domingo?"]))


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
    verdict = d("doc", "Some text of a document.", " the end of it")
    assert same(m, before) and torch.equal(plain, m(input_ids=ids).logits) and len(d.states.kept["doc"][2]) == 1
    with torch.no_grad():  # the same as writing the change into the weights and reading the state after layer 1
        full, clean, score = tok("Some text of a document.", return_tensors="pt", add_special_tokens=False)["input_ids"], w.clone(), 0.75
        for i in range(2):
            w.copy_(clean + 0.5 * b[i] @ a[i])
            score += float(m.model(input_ids=torch.cat([full, ids], 1), output_hidden_states=True).hidden_states[1][0, -1] @ head[i])
    assert abs(score - d.last) < 1e-3 and verdict == (d.last > 0)


def test_banned_tokens_are_never_written(tok):
    model = tiny(vocab=len(tok))
    ids = torch.arange(5, 25)[None]
    free, _ = decode.generate(model, ids, [-5], 8)
    out, _ = decode.generate(model, ids, [-5], 8, ban=torch.tensor(sorted(set(free))))
    assert len(out) == 8 and not set(out) & set(free)
    rt = runtime.Runtime("tiny", tok=tok, model=model)
    ban = set(rt._foreign().tolist())
    enc = lambda t: set(tok(t, add_special_tokens=False)["input_ids"])
    assert enc("们的书籍") <= ban and not enc("Vocês entregam só no centro, às 13h: não custa R$ 5!") & ban


def test_validator_tells_bad_luck_from_a_bad_package():
    ok = validator.plausible
    assert ok(16, 20) and ok(13, 20) and not ok(12, 20) and not ok(0, 2)
    assert ok(0, 0)  # nothing was asked, so nothing speaks against it


@pytest.mark.parametrize("q,rule,lang,yes", [
    ("Is the coffee maker still under warranty after 24 months?", "The warranty is 18 months and does not cover the jug.", "en", False),
    ("Is the kettle still under guarantee after 10 months?", "It has a 12-month guarantee.", "en", True),
    ("A cafeteira ainda está na garantia depois de 24 meses?", "A garantia é de 18 meses e não cobre a jarra.", "pt", False),
    ("Can I move my ticket after 80 days?", "Tickets are not refunded, but they can be moved to another night within 60 days.", "en", False),
    ("A piscina está aberta no sábado às 20h?", "A piscina funciona das 7h às 21h, menos na segunda, quando fecha para limpeza.", "pt", True),
    ("May a 9 year old paddle?", "Children under 7 may not paddle, not even in a double kayak.", "en", True),
    ("May a 5 year old paddle?", "Children under 7 may not paddle, not even in a double kayak.", "en", False),
    ("Uma mulher pode doar 70 dias depois da última doação?", "Mulheres podem doar a cada 90 dias, até 3 vezes por ano.", "pt", False),
    ("Quem fez tatuagem há 5 meses pode doar?", "Quem fez tatuagem espera 12 meses.", "pt", False),
    ("Can I give blood again after 70 days?", "Men can give blood every 60 days.", "en", True),
    ("A piscina está aberta na segunda às 10h?", "A piscina funciona das 7h às 21h, menos na segunda, quando fecha para limpeza.", "pt", False)])
def test_a_not_beside_another_fact_does_not_hide_the_limit(q, rule, lang, yes):
    assert limits.compare(q, rule, lang)[1] is yes


def test_a_not_beside_the_number_is_left_to_the_model():
    assert limits.compare("Can I bring a bag of 10 kg?", "Bags may not weigh up to 12 kg.", "en")[1] is None


def test_a_rule_about_company_is_not_a_rule_about_age():
    assert limits.compare("Can a 5 year old swim?", "Children under 7 may not swim without an adult.", "en")[1] is None


def test_a_text_with_too_few_questions_is_asked_again(monkeypatch):
    """The first pass over a short text can keep fewer than ten questions; the compiler must not give up on it."""
    calls, n = [], iter(range(10**6))
    def generate(tok, model, users, max_new, sample, *a):
        if max_new == 420:
            calls.append(len(users))
            return [f"Q: What is the price of item {next(n)}? | A: 5 dollars" if i == 0 else "" for i in range(len(users))]
        return ["5 dollars" if max_new == 40 else "" for _ in users]
    monkeypatch.setattr(compiler, "_generate", generate)
    monkeypatch.setattr(compiler, "FEW", 2)
    _, counts = compiler.synthesize(None, None, "Shop", [["An item costs 5 dollars."]], "en", None, rounds=1, fill=False)
    assert counts["kept"] == len(calls) == 2


def test_opening_hours_are_compared_even_when_the_detector_doubts():
    assert all(map(limits.opening, ("Vocês estão abertos na quarta às 22h?", "Is the office open at 11 am?", "A arena funciona às 8h?")))
    assert not any(map(limits.opening, ("When are you open?", "Is the shop open on Monday?", "Can I open the box after 10 days?")))
    reply = lambda q, rule, by_code: limits.reply(q, rule, [rule], None, None, "pt", by_code=by_code)
    assert reply("Vocês estão abertos na quarta às 22h?", "Funcionamos todos os dias, das 7h às 21h.", True).startswith("Não.")
    assert reply("Vocês estão abertos na quarta às 20h30?", "Funcionamos todos os dias, das 7h às 21h.", True).startswith("Sim.")
    assert reply("Vocês estão abertos às 22h?", "O alarme toca às 23h.", True) is None  # nothing the code can decide: denied, not guessed
