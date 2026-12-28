"""Acceptance checks for one package, run on the real base model. Writes <package>.validation.json next to it (the package itself is never modified).
usage: python -m nskills validate SKILL.nskill"""
import hashlib, json, math, os, shutil, statistics as st, tempfile, time, zipfile
import torch
from nskills import compiler, nformat, runtime


def weights_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def plausible(right, n, rate=.8):
    """False when a skill that gets `rate` right would do this badly less than 1 time in 20. A plain "at least 80 %" refused 24 of 60 packages that did no worse
    than the others on questions written by people; this one refuses 6 of them, and every package tried whose text was swapped or half missing."""
    return sum(math.comb(n, k) * rate**k * (1 - rate) ** (n - k) for k in range(right + 1)) >= .05


def refused(rt, path):
    try:
        rt.install(path)
    except runtime.Incompatible:
        return True
    return False


def validate(path, rt=None, base="qwen3b", cycles=20):
    """Works on a private copy, so that the file that was checked is the file that is measured."""
    with tempfile.TemporaryDirectory() as d:
        own = shutil.copy(path, os.path.join(d, os.path.basename(path)))
        rep = _validate(own, rt, base, cycles)
    json.dump(rep, open(path + ".validation.json", "w", encoding="utf-8"), indent=1)
    return rep


def _validate(path, rt, base, cycles):
    rep = {"skill": os.path.basename(path), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "size_bytes": os.path.getsize(path), "problems": nformat.verify(path)}
    if rep["problems"]:  # nothing in it can be relied on, not even for the checks below
        return dict(rep, gates={"intact": False}, **{"pass": False})
    rt = rt or runtime.Runtime(base)
    rt.deactivate()
    before, tmp = weights_hash(rt.model), path + ".check"
    # a damaged byte and a skill made for another base must both be refused
    shutil.copy(path, tmp)
    with zipfile.ZipFile(path) as z:
        info = max(z.infolist(), key=lambda i: i.file_size)
    with open(tmp, "r+b") as f:
        f.seek(info.header_offset + info.file_size // 2)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))
    rep["damage_refused"] = refused(rt, tmp)
    m = nformat.read_manifest(path)
    if weights := any(k.startswith("adapter/") for k in m["files"]):  # a package without weights may run on any base
        nformat.pack(tmp, dict(m, base_model=dict(m["base_model"], id="another/model")), nformat.read_files(path))
        rep["other_base_refused"] = refused(rt, tmp)
    os.remove(tmp)
    name = rt.install(path)
    kept = nformat.read_files(path, "context/source.json")
    if kept:  # exact knowledge: the package holds the source word for word, and every word of it is in some statement
        txt = json.loads(kept["context/source.json"])["text"]
        rep["source"] = {"sha_ok": hashlib.sha256(txt.encode()).hexdigest() == m["source"]["sha256"], "words_lost": m["source"]["words_lost"], "statements": m["source"]["n_statements"], "practised": m["source"]["n_practised"]}
    cuda = rt.device.type == "cuda"
    times, mem = [], []
    for _ in range(cycles):
        times.append(rt.activate(name))
        rt.deactivate()
        mem.append(torch.cuda.memory_allocated() / 2**20 if cuda else 0)
    rep["cycles"], rep["memory_growth_mib"] = cycles, round(mem[-1] - mem[0], 2) if cuda else None  # None: not measured on CPU
    rep["activate_s_median"] = round(st.median(times), 3)
    rep["base_restored_bit_for_bit"] = weights_hash(rt.model) == before
    neg = json.load(open(os.path.join(os.path.dirname(__file__), "negatives.json"), encoding="utf-8"))["dev"]
    rep["false_activation"] = {"n": len(neg), "rate": sum(name in rt.selector(q) for q in neg) / len(neg)}  # these set the thresholds, so this only catches a broken selector
    files = nformat.read_files(path, "validation/")
    if files:
        hold = json.loads(files["validation/selfcheck.json"])
        ok, planes, replies = {"answerable": [], "unanswerable": []}, [], []
        for x in hold:
            r = rt.answer_one(x["q"], name)
            planes.append(r["plane"])
            o = r["out"].split("Answer:")[-1].strip()
            says_no = compiler.agree(o, compiler.UNKNOWN[m["language"]].split(":")[1])
            if rt.skills[name]["docs"].get("mode") == "compiled":  # full sentences there, a short answer otherwise
                says_no = r.get("why") is not None or says_no
                rt.deactivate()  # the judge is the untouched base
                good = lambda: compiler.holds(x["a"], o, x["q"]) or compiler.judged_right(rt.tok, rt.model, x["q"], x["a"], o)
            else:
                good = lambda: compiler.agree(o, x["a"])
            ok["unanswerable" if x["a"] is None else "answerable"].append(says_no if x["a"] is None else (not says_no and good()))
            replies.append({"q": x["q"], "a": x["a"], "out": o[:300], "denied": says_no, "right": ok["unanswerable" if x["a"] is None else "answerable"][-1]})
        rep["selfcheck"] = {k: {"n": len(v), "accuracy": sum(v) / len(v)} for k, v in ok.items() if v}
        rep["selfcheck_replies"] = replies  # so that a failed package shows why: a wrong reply, or a denial of something the source does say
        rep["false_denials"] = sum(x["denied"] for x in replies if x["a"] is not None) / max(1, len(ok["answerable"]))
        rep["selfcheck_planes"] = {p: planes.count(p) for p in sorted(set(planes))}  # how much of the score the adapter itself earned
        rep["selected_on_selfcheck"] = sum(name in rt.selector(x["q"]) for x in hold if x["a"] is not None) / max(1, len(ok["answerable"]))
    if cuda:
        rep["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    rt.deactivate()
    rep["gates"] = {"intact": not rep["problems"], "damage_refused": rep["damage_refused"], "base_restored": rep["base_restored_bit_for_bit"] and weights_hash(rt.model) == before,
                    "false_activation_le_5pct": rep["false_activation"]["rate"] <= .05}
    if weights:
        rep["gates"]["other_base_refused"] = rep["other_base_refused"]
    if cuda:
        rep["gates"]["memory_growth_le_32mib"] = rep["memory_growth_mib"] <= 32
    if "source" in rep:
        rep["gates"]["source_exact"] = rep["source"]["sha_ok"] and not rep["source"]["words_lost"]
    if "selfcheck" in rep:
        rep["gates"]["answers"] = bool(ok["answerable"]) and plausible(sum(ok["answerable"]), len(ok["answerable"]))
        rep["gates"]["declines"] = plausible(sum(ok["unanswerable"]), len(ok["unanswerable"]))
        rep["selfcheck_conclusive"] = len(ok["answerable"]) >= 12  # with fewer questions a text with half of it missing can pass
    rep["pass"] = all(rep["gates"].values())
    return rep
