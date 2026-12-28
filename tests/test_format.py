"""The .nskill container against damaged, oversized and hostile files. No model needed."""
import io, json, os, random, zipfile
import pytest
from nskills import nformat
MAN = {"name": "demo", "version": "1.0", "language": "en", "base_model": {"id": "m", "revision": None}, "system_prompt": "s"}
DOCS = {"mode": "compiled", "title": "t", "statements": ["a b.", "c d."], "passages": [2], "text": "a b. c d.", "tokens": 6, "retrieval": "semantic"}


def packed(tmp_path, docs=DOCS, name="a.nskill"):
    p = str(tmp_path / name)
    nformat.pack(p, MAN, {"context/docs.json": json.dumps(docs).encode(), "context/drafts.json": b'["a b."]'})
    return p


def write(path, manifest, files, method=zipfile.ZIP_STORED):
    with zipfile.ZipFile(path, "w", method) as z:
        z.writestr("manifest.json", manifest if isinstance(manifest, (str, bytes)) else json.dumps(manifest))
        for k, v in files.items():
            z.writestr(k, v)
    return path


def honest(files, **over):
    """A manifest whose hashes and digest are all correct: only the contents are hostile."""
    m = dict(MAN, format_version=2, files={k: {"sha256": nformat.sha(v), "bytes": len(v)} for k, v in files.items()}, **over)
    return dict(m, digest=nformat._digest(m))


def test_limits(tmp_path, monkeypatch):
    p, q = packed(tmp_path), str(tmp_path / "q.nskill")
    many = {f"x/{i}.json": b"{}" for i in range(nformat.MAX_FILES + 1)}
    assert "more than" in nformat.verify(write(q, honest(many), many))[0]
    assert nformat.verify(write(q, "[" * 100000, {}))[0].startswith("unreadable")  # nesting
    monkeypatch.setattr(nformat, "MAX_JSON", 10)
    assert nformat.verify(p) == ["a file is too large"]
    monkeypatch.setattr(nformat, "MAX_BYTES", 100)
    assert "larger than" in nformat.verify(p)[0]


@pytest.mark.parametrize("bad", ["../a.json", "/a.json", "C:/a.json", "a\\b.json", "a/../b.json", "a.py", "a.JSON", "a.json/", "con:x.json", "a//b.json"])
def test_hostile_paths(tmp_path, bad):
    f = {bad: b"{}"}
    assert nformat.verify(write(str(tmp_path / "q.nskill"), honest(f), f))


@pytest.mark.parametrize("change", [{"statements": "a"}, {"statements": [1, 2]}, {"statements": []}, {"passages": [3]}, {"passages": [-1, 3]}, {"passages": None}, {"text": None}, {"tokens": "6"}, {"tokens": True}])
def test_wrong_types_are_refused_although_every_hash_is_right(tmp_path, change):
    f = {"context/docs.json": json.dumps({**DOCS, **change}).encode()}
    assert any("invalid field" in x for x in nformat.verify(write(str(tmp_path / "q.nskill"), honest(f), f)))


def test_wrong_declared_size(tmp_path):
    f = {"context/docs.json": json.dumps(DOCS).encode()}
    m = honest(f)
    m["files"]["context/docs.json"]["bytes"] = 1
    m["digest"] = nformat._digest(m)
    assert nformat.verify(write(str(tmp_path / "q.nskill"), m, f)) == ["wrong size declared for context/docs.json"]


def test_signature(tmp_path):
    pytest.importorskip("cryptography")
    p, k, k2 = packed(tmp_path), str(tmp_path / "k"), str(tmp_path / "k2")
    assert "maker is unknown" in nformat.trust(nformat.read_manifest(p))
    pub = nformat.new_key(k)
    nformat.new_key(k2)
    with pytest.raises(FileExistsError):
        nformat.new_key(k)
    assert nformat.sign(p, k) == pub and nformat.verify(p) == [] and pub in nformat.trust(nformat.read_manifest(p))
    m, files = nformat.read_manifest(p), nformat.read_files(p)
    q = str(tmp_path / "q.nskill")
    # somebody edits the prompt and computes the digest again: the signature no longer fits
    e = dict(m, system_prompt="other")
    assert nformat.verify(write(q, dict(e, digest=nformat._digest(e)), files)) == ["invalid signature"]
    # or claims another key
    other = nformat.sign(packed(tmp_path, name="b.nskill"), k2)
    assert nformat.verify(write(q, dict(m, signature=dict(m["signature"], key=other)), files)) == ["invalid signature"]
    for s in (None, "x", {}, {"key": "zz", "sig": ""}):
        assert nformat.verify(write(q, dict(m, signature=s), files)) == ["invalid signature"]


def test_fuzz(tmp_path):
    """Random damage never raises, and whatever still verifies holds exactly the original contents."""
    p, q, rng = packed(tmp_path), str(tmp_path / "q.nskill"), random.Random(0)
    raw, (m0, f0, _) = open(p, "rb").read(), nformat.read_package(p)
    passed = 0
    for _ in range(3000):
        b = bytearray(raw)
        for _ in range(rng.choice((1, 1, 2, 8))):
            i = rng.randrange(len(b))
            how = rng.randrange(4)
            if how == 0:
                b[i] ^= 1 << rng.randrange(8)
            elif how == 1:
                del b[i:i + rng.randrange(1, 40)]
            elif how == 2:
                b[i:i] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 40)))
            else:
                b[i:i + 4] = rng.choice((b"\xff" * 4, b"\0" * 4))
            if not b:
                break
        with open(q, "wb") as f:
            f.write(b)
        m, files, problems = nformat.read_package(q)
        if not problems:
            passed += 1
            assert (m, files) == (m0, f0)
    assert passed < 1500  # some damage only touches zip fields nobody reads (dates, attributes)


def test_fuzz_manifest_values(tmp_path):
    """Correct hashes around values of every wrong type: refused or accepted, never a crash."""
    q, junk = str(tmp_path / "q.nskill"), [None, 0, -1, 1e308, "", "x", [], {}, [[]], {"a": None}, True]
    f = {"context/docs.json": json.dumps(DOCS).encode()}
    for key in ("name", "version", "base_model", "system_prompt", "files", "format_version", "signature", "source", "digest"):
        for v in junk:
            m = dict(honest(f), **{key: v})
            if key not in ("digest", "files"):
                m["digest"] = nformat._digest(m)
            pr = nformat.verify(write(q, m, f))
            assert isinstance(pr, list) and (pr or key == "source" or key in ("name", "version", "system_prompt") and isinstance(v, str))
    for v in junk:
        for name in ("context/docs.json", "selector/selector.json", "context/drafts.json", "precise/rules.json"):
            g = {name: json.dumps(v).encode()}
            assert isinstance(nformat.verify(write(q, honest(g), g)), list)


def test_signed_package_is_refused_with_a_reason_when_it_cannot_be_checked(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    p, k = packed(tmp_path), str(tmp_path / "k")
    nformat.new_key(k)
    nformat.sign(p, k)
    monkeypatch.setitem(__import__("sys").modules, "cryptography.hazmat.primitives.asymmetric", None)
    assert "pip install cryptography" in nformat.verify(p)[0]
    with pytest.raises(ValueError, match="pip install cryptography"):
        nformat.new_key(k + "2")
