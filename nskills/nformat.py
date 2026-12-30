""".nskill container: an uncompressed ZIP with manifest.json plus data files. No executable code: the precise plane is declarative rules over the
question text, the neural plane a LoRA adapter (safetensors), the rest JSON.

Format 2: the digest covers the whole manifest (base model, system prompt, selector, file hashes). Format 1 covered only the file list, so an edited
system prompt went unnoticed; v1 packages stay installable and verify() applies every other check to them. The digest detects damage and
edits, not forgery: anyone can compute it. A signature (Ed25519, optional) says which key made the package; whose key that is, the reader must know.

A package is read once, into memory, within the limits below; what was checked is what is used.
"""
import hashlib, io, json, math, os, re, zipfile
FORMAT_VERSION = 2
SUPPORTED = (1, 2)
SUFFIXES = (".json", ".safetensors")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}")
MAX_FILES, MAX_BYTES, MAX_JSON, MAX_MANIFEST = 64, 512 * 2**20, 64 * 2**20, 2**20  # entries, whole package, one JSON file, manifest
MAX_STATEMENTS = 50_000  # each is read by the sentence embedder at installation
ARCNAME = re.compile(r"[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*\.[a-z]+")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def _digest(m):
    body = m["files"] if m.get("format_version") == 1 else {k: v for k, v in m.items() if k not in ("digest", "signature")}
    return sha(json.dumps(body, sort_keys=True).encode())


def pack(out_path, manifest, files):
    """files: {arcname: bytes}. Fills manifest['files'] and manifest['digest'], checks the result, returns the manifest."""
    manifest = dict(manifest, format_version=FORMAT_VERSION, files={k: {"sha256": sha(v), "bytes": len(v)} for k, v in sorted(files.items())})
    manifest["digest"] = _digest(manifest)
    manifest.pop("signature", None)  # it belonged to other contents
    return _write(out_path, manifest, files)


def _write(out_path, manifest, files):
    tmp = out_path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=1, sort_keys=True))
        for k, v in files.items():
            z.writestr(k, v)
    problems = verify(tmp)
    if problems:
        os.remove(tmp)
        raise ValueError("refusing to write an invalid package: " + "; ".join(problems))
    os.replace(tmp, out_path)
    return manifest


def read_manifest(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("manifest.json"))


def _schema(m, files):
    """Fields the runtime relies on, with the types it relies on."""
    J = {}
    for k, v in files.items():
        if k.endswith(".json"):
            J[k] = json.loads(v)
    text = lambda x: isinstance(x, str)
    texts = lambda x: isinstance(x, list) and all(map(text, x))
    count = lambda x: isinstance(x, int) and not isinstance(x, bool) and x >= 0
    number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    each = lambda k, **f: all(isinstance(x, dict) and all(ok(x.get(n)) for n, ok in f.items()) for x in J[k])
    need = [("base_model", isinstance(m.get("base_model"), dict) and text(m["base_model"].get("id")) and isinstance(m["base_model"].get("revision"), (str, type(None)))), ("system_prompt", text(m.get("system_prompt"))), ("language", text(m.get("language", "en")))]
    d = J.get("context/docs.json")
    if d is not None:
        need += [("docs", isinstance(d, dict) and texts(d.get("statements", [])) and len(d.get("statements", [])) <= MAX_STATEMENTS and texts(d.get("rules", [])) and text(d.get("demos", "")) and isinstance(d.get("title"), (str, type(None))))]
        if isinstance(d, dict) and d.get("mode") == "compiled":
            p = d.get("passages")
            need += [("docs.text", text(d.get("text"))), ("docs.tokens", count(d.get("tokens"))), ("docs.statements", bool(d.get("statements")) and texts(d["statements"]) and all(s.strip() for s in d["statements"])), ("docs.retrieval", d.get("retrieval") == "semantic"),
                     ("docs.passages", isinstance(p, list) and all(map(count, p)) and sum(p) == len(d.get("statements", [])))]
    need += [("context/drafts.json", texts(J["context/drafts.json"]))] if "context/drafts.json" in J else []
    for k in ("precise/rules.json", "precise/lookup.json", "validation/selfcheck.json"):
        need += [(k, isinstance(J[k], list) and all(isinstance(x, dict) for x in J[k]))] if k in J else []
        if k in J and need[-1][1]:
            need += [(k, each(k, all=texts, any=texts, none=texts, answer=text) if "rules" in k else each(k, terms=texts, line=text) if "lookup" in k else each(k, q=text, a=lambda a: a is None or text(a)))]
    for k in ("selector/selector.json", "context/coverage.json", "context/source.json", "adapter/adapter_config.json"):
        need += [(k, isinstance(J[k], dict))] if k in J else []
    s = J.get("selector/selector.json", {})
    if isinstance(s, dict) and s:  # a selector that fails would fail for every question, also for those about other skills
        need += [(f"selector.{k}", texts(s.get(k))) for k in ("strong", "weak", "namespace", "ambiguous")]
        if s.get("coef") is not None:
            need += [("selector.coef", isinstance(s["coef"], list) and all(map(number, s["coef"])))] + [(f"selector.{k}", number(s.get(k))) for k in ("intercept", "hi", "lo")]
    need += [("selector", isinstance(m["selector"], dict) and texts(m["selector"].get("terms")))] if "selector" in m else []  # format 1
    c = J.get("context/coverage.json")
    if isinstance(c, dict) and isinstance(d, dict):
        need += [("coverage.practice", isinstance(c.get("practice"), list) and all(map(count, c["practice"])) and len(c["practice"]) == len(d.get("statements", [])))]
    need += [("target", isinstance(m["target"], dict))] if "target" in m else []
    return [f"invalid field {k}" for k, ok in need if not ok]


def read_package(path):
    """-> (manifest, {name: bytes}, problems). With problems, manifest and files must not be used."""
    pr, m, files = [], None, {}
    try:
        size = os.path.getsize(path)
        if size > MAX_BYTES:
            return None, {}, [f"larger than {MAX_BYTES} bytes"]
        with open(path, "rb") as f:
            raw = f.read(size)  # not the limit: read() reserves what it is asked for
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            infos = z.infolist()
            if len(infos) > MAX_FILES + 1:
                return None, {}, [f"more than {MAX_FILES} files"]
            if any(i.compress_type != zipfile.ZIP_STORED or i.compress_size != i.file_size for i in infos):
                return None, {}, ["compressed entries are not allowed"]  # also rules out decompression bombs
            if sum(i.file_size for i in infos) > len(raw):
                return None, {}, ["overlapping entries"]
            if any(i.file_size > (MAX_MANIFEST if i.filename == "manifest.json" else MAX_JSON if i.filename.endswith(".json") else MAX_BYTES) for i in infos):
                return None, {}, ["a file is too large"]
            names = [i.filename for i in infos if i.filename != "manifest.json"]
            m = json.loads(z.read("manifest.json"))
            if not isinstance(m, dict) or type(m.get("format_version")) is not int or m["format_version"] not in SUPPORTED:  # True == 1
                return None, {}, [f"unsupported format_version {m.get('format_version') if isinstance(m, dict) else None}"]
            if not all(isinstance(m.get(k), str) and x.fullmatch(m[k]) for k, x in (("name", NAME), ("version", VERSION))):
                pr.append("invalid name or version")
            if _digest(m) != m.get("digest"):
                pr.append("manifest digest mismatch")
            if len({n.lower() for n in names}) != len(names) or len(infos) != len(names) + 1:
                pr.append("duplicate entries")
            for n in names:
                if not ARCNAME.fullmatch(n):
                    pr.append(f"unsafe path {n!r}")
                elif not n.endswith(SUFFIXES):
                    pr.append(f"file type not allowed: {n}")
                if n not in m["files"]:
                    pr.append(f"unlisted file {n}")
            for k, v in m["files"].items():
                if k not in names:
                    pr.append(f"missing {k}")
                    continue
                files[k] = z.read(k)
                if sha(files[k]) != v["sha256"]:
                    pr.append(f"hash mismatch {k}")
                elif v.get("bytes", len(files[k])) != len(files[k]):
                    pr.append(f"wrong size declared for {k}")
        if not pr:
            pr += _schema(m, files)
        if "signature" in m and not _signed(m):
            pr.append("invalid signature")
    except Exception as e:  # any malformed package is a verification failure, not a crash
        pr.append(f"unreadable: {type(e).__name__}: {e}")
    return m, files, pr


def verify(path):
    """Returns a list of problems (empty = intact)."""
    return read_package(path)[2]


def read_files(path, prefix=""):
    with zipfile.ZipFile(path) as z:
        return {k: z.read(k) for k in z.namelist() if k.startswith(prefix) and k != "manifest.json"}


# ---- signatures
def _message(m):
    return b"nskill signature 1\0" + m["digest"].encode()


def _ed25519():
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError:
        raise ValueError("signatures need one more library: pip install cryptography") from None
    return ed25519


def _signed(m):
    Ed25519PublicKey = _ed25519().Ed25519PublicKey
    from cryptography.exceptions import InvalidSignature
    if m.get("format_version") == 1:  # its digest leaves out the system prompt, so a signature would promise too much
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(m["signature"]["key"])).verify(bytes.fromhex(m["signature"]["sig"]), _message(m))
        return True
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return False


def new_key(path):
    """Writes a new private key, never over an existing file. -> public key (hex)"""
    Ed25519PrivateKey = _ed25519().Ed25519PrivateKey
    k = Ed25519PrivateKey.generate()
    with open(path, "x", encoding="ascii") as f:
        f.write(k.private_bytes_raw().hex())
    return k.public_key().public_bytes_raw().hex()


def sign(path, key_path):
    """Signs the package in place. -> public key (hex)"""
    Ed25519PrivateKey = _ed25519().Ed25519PrivateKey
    m, files, pr = read_package(path)
    if pr or m["format_version"] == 1:
        raise ValueError("cannot sign: " + ("; ".join(pr) or "format 1 packages must be compiled again"))
    k = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(open(key_path, encoding="ascii").read().strip()))
    pub = k.public_key().public_bytes_raw().hex()
    _write(path, dict(m, signature={"key": pub, "sig": k.sign(_message(m)).hex()}), files)
    return pub


def trust(m):
    """What a verified package proves, in words."""
    if "signature" in m:
        return "signed by key " + m["signature"]["key"]
    return "not signed; format 1: base model, system prompt and selector are not covered by the digest" if m["format_version"] == 1 else "not signed: intact, but its maker is unknown"
