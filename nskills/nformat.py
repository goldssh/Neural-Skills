""".nskill container: an uncompressed ZIP with manifest.json plus data files. No executable code: the precise plane is declarative rules over the
question text, the neural plane a LoRA adapter (safetensors), the rest JSON.

Format 2: the digest covers the whole manifest (base model, system prompt, selector, file hashes). Format 1 covered only the file list, so an edited
system prompt went unnoticed; v1 packages stay installable and verify() applies every other check to them. The digest detects damage and
edits, not forgery: packages are not signed.
"""
import hashlib, json, os, re, zipfile
FORMAT_VERSION = 2
SUPPORTED = (1, 2)
SUFFIXES = (".json", ".safetensors")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}")
ARCNAME = re.compile(r"[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*\.[a-z]+")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def _digest(m):
    body = m["files"] if m.get("format_version") == 1 else {k: v for k, v in m.items() if k != "digest"}
    return sha(json.dumps(body, sort_keys=True).encode())


def pack(out_path, manifest, files):
    """files: {arcname: bytes}. Fills manifest['files'] and manifest['digest'], checks the result, returns the manifest."""
    manifest = dict(manifest, format_version=FORMAT_VERSION, files={k: {"sha256": sha(v), "bytes": len(v)} for k, v in sorted(files.items())})
    manifest["digest"] = _digest(manifest)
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


def verify(path):
    """Returns a list of problems (empty = intact and safe to extract)."""
    pr = []
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            if any(i.compress_type != zipfile.ZIP_STORED for i in infos):
                return ["compressed entries are not allowed"]  # also rules out decompression bombs
            names = [i.filename for i in infos if i.filename != "manifest.json"]
            m = json.loads(z.read("manifest.json"))
            if m.get("format_version") not in SUPPORTED:
                return [f"unsupported format_version {m.get('format_version')}"]
            if not NAME.fullmatch(str(m.get("name"))) or not VERSION.fullmatch(str(m.get("version"))):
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
                elif sha(z.read(k)) != v["sha256"]:
                    pr.append(f"hash mismatch {k}")
    except Exception as e:  # any malformed package is a verification failure, not a crash
        pr.append(f"unreadable: {type(e).__name__}: {e}")
    return pr


def read_files(path, prefix=""):
    with zipfile.ZipFile(path) as z:
        return {k: z.read(k) for k in z.namelist() if k.startswith(prefix) and k != "manifest.json"}
