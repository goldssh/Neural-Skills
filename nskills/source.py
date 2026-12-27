"""Reads an ordinary text file: plain prose, hard-wrapped lines, markdown or rst headings, lists, tables, indented code. Nothing in the text is dropped:
missing() names every word of the file that no statement, heading or title carries."""
import collections, re
_BULLET = re.compile(r"^\s*(?:[-*+•–]|\(?\d{1,3}[.)]|\(?[a-z][.)])\s+")
_NUMBER = re.compile(r"^\s*\(?(\d{1,3})[.)]\s+")
_RULE = re.compile(r"^\s*([=\-~^#*_`:.+|\s])[=\-~^#*_`:.+|\s]*$")
_SENT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[`]*[A-ZÀ-Ý0-9])")
_WORD = re.compile(r"[^\W_]+")


def _plain(s):
    """Markdown emphasis, link targets and code ticks carry no content of their own; link targets stay when they differ from the text."""
    s = re.sub(r"\[([^\]]+)\]\(#[^)]*\)", r"\1", s)
    return re.sub(r"\s+", " ", re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", s)).strip()


def _table(lines):
    rows = [[_plain(c) for c in l.strip().strip("|").split("|")] if "|" in l else [_plain(c) for c in re.split(r"\s{2,}", l.strip())] for l in lines if not _RULE.match(l)]
    if len(rows) > 1 and "|" in lines[0] and len(rows[0]) > 1:
        head = rows[0]
        blank = [h for k, h in enumerate(head) if h and not any(k < len(r) and r[k] for r in rows[1:])]  # a column nobody filled in would vanish with its name
        return ["; ".join(f"{h}: {c}" if h else c for h, c in zip(head + [""] * len(r), r) if c) for r in rows[1:] if any(r)] + (["Columns without values: " + ", ".join(blank)] if blank else [])
    return [": ".join(c for c in r if c) for r in rows]


def read(txt):
    """-> title, [[statement, ...] per passage of roughly 60 to 180 words]. A list item or table row carries the headings above it (without the title) and a numbered item its number, because alone it says too little."""
    lines = txt.replace("\r", "").replace("\ufeff", "").expandtabs(4).split("\n")
    title, head, lead, heads, blocks, i = None, "", "", [], [], 0  # blocks: (heading, [statement])
    path, count = [], {}  # path: [(level, heading)] above the line; count: {indent: number of the last numbered item}

    def above():
        return ": ".join(dict.fromkeys(x for x in [" > ".join(h for _, h in path), lead] if x))

    def put(items):
        if items:
            blocks.append((head, items))
    while i < len(lines):
        l = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not l.strip():
            i += 1
            continue
        under = bool(re.match(r"^\s*([=\-~^#*])\1{2,}\s*$", nxt)) and len(l.strip()) < 90 and not _BULLET.match(l) and not l.lstrip().startswith("|") and not _RULE.match(l)
        alone = not nxt.strip() and (i == 0 or not lines[i - 1].strip()) and len(l.split()) <= 12 and not re.search(r"[.!?:;,|]$", _plain(l)) and not _BULLET.match(l) and not l.startswith(" ") and not _RULE.match(l)
        if re.match(r"^#{1,6}\s", l) or under or alone:
            h = _plain(l.lstrip("# ").rstrip("# "))
            heads.append(h)
            if title is None:
                title, head, lead = h, "", ""
            else:
                level = len(re.match(r"#*", l)[0]) or (1 if under and nxt.strip()[0] in "=#*" else 2 if under else 7)
                while path and path[-1][0] >= level:
                    path.pop()
                path.append((level, re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"\s*\{#[^}]*\}", "", h))))  # no link target or anchor in what is repeated
                head, lead = h, ""
            count.clear()
            i += 2 if under else 1
            continue
        if _RULE.match(l) and not re.match(r"^\s*={3,}(\s+=+)+\s*$", l):
            i += 1
            continue
        j = i
        if l.lstrip().startswith("|") or re.match(r"^\s*={3,}(\s+=+)+\s*$", l):
            pipe = l.lstrip().startswith("|")
            while j < len(lines) and lines[j].strip() and (not pipe or lines[j].lstrip().startswith("|")):
                j += 1
            ctx = above()
            put([f"{ctx}: {r}" if ctx else r for r in _table(lines[i:j])])
            i = j
            continue
        if _BULLET.match(l):
            indent, item = len(l) - len(l.lstrip()), [l]
            j += 1
            while j < len(lines) and lines[j].strip() and not _BULLET.match(lines[j]) and len(lines[j]) - len(lines[j].lstrip()) > indent:
                item.append(lines[j])
                j += 1
            t = _plain(" ".join(_BULLET.sub("", item[0], 1).split() + " ".join(item[1:]).split()))
            m = _NUMBER.match(l)
            count = {k: v for k, v in count.items() if k <= indent}
            if m:  # markdown allows every item to be written "1."
                count[indent] = count[indent] + 1 if m[1] == "1" and indent in count else int(m[1])
                t = f"{count[indent]}. {t}"
            ctx = above()
            put([f"{ctx}: {t}" if ctx else t])
            i = j
            continue
        while j < len(lines) and lines[j].strip() and (j == i or not (_BULLET.match(lines[j]) or lines[j].startswith("#") or lines[j].lstrip().startswith("|"))):
            j += 1
        raw = lines[i:j]
        if all(x.startswith("    ") for x in raw) or sum(bool(re.search(r"[({\[]$|^\s*(def|class|return)\b|[;{}]$", x)) for x in raw) * 2 > len(raw):
            put(["\n".join(raw)])  # code keeps its line breaks
        else:
            s = [x for x in _SENT.split(_plain(" ".join(raw))) if x.strip()]
            put(s)
            lead = s[-1].rstrip(":") if s and s[-1].endswith(":") else ""
            count.clear()
        i = j
    if not blocks:
        raise ValueError("the source holds no text to learn from")
    title = title or blocks[0][1][0][:80]
    passages, cur, words, last = [], [], 0, None
    for h, items in blocks:
        for s in items:
            n = len(s.split())
            if cur and (words + n > 180 or (h != last and words >= 60)):
                passages.append(cur)
                cur, words = [], 0
            cur.append(s)
            words, last = words + n, h
    return title, passages + [cur], heads


def missing(txt, title, passages, heads=()):
    """Words of the file that are in no statement (counted, so a sentence dropped once is seen even if its words occur elsewhere)."""
    have = collections.Counter(_WORD.findall(" ".join([title, *heads, *(s for p in passages for s in p)])))
    txt = re.sub(r"\]\(#[^)]*\)", "]", txt)  # targets of links inside the file repeat a heading
    txt = re.sub(r"(?m)^\s*\(?\d{1,3}[.)]\s+", "", txt)  # item numbers are written anew by read()
    return sorted(w for w, n in collections.Counter(_WORD.findall(txt)).items() if have[w] < n)
