"""Round 21, part W: 16 programming tasks whose rules stand only in the company handbook. Each: what is asked, a reference solution written from the handbook, and hidden cases; graded by running the code.
usage: tasks.py check   (every reference passes its own cases and the handbook text holds every rule)"""
import datetime as D, hashlib, hmac, json, math, random, re, sys, zlib
R = random.Random(2107)

# ---- reference solutions, only used to make the expected values
def _date(s):
    if not re.fullmatch(r"\d{7}", s) or int(s[:4]) < 1990: raise ValueError(s)
    y, n = int(s[:4]), int(s[4:]); d = D.date(y, 1, 1) + D.timedelta(n - 1)
    if n < 1 or d.year != y: raise ValueError(s)
    return d
def parse_memo(m):
    out, i = "", 0
    while i < len(m):
        if m[i] == "~":
            if i + 1 == len(m) or m[i + 1] not in "pn~": raise ValueError(m)
            out += {"p": "|", "n": "\n", "~": "~"}[m[i + 1]]; i += 2
        else: out += m[i]; i += 1
    return out if len(out) <= 64 else out[:61] + "..."
def parse_line(line):
    f = line.split("|")
    if len(f) != 7 or f[0] != "K" or f[1] not in tuple("DWFAHT") or not re.fullmatch(r"\d+-?", f[4]): raise ValueError(line)
    a = int(f[4].rstrip("-")); return {"type": f[1], "id": f[2], "date": _date(f[3]).isoformat(), "amount": -a if f[4].endswith("-") and a else a, "currency": f[5], "memo": parse_memo(f[6])}
def posting_date(day, kind):
    d = D.date.fromisoformat(day)
    if kind == "F": return day
    if d.weekday() >= 5: m = d + D.timedelta(7 - d.weekday()); d = m if (m.year, m.month) == (d.year, d.month) else d - D.timedelta(d.weekday() - 4)
    if kind == "A":
        d += D.timedelta(1)
        while d.weekday() >= 5: d += D.timedelta(1)
    return d.isoformat()
def valid_account(s):
    s = re.sub(r"[ -]", "", s).upper(); L = "ABCDEFGHJKLMNPQRSTUVWXY"
    if not re.fullmatch(r"KS\d{8}[A-Z]", s): return False
    r = sum(int(c) * w for c, w in zip(s[2:10], (3, 7, 1, 3, 7, 1, 3, 7))) % 23
    return s[10] == L[(r + 3 * (s[2:4] == "99")) % 23]
def digits(c): return {"EUR": 2, "USD": 2, "BRL": 2, "JPY": 0, "CLP": 0, "KWD": 3, "XKS": 4}.get(c, 4 if c.startswith("X") else 2)
def withdrawal_fee(amount, tier, currency):
    k = 100 if digits(currency) == 0 else 1
    if tier == "house" or amount <= 500 // k: return 0
    p, low = {"basic": (15, 25), "plus": (9, 10)}[tier]; step = 1 if k == 100 else 5; f = -(-amount * p // (1000 * step)) * step
    return min(max(f, low // k), 2000 // k)
def hash_total(E): return sum(abs(a) % 97 * i for i, (t, a) in enumerate(E, 1) if t != "F") % 9973
def repeated(E):
    keep, conflict, by = [], set(), {}
    for e in sorted(E, key=lambda e: e["date"]): by.setdefault(e["id"], []).append(e)
    for i, v in by.items():
        if i.startswith("M") or len(v) == 1: keep += v; continue
        a, b = v; same = all(a[k] == b[k] for k in ("type", "amount", "currency")) and (D.date.fromisoformat(b["date"]) - D.date.fromisoformat(a["date"])).days <= 3
        keep += [a] if same else v
        if not same: conflict.add(i)
    return [len(keep), sorted(conflict)]
def reverse(e, today):
    if e["id"].startswith("R") and e["memo"].startswith("REV "): raise ValueError()
    if (D.date.fromisoformat(today) - D.date.fromisoformat(e["date"])).days > (10 if e["type"] == "F" else 45): raise ValueError()
    return {"type": e["type"], "id": "R" + e["id"], "date": today, "amount": -e["amount"], "currency": e["currency"], "memo": "REV " + e["memo"]}
def show(a, c):
    if a == 0: return "-"
    n = digits(c); s = str(abs(a)).rjust(n + 1, "0"); w, m = (s[:-n], s[-n:]) if n else (s, ""); w = f"{int(w):,}".replace(",", " "); t = w + ("," + m if n else "")
    return (f"({t})" if a < 0 else t) + " " + c
def canon(b):
    drop = lambda o: {k: drop(v) for k, v in o.items() if v is not None} if isinstance(o, dict) else [drop(v) for v in o] if isinstance(o, list) else o
    return "" if b is None else json.dumps(drop(b), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
def sign(method, path, body, time, secret):
    t = "\n".join([method.upper(), path.split("?")[0], str(time), hashlib.sha256(canon(body).encode()).hexdigest()[:16]]); return {"X-Orr-Sig": "v2=" + hmac.new(secret.encode(), t.encode(), hashlib.sha256).hexdigest(), "X-Orr-Time": str(time)}
def job_key(tenant, body, time):
    k = f"{tenant}-{D.datetime.fromtimestamp(time, D.timezone.utc):%Y%m%d}-{zlib.crc32(canon(body).encode()):08x}"; return k + (f"-p{body['priority']}" if body.get("class") == "audit" else "")
def fetch_all(get):
    out, seen, cur, got = [], set(), None, 0
    while True:
        p = {**({"cursor": cur} if cur is not None else {}), **({"skip": got} if got else {})}; r = get(p); [(seen.add(x["id"]), out.append(x)) for x in r["items"] if x["id"] not in seen]; got += len(r["items"])
        if not r["more"]: return out
        if r["next"] is not None: cur, got = r["next"], 0
def send(call, sleep):
    n, w = 0, 250
    while True:
        s, h, b = call(); n += 1
        if s == 429: t = int(h.get("X-Orr-Wait", 1000))
        elif s == 503: t, w = w, w * 3
        elif s == 409 and b.get("code") == "E-LOCK": t = 100
        else: return s
        if n == 5 or t > 8000: return s
        sleep(t)
UN = {"w": 604800, "d": 86400, "h": 3600, "m": 60, "s": 1}
def duration(s):
    if re.fullmatch(r"\d+", s): s += "m"
    if not re.fullmatch(r"(\d+w)?(\d+d)?(\d+h)?(\d+m)?(\d+s)?", s) or not s: raise ValueError(s)
    t = sum(int(n) * UN[u] for n, u in re.findall(r"(\d+)([wdhms])", s))
    if not 0 < t <= 4 * UN["w"]: raise ValueError(s)
    return t
def next_run(rule, now):
    w = rule.split(); work = w[-1] == "workdays"; w = w[:-1] if work else w; e = duration(w[1]); o = duration(w[3]) if len(w) > 2 else 0
    if o >= e: raise ValueError(rule)
    t = (now - o) // e * e + o
    while True:
        t += e
        if t > now and not (work and D.datetime.fromtimestamp(t, D.timezone.utc).weekday() >= 5): return t
def label(s):
    s = re.sub(r"[^a-z0-9.]+", "-", s.strip().lower()).strip("-")
    if not s or s.startswith("orr."): raise ValueError(s)
    return s if len(s) <= 40 else s[:31] + "-" + hashlib.sha1(s.encode()).hexdigest()[:8]
def order(jobs, now):
    def p(j):
        b = j.get("priority", 5); b = b if b is not None else 5; c = j.get("class")
        if c == "audit": b = min(9, b + 2)
        return b if c == "batch" else max(b, min(8, b + (now - j["queued_at"]) // 600))
    return [j["id"] for j in sorted(jobs, key=lambda j: (-p(j), j["queued_at"], j["id"]))]
def valid_event(header, body, secrets, now):
    f = [x.strip() for x in header.split(";")]; t = next((x[2:] for x in f if x.startswith("t=")), "")
    if not re.fullmatch(r"\d+", t) or not -30 <= now - int(t) <= 300: return False
    ok = {hmac.new(s.encode(), t.encode() + b"." + body, hashlib.sha256).hexdigest() for s in secrets}; return any(x[2:] in ok for x in f if x.startswith("s="))

# ---- cases. "raises" stands for a ValueError
def E(f, *a):
    try: return f(*a)
    except ValueError: return "raises"
day = lambda: (D.date(2024, 1, 1) + D.timedelta(R.randrange(1000))).isoformat()
def acct(ok, test=False): n = ("99" if test else str(R.randint(10, 98))) + f"{R.randrange(10**6):06}"; good = next(c for c in "ABCDEFGHJKLMNPQRSTUVWXY" if valid_account("KS" + n + c)); return "KS" + n + (good if ok else R.choice([c for c in "ABCDEFGHJKLMNPQRSTUVWXY" if c != good]))
def ev(sec, t, body): return hmac.new(sec.encode(), str(t).encode() + b"." + body, hashlib.sha256).hexdigest()
def cases():
    C = {}; add = lambda n, f, A: C.setdefault(n, [[list(a), E(f, *a)] for a in A])
    add("parse_line", parse_line, [(x,) for x in ("K|D|E1001|2026045|12345-|EUR|rent~pApril", "K|W|E2|2024366|0-|JPY|", "K|W|E2|2025366|10|JPY|", "K|F|E3|2026001|00070|XKS|a~~b~nc", "K|B|E3|2026001|70|EUR|x", "K|D|E3|2026001|70|EUR", "K|D|E3|2026001|70|EUR|a|b", "K|D|E3|1989200|70|EUR|a", "K|D|E3|2026001|70|EUR|bad~x", "K|D|E3|2026001|70|EUR|end~", "K|D|E3|2026001|-70|EUR|a", "K|A|E9|2026200|5|USD|" + "m" * 64, "K|A|E9|2026200|5|USD|" + "m" * 63 + "~p~p", "K|D|E3|2026000|70|EUR|a")])
    add("posting_date", posting_date, [(d, k) for d in ("2026-02-28", "2026-03-01", "2026-05-30", "2026-05-31", "2026-03-07", "2026-03-06", "2026-08-29", "2025-08-30") for k in "DFA"])
    add("valid_account", valid_account, [(acct(i % 2 == 0, i % 3 == 0),) for i in range(14)] + [(lambda a: (a[:4].lower() + " " + a[4:8] + "-" + a[8:],))(acct(True)), ("KS1234567A",), ("KX12345678A",)])
    add("withdrawal_fee", withdrawal_fee, [(a, t, c) for t in ("basic", "plus", "house") for a, c in ((500, "EUR"), (501, "EUR"), (3333, "USD"), (12345, "BRL"), (900000, "EUR"), (5, "JPY"), (6, "JPY"), (777, "JPY"), (99999, "CLP"), (1700, "KWD"))])
    add("hash_total", hash_total, [([[R.choice("DWFA"), R.randint(-9999999, 9999999)] for _ in range(n)],) for n in (0, 1, 3, 8, 60, 400)])
    e = lambda i, d, a=100, t="D", c="EUR", m="x": {"id": i, "date": d, "amount": a, "type": t, "currency": c, "memo": m}
    add("find_repeats", repeated, [([e("E1", "2026-03-01"), e("E1", "2026-03-04", m="y"), e("E2", "2026-03-01")],), ([e("E1", "2026-03-01"), e("E1", "2026-03-05")],), ([e("E1", "2026-03-02"), e("E1", "2026-03-01", 101)],), ([e("M1", "2026-03-01"), e("M1", "2026-03-01")],), ([e("M1", "2026-03-01"), e("M1", "2026-03-01", 7), e("E4", "2026-03-09", t="W"), e("E4", "2026-03-09")],), ([],)])
    add("reverse_entry", reverse, [(e("E1", "2026-01-01"), "2026-02-15"), (e("E1", "2026-01-01"), "2026-02-16"), (e("E1", "2026-01-01", -40, "F", m="fee"), "2026-01-11"), (e("E1", "2026-01-01", -40, "F"), "2026-01-12"), (e("RE1", "2026-01-01", m="REV x"), "2026-01-02")])
    add("show_amount", show, [(a, c) for a, c in ((123456789, "EUR"), (-5, "EUR"), (0, "USD"), (1234567, "JPY"), (-1234, "KWD"), (123456, "XKS"), (99, "XAB"), (100000, "GBP"), (-999, "CLP"), (1000, "KWD"))])
    B = [{"b": 1, "a": {"z": None, "y": "ção"}}, None, {"list": [{"k": None, "v": 1}], "t": "a b"}, {}]
    add("sign_request", sign, [(m, p, b, 1772323200 + i, "s3cret") for i, (m, p, b) in enumerate([("post", "/jobs?x=1", B[0]), ("GET", "/jobs", B[1]), ("Put", "/jobs/7", B[2]), ("DELETE", "/jobs/7?a=b&c=d", None), ("POST", "/", B[3])])])
    add("job_key", job_key, [("acme", {"name": "é", "class": "audit", "priority": 7}, 1772323199), ("acme", {"name": "x", "class": None}, 1772323200), ("blue", {"class": "batch", "priority": 3, "args": [1, 2]}, 1767225599), ("blue", {"class": "audit", "priority": 0}, 1767225600)])
    add("parse_duration", duration, [(x,) for x in ("1d6h", "90m", "90", "4w", "4w1s", "0m", "", "6h1d", "1h1h", "1 h", "2w3d4h5m6s", "5x", "672h", "0")])
    add("next_run", next_run, [("every 3h offset 20m", 1772323200), ("every 3h offset 20m", 1772324400), ("every 1d offset 6h workdays", 1772258400), ("every 45", 1772323205), ("every 1h offset 1h", 5), ("every 2d workdays", 1772150400), ("every 1w", 1772323200), ("every 1h offset 90m", 9)])
    L = ["  Hello World  ", "ORR.internal", "a--b__c", "---", "v1.2 Release/Notes", "Ação Rápida", "x" * 40, "y" * 41, "The quick brown fox jumps over the lazy dog again", "or.r", " .orr."]
    add("clean_label", label, [(x,) for x in L]); now = 1772323200
    J = lambda i, p, w, c=None: {k: v for k, v in {"id": i, "priority": p, "queued_at": now - w, "class": c}.items() if v is not None}
    add("run_order", order, [([J("a", 5, 0), J("b", 3, 1800), J("c", None, 599), J("d", 9, 0), J("e", 2, 60000), J("f", 8, 10)], now), ([J("a", 7, 0, "audit"), J("b", 8, 6000, "batch"), J("c", 1, 99999, "batch"), J("d", 0, 6000), J("e", 6, 700, "audit"), J("f", 9, 1)], now), ([J("z", 4, 600), J("y", 5, 599), J("x", 5, 599), J("w", 1, 2400)], now)])
    b = '{"job":"é","state":"done"}'; f = lambda s, t, x=b: ev(s, t, x.encode()); g = lambda h, body, secs, n: valid_event(h, body.encode(), secs, n)
    add("valid_event", g, [(f"t={now}; s={f('k1', now)}", b, ["k1"], now + 300), (f"t={now}; s={f('k1', now)}", b, ["k1"], now + 301), (f"t={now}; s={f('k1', now)}", b, ["k1"], now - 30), (f"t={now}; s={f('k1', now)}", b, ["k1"], now - 31), (f"t={now};s={f('old', now)};s={f('k2', now)}", b, ["k2"], now), (f"t={now}; s={f('k1', now)}", b + " ", ["k1"], now), (f"t={now}; s={f('k1', now)}", b, ["k0"], now), (f"s={f('k1', now)}", b, ["k1"], now)])
    # two tasks with a partner that plays the server
    item = lambda *i: [{"id": k, "n": k * 10} for k in i]
    C["fetch_all"] = [[{"pages": P}, None] for P in ([[None, 0, item(1, 2), "c1", True], ["c1", 0, item(3), None, True], ["c1", 1, item(4), None, True], ["c1", 2, item(5), "c2", True], ["c2", 0, item(6), "c3", False]], [[None, 0, item(1), None, True], [None, 1, item(1, 2), None, False]], [[None, 0, [], "c9", False]], [[None, 0, item(1, 2), "a", True], ["a", 0, item(2, 3), "b", True], ["b", 0, item(4), None, False]])]
    C["send_request"] = [[{"replies": P}, None] for P in ([[503, {}, {}], [503, {}, {}], [503, {}, {}], [200, {}, {}]], [[429, {"X-Orr-Wait": "1200"}, {}], [429, {}, {}], [200, {}, {}]], [[429, {"X-Orr-Wait": "8001"}, {}], [200, {}, {}]], [[409, {}, {"code": "E-LOCK"}], [409, {}, {"code": "E-STATE"}], [200, {}, {}]], [[503, {}, {}]] * 7, [[500, {}, {}], [200, {}, {}]], [[429, {"X-Orr-Wait": "8000"}, {}], [503, {}, {}], [409, {}, {"code": "E-LOCK"}], [503, {}, {}], [429, {}, {}], [200, {}, {}]])]
    for n, f in (("fetch_all", fetch_all), ("send_request", send)):
        for c in C[n]: c[1] = play(n, f, c[0])
    return C
def play(n, f, c):
    """Runs the two tasks that talk to a server."""
    log = []
    if n == "fetch_all":
        P = [list(p) for p in c["pages"]]
        def get(params):
            log.append(dict(params)); p = next((p for p in P if p[0] == params.get("cursor") and p[1] == params.get("skip", 0)), None)
            if p is None or len(log) > 20: raise RuntimeError("no such page")
            return {"items": p[2], "next": p[3], "more": p[4]}
        return [f(get), log]
    q = [tuple(x) for x in c["replies"]]; r = f(lambda: q.pop(0), lambda ms: log.append(ms)); return [r, log, len(c["replies"]) - len(q)]

HOW = " Raise ValueError when the handbook calls the input invalid or refuses it."
ASK = {
 "parse_line": "`parse_line(line: str) -> dict` reads one line of a Kestrel file. Keys: type, id, date (ISO text such as '2026-02-14'), amount (int in minor units), currency, memo (decoded)." + HOW,
 "posting_date": "`posting_date(day: str, kind: str) -> str` gives the day on which a Kestrel entry is posted. day and the result are ISO dates, kind is the type letter of the entry (D, W, F or A).",
 "valid_account": "`valid_account(text: str) -> bool` tells whether a Kestrel account number is right, check letter included.",
 "withdrawal_fee": "`withdrawal_fee(amount: int, tier: str, currency: str) -> int` gives the Kestrel withdrawal fee in minor units. amount is in minor units, tier is 'basic', 'plus' or 'house'.",
 "hash_total": "`hash_total(entries: list) -> int` gives the hash total for the trailer of a Kestrel file. entries is a list of [type letter, amount in minor units] in the order of the file, without header and trailer.",
 "find_repeats": "`find_repeats(entries: list) -> list` looks for repeated Kestrel entries. Each entry is a dict with id, date (ISO), amount, type, currency, memo; an id occurs at most twice. Return [number of entries that are kept, sorted list of the ids reported as conflicts].",
 "reverse_entry": "`reverse_entry(entry: dict, today: str) -> dict` makes the reversal of a Kestrel entry. entry has type, id, date (ISO), amount (int), currency, memo; the result has the same keys; today is an ISO date." + HOW.replace("the input invalid or refuses it", "it not possible"),
 "show_amount": "`show_amount(amount: int, currency: str) -> str` writes an amount in minor units the way Kestrel statements show it.",
 "sign_request": "`sign_request(method: str, path: str, body, time: int, secret: str) -> dict` returns the two signing headers of an Orrery request, both values as text. body is a dict or None.",
 "job_key": "`job_key(tenant: str, body: dict, time: int) -> str` makes the idempotency key of an Orrery request that creates a job.",
 "parse_duration": "`parse_duration(text: str) -> int` turns an Orrery duration into seconds." + HOW,
 "next_run": "`next_run(rule: str, now: int) -> int` gives the time of the next run of an Orrery repeat rule after now (seconds since 1970)." + HOW,
 "clean_label": "`clean_label(text: str) -> str` changes a label the way Orrery does before it is stored." + HOW,
 "run_order": "`run_order(jobs: list, now: int) -> list` gives the ids of queued Orrery jobs in the order in which they will run. A job is a dict with id, queued_at (seconds) and perhaps priority and class.",
 "valid_event": "`valid_event(header: str, body: str, secrets: list, now: int) -> bool` checks an Orrery webhook. header is the value of X-Orr-Hook, body the raw body as text (UTF-8), secrets the valid hook secrets.",
 "fetch_all": "`fetch_all(get) -> list` collects all items of an Orrery list. get(params: dict) asks for one page and returns a dict with items, next and more; params holds only the parameters that Orrery expects for that page.",
 "send_request": "`send_request(call, sleep) -> int` sends an Orrery request with retries. call() sends it once and returns (status: int, headers: dict, body: dict); sleep(ms) waits. Return the last status."}
PROMPT = "Write the file solution.py in the current folder with the Python function {ask} The rules stand in the company handbook of Halden Works; follow them exactly. Only the standard library. Do not write other files. When the file is written, reply only: done."

if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    C = cases(); ref = {"find_repeats": repeated, "reverse_entry": reverse, "show_amount": show, "sign_request": sign, "parse_duration": duration, "clean_label": label, "run_order": order, "send_request": send}
    assert set(C) == set(ASK); print(len(C), "tasks", sum(map(len, C.values())), "cases"); [print(n, str([x[1] for x in c])[:200]) for n, c in C.items()]
