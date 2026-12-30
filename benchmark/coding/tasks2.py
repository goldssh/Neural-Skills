"""Round 21, part W, fresh tasks written after the plugin was frozen: a third manual (tarn.txt) joins the same handbook."""
import datetime as D, math, random, re
R = random.Random(2121)
def read_bin(s):
    m = re.fullmatch(r"([A-H])(\d\d)[-.](\d\d)([a-f])", s)
    if not m or m[2] == "00" or m[3] == "00" or int(m[2]) > (24 if m[1] == "C" else 60): raise ValueError(s)
    return [m[1], int(m[2]), int(m[3]), m[4]]
def pick_order(B): return sorted(B, key=lambda b: (lambda h, a, s, t: (h == "H", h, a, s if a % 2 else -s, t))(*read_bin(b)))
def parcel_class(g, l, w, h, shape):
    if shape == "tube": h = w
    c = max(g, -(-l * w * h // 5000)); return ["light" if c <= 2000 else "medium" if c <= 15000 else "heavy", c]
def cartons(units, fragile):
    q, out = (3, 4) if fragile else (9, 10), []; fit = lambda u: next((n for n, s in (("S", 4), ("M", 10), ("L", 24), ("X", 60)) if u * q[1] <= s * q[0]), None)
    while fit(units) is None: out.append("X"); units -= 60 * q[0] // q[1]
    return out + [fit(units)]
def stock_count(shelf, returns, reserved, quarantine, now):
    n = shelf + sum(r["units"] for r in returns if r["checked"]) - sum(r["units"] for r in reserved if now - r["time"] <= 48 * 3600); return "0!" if n < 0 else str(n)
def order_size(demand, lead, layer, group, count):
    d = demand * lead; p = d + (0 if group == "Z" else max(5, -(-d // 3))); p = -(-p // layer) * layer; return 0 if count > p else -(-(2 * p - count) // layer) * layer
def batch_label(item, day):
    y, w, _ = D.date.fromisoformat(day).isocalendar(); a = item.lstrip("0") + "/" + f"{y % 100:02}{w:02}"; c = sum(int(x) * i for i, x in enumerate(a.replace("/", ""), 1)) % 11; return f"{a}/{'X' if c == 10 else c}"
def delivery_window(order):
    t = D.datetime.fromisoformat(order); d = t.date()
    def first(d, at):
        last = 12 * 60 if d.weekday() == 5 else 17 * 60; m = max(420, -(-at // 30) * 30); return m if m <= last and d.weekday() != 6 else None
    m = first(d, t.hour * 60 + t.minute + 240 + (t.second > 0)) if t.hour < 11 else None
    while m is None: d += D.timedelta(1); m = first(d, 0)
    return f"{d.isoformat()} {m // 60:02}:{m % 60:02}"
REF = dict(read_bin=read_bin, pick_order=pick_order, parcel_class=parcel_class, cartons=cartons, stock_count=stock_count, order_size=order_size, batch_label=batch_label, delivery_window=delivery_window)
def cases():
    C = {}
    def add(n, A):
        C[n] = []
        for a in A:
            try: v = REF[n](*a)
            except ValueError: v = "raises"
            C[n].append([list(a), v])
    b = lambda h=None: f"{h or R.choice('ABDEFGH')}{R.randint(1, 60):02}{R.choice('--.')}{R.randint(1, 40):02}{R.choice('abcdef')}"
    add("read_bin", [(x,) for x in ("A07-12c", "C24.01a", "C25-01a", "B60-99f", "B61-01a", "I01-01a", "A00-01a", "A01-00a", "a01-01a", "A01-01g", "H33.10b", "A1-01a")])
    add("pick_order", [([b() for _ in range(12)],), ([b("H") for _ in range(6)],), (["A02-01a", "A02-03b", "A02-03a", "A01-09c", "A01.02f"],), ([],)])
    add("parcel_class", [(1900, 300, 200, 100, "box"), (2000, 100, 100, 100, "box"), (2001, 100, 100, 100, "box"), (500, 1000, 90, 5, "tube"), (100, 251, 201, 211, "box"), (100, 1000, 300, 300, "box"), (15001, 1, 1, 1, "box"), (100, 1200, 250, 0, "tube")])
    add("cartons", [(u, f) for u in (3, 4, 9, 10, 21, 22, 45, 46, 54, 55, 100, 130) for f in (False, True)])
    now = 1772323200; r = lambda u, h: {"units": u, "time": now - int(h * 3600)}
    add("stock_count", [(10, [{"units": 3, "checked": True}, {"units": 5, "checked": False}], [r(4, 1), r(6, 49)], 7, now), (2, [], [r(3, 48)], 9, now), (2, [], [r(3, 48.1)], 0, now), (0, [], [], 5, now), (5, [], [r(5, 0)], 0, now)])
    add("order_size", [(7, 5, 12, "A", 40), (7, 5, 12, "A", 48), (7, 5, 12, "A", 49), (7, 5, 12, "Z", 30), (1, 3, 10, "B", 0), (40, 9, 25, "B", 101), (40, 9, 25, "Z", 376)])
    add("batch_label", [("0004711", "2026-01-01"), ("88", "2027-01-01"), ("000120", "2024-12-30"), ("9", "2026-07-15"), ("77310", "2026-03-02"), ("5", "2026-11-11"), ("1234", "2026-05-05")])
    add("delivery_window", [(x,) for x in ("2026-03-04T08:10", "2026-03-04T10:59", "2026-03-04T11:00", "2026-03-04T02:00", "2026-03-04T09:00", "2026-03-07T07:50", "2026-03-07T08:01", "2026-03-07T11:30", "2026-03-06T12:00", "2026-03-08T06:00")])
    return C
HOW = " Raise ValueError when the handbook calls the code invalid."
ASK = {"read_bin": "`read_bin(code: str) -> list` splits a Tarn bin code into [hall, aisle as int, shelf as int, slot]." + HOW, "pick_order": "`pick_order(codes: list) -> list` sorts Tarn bin codes in the order in which a picker walks past them; the codes themselves stay as they are written.",
 "parcel_class": "`parcel_class(grams: int, length: int, width: int, height: int, shape: str) -> list` gives [weight class, chargeable weight in grams] of a Tarn parcel. Sizes in millimetres; shape is 'box' or 'tube', and a tube has its diameter as width and any number as height.",
 "cartons": "`cartons(units: int, fragile: bool) -> list` gives the letters of the cartons for a Tarn order of that many units of space, in the order in which they are packed.",
 "stock_count": "`stock_count(shelf: int, returns: list, reserved: list, quarantine: int, now: int) -> str` gives the Tarn stock count as it is reported. returns holds dicts with units and checked (bool), reserved dicts with units and time (seconds); now is in seconds.",
 "order_size": "`order_size(demand: int, lead: int, layer: int, group: str, count: int) -> int` gives the units that Tarn orders now (0 for none). demand per day, lead time in days, layer is the units in a pallet layer, count the stock count.",
 "batch_label": "`batch_label(item: str, day: str) -> str` makes the Tarn batch label for an item number and an ISO date.",
 "delivery_window": "`delivery_window(order: str) -> str` gives the begin of the Tarn delivery window for an order time such as '2026-03-04T08:10', written as '2026-03-04 12:30'."}
if __name__ == "__main__":
    for n, c in cases().items(): print(n, [x[1] for x in c])
