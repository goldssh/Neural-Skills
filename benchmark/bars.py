"""Draws bars in pairs as an SVG, in the look of board.py: blue is Neural Skills, grey what it is compared with. usage: python benchmark/bars.py SPEC.json OUT.svg
SPEC: {"title", "series": [blue name, grey name], "panels": [{"title", "max": full width, "form": "{:g}%", "rows": [[name, small note, blue value, grey value]]}], "notes": [text], "comma": true for 0,5 instead of 0.5}"""
import json, sys, textwrap
from board import BG, INK, SOFT, LINE, BLUE, SERIF, WIDTH, escape, text

GREY, LEFT, ROOM = "#7a8494", 400, 1200 - 400 - 130


def bar(y, w, fill, tip):
    w = max(w, 4)
    return f'<path d="M{LEFT} {y:g}h{w - 4:g}q4 0 4 4v12q0 4 -4 4h{4 - w:g}z" fill="{fill}"><title>{escape(tip)}</title></path>'


def draw(spec):
    show = lambda p, v: p["form"].format(v).replace(".", "," if spec.get("comma") else ".")
    out, desc, y = [text(WIDTH / 2, 82, spec["title"], 44, weight=700)], [], 132
    for x, name, fill in zip((LEFT, LEFT + 60 + 11 * len(spec["series"][0])), spec["series"], (BLUE, GREY)):
        out += [f'<rect x="{x}" y="{y - 14}" width="16" height="16" rx="4" fill="{fill}"/>', text(x + 26, y, name, 19, weight=600, anchor="start")]
    y += 28
    for p in spec["panels"]:
        out += [f'<line x1="30" y1="{y}" x2="{WIDTH - 30}" y2="{y}" stroke="{LINE}"/>', text(42, y + 40, p["title"], 23, weight=700, anchor="start", font=SERIF)]
        y += 62
        for name, note, *values in p["rows"]:
            out += [text(42, y + 18, name, 19, weight=600, anchor="start"), text(42, y + 38, note, 14, SOFT, anchor="start")]
            for k, (v, who, fill) in enumerate(zip(values, spec["series"], (BLUE, GREY))):
                s = show(p, v)
                out += [bar(y + 22 * k, ROOM * v / p["max"], fill, f"{name}, {who}: {s}"), text(LEFT + max(4, ROOM * v / p["max"]) + 12, y + 22 * k + 16, s, 18, INK if k == 0 else SOFT, 700 if k == 0 else 400, anchor="start")]
            desc.append(f"{p['title']}, {name}: " + ", ".join(f"{w} {show(p, v)}" for w, v in zip(spec["series"], values)))
            y += 62
        y += 6
    y += 22
    for s in spec["notes"]:
        for l in textwrap.wrap(s, 150):
            out.append(text(42, y, l, 14, SOFT, anchor="start"))
            y += 20
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {y + 14}" role="img"><title>{escape(spec["title"])}</title><desc>{escape("; ".join(desc))}</desc>'
            f'<rect width="100%" height="100%" fill="{BG}"/>' + "".join(out) + "</svg>\n")


if __name__ == "__main__":
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(draw(json.load(open(sys.argv[1], encoding="utf-8"))))
