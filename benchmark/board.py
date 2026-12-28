"""Draws a results table as an SVG: black, one column (or more) framed in blue. usage: python benchmark/board.py SPEC.json OUT.svg
SPEC: {"title", "columns": [[bold, thin, small]], "framed": how many columns from the left, "rows": [{"name", "note", "cells": [text or [small, text, ...]]}], "notes": [text]}"""
import json, sys, textwrap
from xml.sax.saxutils import escape

BG, INK, SOFT, LINE, BLUE = "#000000", "#f5f7fa", "#9aa4b2", "#2b313a", "#3b82f6"
SANS, SERIF = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif", "Georgia, 'Times New Roman', serif"
LEFT, WIDTH, HEAD, TOP = 330, 1200, 120, 150


def text(x, y, s, size, fill=INK, weight=400, anchor="middle", font=SANS, style=""):
    return f'<text x="{x:g}" y="{y:g}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{" font-style=" + chr(34) + style + chr(34) if style else ""}>{escape(s)}</text>'


def draw(spec):
    n, out, y = len(spec["columns"]), [], TOP + HEAD
    w = (WIDTH - LEFT - 30) / n
    mid = lambda i: LEFT + w * (i + .5)
    out.append(text(WIDTH / 2, 88, spec["title"], 50, weight=700))
    for i, c in enumerate(spec["columns"]):
        for j, (s, size, fill, weight, style) in enumerate(((c[0], 23, INK, 700, ""), (c[1], 21, INK, 400, ""), (c[2], 15, SOFT, 400, "italic"))):
            if s:
                out.append(text(mid(i), TOP + 38 + 27 * j, s, size, fill, weight, font=SERIF, style=style))
    for r in spec["rows"]:
        cells = [c if isinstance(c, list) else ["", c] for c in r["cells"]]
        name, note = textwrap.wrap(r["name"], 27), textwrap.wrap(r["note"], 40)
        h = max(92, 24 * len(name) + 20 * len(note) + 36, *(34 * len(c) // 2 * (2 if c[0] else 1) + 30 for c in cells))
        out.append(f'<line x1="30" y1="{y:g}" x2="{WIDTH - 30}" y2="{y:g}" stroke="{LINE}"/>')
        top = y + h / 2 - (24 * len(name) + 20 * len(note)) / 2 + 17
        out += [text(42, top + 24 * k, s, 19, weight=600, anchor="start", font=SERIF) for k, s in enumerate(name)]
        out += [text(42, top + 24 * len(name) + 20 * k - 1, s, 15, SOFT, anchor="start", font=SERIF, style="italic") for k, s in enumerate(note)]
        for i, c in enumerate(cells):
            lines = [(s, 15, SOFT, 400) if k % 2 == 0 else (s, 24, INK if s != "—" else SOFT, 700 if i < spec["framed"] else 600) for k, s in enumerate(c) if s]
            yy = y + h / 2 - sum(20 if l[1] == 15 else 30 for l in lines) / 2
            for s, size, fill, weight in lines:
                yy += 20 if size == 15 else 30
                out.append(text(mid(i), yy - 6, s, size, fill, weight))
        y += h
    out.append(f'<rect x="{LEFT}" y="{TOP}" width="{w * spec["framed"]:g}" height="{y - TOP:g}" rx="14" fill="none" stroke="{BLUE}" stroke-width="3"/>')
    y += 44
    for k, s in enumerate(spec["notes"]):
        for j, l in enumerate(textwrap.wrap(s, 118)):
            out.append(text(LEFT, y, (f"{k + 1}. " if j == 0 else "    ") + l, 14, SOFT, anchor="start"))
            y += 20
    desc = "; ".join(f"{r['name']}: " + ", ".join(" ".join(filter(None, c[:2])) + " " + " ".join(x for x in (v if isinstance(v, list) else [v]) if x) for c, v in zip(spec["columns"], r["cells"])) for r in spec["rows"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {y + 24:g}" role="img"><title>{escape(spec["title"])}</title><desc>{escape(desc)}</desc>'
            f'<rect width="100%" height="100%" fill="{BG}"/>' + "".join(out) + "</svg>\n")


if __name__ == "__main__":
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(draw(json.load(open(sys.argv[1], encoding="utf-8"))))
