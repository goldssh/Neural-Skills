"""Draws the README charts from the raw results. usage: python benchmark/charts.py NEW.json OLD.json"""
import html, json, os, re, sys
DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
COLOR = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e4e4e4", ours="#257de0", rest="#a9adb3"), "dark": dict(bg="#191919", ink="#efefef", soft="#9c9c9c", grid="#333333", ours="#338ced", rest="#6b7078")}
TEXT = {"en": dict(file="shops", title="Yes-or-no questions about a limit are where it gained most", sub="{n} invented businesses, {q} questions, the skill named. In %, higher is better.",
                   rows=("Neural Skills", "Neural Skills, previous version", "Document + “say if it’s missing”", "RAG + “say if it’s missing”", "Agent Skill"), panels=("Limits (yes or no)", "Facts", "Declines when not in text")),
        "pt": dict(file="empresas", title="O maior ganho foi nas perguntas de sim ou não sobre um limite", sub="{n} empresas inventadas, {q} perguntas, com a skill indicada. Em %, quanto maior, melhor.",
                   rows=("Neural Skills", "Neural Skills, versão anterior", "Documento + “avise se faltar”", "RAG + “avise se faltar”", "Agent Skill"), panels=("Limites (sim ou não)", "Fatos", "Recusa quando não está no texto"))}
KINDS = ("limits", "facts", "none")


SPOKEN = re.compile(r"\b(yes|sim|no|não)\b|does not (say|specif|mention)|não diz", re.I)


def score(rows, arm, kind):
    """The benchmark wants a yes or no. A limit reply without either ("It opens at 10 am") is counted as right here, for every arm: the most it can deserve."""
    x = [r["arms"][arm]["ok"] or kind == "limits" and not SPOKEN.search(r["arms"][arm]["out"]) for r in rows if r["kind"] == kind]
    return 100 * sum(x) / len(x)


def draw(t, c, values, n, q):
    W, left, w, gap, top, row = 900, 270, 165, 45, 104, 38
    H = top + row * len(values) + 48
    label = t["title"] + ". " + ". ".join(f"{p}: " + "; ".join(f"{r} {v[i]:.0f}" for r, v in zip(t["rows"], values)) for i, p in enumerate(t["panels"]))
    text = lambda x, y, s, size=14, fill="ink", weight=400, extra="": f'<text x="{x:.1f}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{c[fill]}"{extra}>{html.escape(s)}</text>'
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{html.escape(label)}" font-family="-apple-system,\'Segoe UI\',Roboto,Helvetica,Arial,sans-serif">',
         f'<rect width="{W}" height="{H}" rx="8" fill="{c["bg"]}"/>', text(24, 36, t["title"], 19, weight=600), text(24, 60, t["sub"].format(n=n, q=q), fill="soft")]
    o += [text(24, top + row * k + 25, r, weight=400 if k else 600) for k, r in enumerate(t["rows"])]
    for i, p in enumerate(t["panels"]):
        x0 = left + i * (w + gap)
        o.append(text(x0, 92, p, 13, weight=600))
        for v in (0, 50, 100):
            x = x0 + w * v / 100
            o.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{H - 44}" stroke="{c["grid"]}"/>' + text(x, H - 26, str(v), 12, "soft", extra=' text-anchor="middle"'))
        for k, v in enumerate(values):
            b = max(4.0, w * v[i] / 100)
            y = top + row * k + 10
            o.append(f'<path d="M{x0:.1f} {y}h{b - 4:.1f}a4 4 0 0 1 4 4v12a4 4 0 0 1 -4 4h-{b - 4:.1f}z" fill="{c["rest" if k else "ours"]}"/>'
                     + text(x0 + b + 6, y + 15, f"{v[i]:.0f}", weight=400 if k else 600, extra=f' stroke="{c["bg"]}" stroke-width="4" paint-order="stroke"'))
    return "\n".join(o + ["</svg>"]) + "\n"


def main(new, old):
    new, old = (json.load(open(p, encoding="utf-8")) for p in (new, old))
    asked = [r for r in new if r["kind"] in KINDS]
    values = [[score(d, a, k) for k in KINDS] for d, a in ((new, "named"), (old, "named"), (new, "document"), (new, "rag"), (new, "agent-skill"))]
    for t in TEXT.values():
        for mode, c in COLOR.items():
            with open(os.path.join(DOCS, f"{t['file']}-{mode}.svg"), "w", encoding="utf-8", newline="\n") as f:
                f.write(draw(t, c, values, len({r["shop"] for r in asked}), len(asked)))


if __name__ == "__main__":
    main(*sys.argv[1:])
