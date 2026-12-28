"""Questions written by other people: draws a set from SQuAD 2.0 (Rajpurkar et al., 2018, CC BY-SA 4.0) in the format of run.py. The draw is fixed by the seed, nobody picks a question.
Its unanswerable questions were written to look answerable. usage: python benchmark/squad.py dev-v2.0.json OUT.json [ARTICLES] [PARAGRAPHS] [QUESTIONS OF EACH KIND]
Download: https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"""
import json, random, re, sys


def draw(data, articles=10, paragraphs=12, each=10, seed=2026):
    rnd, out = random.Random(seed), {}
    for a in rnd.sample([a for a in data if len(a["paragraphs"]) >= paragraphs], articles):
        title, ps = a["title"].replace("_", " "), a["paragraphs"][:paragraphs]
        name = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]
        qas = [q for p in ps for q in p["qas"]]
        yes, no = [q for q in qas if not q["is_impossible"]], [q for q in qas if q["is_impossible"]]
        # any of the answers people marked, as whole words
        gold = lambda q: "|".join(r"(?<!\w)%s(?!\w)" % re.escape(t) for t in sorted({x["text"].strip() for x in q["answers"]}))
        out[name] = {"lang": "en", "text": title + "\n\n" + "\n\n".join(" ".join(p["context"].split()) for p in ps) + "\n",
                     "facts": [[q["question"].strip(), gold(q)] for q in rnd.sample(yes, min(each, len(yes)))], "yes": [], "no": [],
                     "none": [q["question"].strip() for q in rnd.sample(no, min(each, len(no)))]}
    return out


if __name__ == "__main__":
    S = draw(json.load(open(sys.argv[1], encoding="utf-8"))["data"], *map(int, sys.argv[3:]))
    json.dump(S, open(sys.argv[2], "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    print({n: (len(d["text"].split()), len(d["facts"]), len(d["none"])) for n, d in S.items()})
