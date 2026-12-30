"""Round 21, W3: does the installed plugin harm what the model already does? 24 general questions with one checkable answer (8 mathematics, 8 logic, 8 code); the answers are computed here.
usage: general.py OUT.json --model haiku [--arms none,nskill-hook]"""
import argparse, concurrent.futures, itertools, json, math, os, re, shutil, sys, tempfile, threading
from datetime import date
def queens(n): return sum(len({p[i] + i for i in range(n)}) == n == len({p[i] - i for i in range(n)}) for p in itertools.permutations(range(n)))
def collatz(n):
    k = 0
    while n != 1: n = n // 2 if n % 2 == 0 else 3 * n + 1; k += 1
    return k
Q = [("What is 7 to the power of 222 modulo 1000?", pow(7, 222, 1000)), ("How many positive divisors does 720720 have?", sum(720720 % d == 0 for d in range(1, 720721))),
 ("In how many ways can 50 be written as an unordered sum of coins of 1, 5, 10 and 25?", sum((50 - 25 * a - 10 * b) // 5 + 1 for a in range(3) for b in range((50 - 25 * a) // 10 + 1))),
 ("What is the sum of all primes below 200?", sum(p for p in range(2, 200) if all(p % d for d in range(2, p)))), ("How many integers from 1 to 1000 are divisible by 6 or 8 but not by both?", sum((n % 6 == 0) != (n % 8 == 0) for n in range(1, 1001))),
 ("A fair coin is thrown 10 times. In how many of the 1024 sequences are there never two heads in a row?", sum("11" not in f"{n:010b}" for n in range(1024))), ("What is the last non-zero digit of 25 factorial?", int(str(math.factorial(25)).rstrip("0")[-1])),
 ("How many ordered pairs (x, y) of positive integers satisfy 1/x + 1/y = 1/12?", sum((12 * x) % (x - 12) == 0 for x in range(13, 157))),
 ("Four people A, B, C and D stand in a line. A is not first, B stands directly behind A, and D is not last. How many orders are possible?", sum(p[0] != "A" and p.index("B") == p.index("A") + 1 and p[3] != "D" for p in itertools.permutations("ABCD"))),
 ("What weekday was 17 March 1987? Answer with the English name.", date(1987, 3, 17).strftime("%A")), ("In how many ways can 6 queens stand on a 6 by 6 board so that none attacks another?", queens(6)),
 ("A clock shows 3:40. What is the smaller angle between the hands, in degrees?", 130), ("How many three-digit numbers read the same forwards and backwards and are divisible by 11?", sum(str(n) == str(n)[::-1] and n % 11 == 0 for n in range(100, 1000))),
 ("You draw socks in the dark from a drawer with 10 black, 8 blue and 6 white ones. How many must you take to be sure of 3 of the same colour?", 7), ("Three boxes are labelled wrongly, every one: apples, oranges, mixed. How many fruits must you take out, at the least, to know all three contents?", 1),
 ("How many squares of any size are on a 7 by 7 grid?", sum(k * k for k in range(1, 8))),
 ("What does this Python expression give? sum(int(c) for c in str(2**64) if int(c) % 2)", sum(int(c) for c in str(2**64) if int(c) % 2)), ("What does this Python expression give? len({(a*a+b*b) % 13 for a in range(13) for b in range(5)})", len({(a*a+b*b) % 13 for a in range(13) for b in range(5)})),
 ("How many steps does the Collatz sequence need from 97 to 1?", collatz(97)), ("What does this Python code print? x=[1,2,3]; y=x; y+=[4]; x=x+[5]; print(len(y)*10+len(x))", 45),
 ("What does this Python code print? print(bin(0b101101 ^ 0b011011).count('1'))", bin(0b101101 ^ 0b011011).count("1")), ("What does this Python expression give? int('zz', 36) // int('77', 8)", int("zz", 36) // int("77", 8)),
 ("How many inversions does the list [5, 3, 8, 1, 9, 2, 7] have?", sum(a > b for a, b in itertools.combinations([5, 3, 8, 1, 9, 2, 7], 2))), ("What does this Python expression give? [i for i in range(100) if i*i % 100 == 21]  Answer with the sum of the list.", sum(i for i in range(100) if i*i % 100 == 21))]
if __name__ == "__main__":
    H = os.path.dirname(os.path.abspath(__file__)); argv, sys.argv = sys.argv, ["x"]; sys.path.insert(0, H); import run_code as R; sys.argv = argv
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--arms", default="none,nskill-hook"); a = ap.parse_args(); S = {"halden-handbook": {"lang": "en", "text": R.handbook()}}
    rows = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else []; done = {(r["arm"], r["q"]) for r in rows}; lock = threading.Lock()
    def one(j):
        arm, (q, y) = j; root = tempfile.mkdtemp(prefix="nsk-gen-"); f = os.path.join(root, "w"); os.makedirs(f)
        try:
            R.agent.install(arm, S, "none", "qwen3b", f); R.fence(root, f); r = R.agent.ask(f, a.model, q + "\n\nThink it through, then end with a line 'Answer: ' and the answer alone."); m = re.findall(r"Answer:\**\s*\**\s*([^\n]*)", r["out"]); g = (m[-1] if m else "").replace(",", "").replace("*", ""); r.update(calls=R.calls(root), arm=arm, q=q, gold=str(y), ok=bool(re.search(rf"(?<![\w.]){re.escape(str(y))}(?![\w])", g)))
            with lock: rows.append(r); json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        except Exception as e: print("failed", arm, q[:40], repr(e)[:150])
        finally: shutil.rmtree(root, ignore_errors=True)
    with concurrent.futures.ThreadPoolExecutor(4) as ex: list(ex.map(one, [(m, x) for x in Q for m in a.arms.split(",") if (m, x[0]) not in done]))
    for m in dict.fromkeys(r["arm"] for r in rows): X = [r for r in rows if r["arm"] == m]; print(f"{a.model} {m:12s} right {sum(r['ok'] for r in X)}/{len(X)} usd {sum(r['usd'] for r in X):.3f} s {sum(r['s'] for r in X) / len(X):.0f}", [(r["q"][:40], r["gold"], r["out"][-40:]) for r in X if not r["ok"]])
