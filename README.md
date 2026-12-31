# Neural Skills

**English** | [Português](README.pt-BR.md)

**Turn a text file into a skill that your local model can install, use and remove. Name the skill, and it tells you when the answer is not in the text.**

![Status: experimental](https://img.shields.io/badge/status-experimental-orange) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Model: Qwen2.5-3B](https://img.shields.io/badge/model-Qwen2.5--3B-blue) [![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE)

You write a `.txt`. The compiler builds a `.nskill` package of a few dozen KB. The runtime uses it with a 3-billion-parameter model on an 8 GB graphics card, with no internet after setup. A long text can also become a [plugin for Claude Code](#in-claude-code-with-large-models).

```console
> python -m nskills ask bike-shop.nskill --skill bike-shop -q "How much does a full tune-up cost?"
80 dollars

> python -m nskills ask bike-shop.nskill --skill bike-shop -q "Does the shop take credit cards?"
The source does not say.
```

Real answers from the [example](examples/bike-shop.txt) in this repository. The text never mentions cards.

## Results

### Every model tested

![Every model tested, right answers, Neural Skills against an ordinary Agent Skill. Qwen 3B: 90.1 and 83.1%; encyclopedia: 71.9 and 41.1%. Haiku 5.5: 90.5 and 87.5%. Sonnet 5.5: 93.5 and 94.5%. Opus 5.5: 95.5 and 96%. GPT-6 Luna: 88 and 86%. Newest test: Haiku 83.8 and 72.7, Sonnet 85.9 and 90.9, Opus 89.9 and 92.9%. Cost of 100 questions: $0.07 and 0.15, 1.14 and 2.01, 2.35 and 3.49](docs/models-en.svg)

- **Small local model: more right answers.** In seven tests with unseen short texts, 997 of 1,106 against 919 for the Agent Skill: +7.1 points (95% interval +4.7 to +9.4).
- **Claude: about as many right answers for roughly half to two thirds of the price**, and faster. More right answers are shown only on Haiku. In the newest test Sonnet and Opus got slightly fewer.
- **GPT: too early to tell.** One small test after a repair, a loss before it. Gemini was not tested.

### On a small local model

![On a small local model, all questions of 10 short texts: Neural Skills 93.3%, Agent Skill 78.0%, best RAG 76.7%. Encyclopedia: 71.9, 41.1 and 57.2%](docs/local-en.svg)

**It gets more right than the Agent Skill and than RAG, on short texts and on encyclopedia articles.** The gain comes from two things:

- **Applying rules** ("can I cancel 2 days before?" when the text says "up to 5 days before"): 88% against 58%.
- **Saying that the text does not answer**, instead of making something up: on the encyclopedia, 74% against 15% for the Agent Skill and 48% for RAG.

| Neural Skills minus the rival | Agent Skill | best RAG |
|---|---|---|
| 150 questions on short texts (95% interval) | **+15.3** (+10.7 to +20.0) | **+16.7** (+12.0 to +22.0) |
| 150 other questions, on 10 newer short texts | **+6.0** (+2.7 to +9.3) | **+13.3** (+6.7 to +20.7) |
| 150 more, on 10 other short texts | +6.7 (−0.7 to +14.7) | **+10.7** (+3.3 to +18.7) |
| 150 more | **+8.0** (+2.7 to +14.0) | **+11.3** (+6.0 to +16.7) |
| 150 more | +2.7 (−3.3 to +9.3) | **+7.3** (+1.3 to +12.7) |
| 150 more | +4.0 (−0.7 to +7.3) | **+8.7** (+4.0 to +14.0) |
| 206 more, the newest | **+6.8** (+0.5 to +13.1) | not measured |
| **All seven tests on short texts together** | **+7.1** (+4.7 to +9.4) | **+11.6** (+8.9 to +14.2) |
| 800 questions on 40 encyclopedia articles | **+30.8** (+27.4 to +34.1) | **+14.6** (+11.1 to +18.0) |

What to know about this test:

- **The gain depends on the texts.** The lead over the Agent Skill was between 2.7 and 15.3 points, and in three of the seven tests on short texts it could be chance. The program changed a little between the tests.
- **It refuses too often.** In the newest test it said "the source does not say" to 18 of 170 questions that the text answers; the Agent Skill did so 3 times. In return it made nothing up in 36 questions without an answer, against 3 times.
- **Finding a fact that is in the text is not a strength.** On the first 10 short texts it ties with the Agent Skill (94% each), and on the encyclopedia too (70% against 68%). On the next two groups of short texts the Agent Skill found more: 99 of 100 facts against 94.
- The 10 short texts and their questions were written by the same AI that helped build the project. The encyclopedia questions (SQuAD 2.0) were written by other people.
- The detector was trained on other SQuAD articles, so the encyclopedia is a kind of text it has practised on. On a different kind of prose the gain may be smaller. No article is shared between training and test. Two of the 800 questions also appear in training, about other articles; without all the questions that resemble a training one, the gain over RAG stays (+15.4) and the gain over the Agent Skill falls to +25.1.
- **Correction:** versions of this page before 29 December 2026 showed the Agent Skill far lower, because our test gave it instructions that confused the small model. Those numbers are withdrawn.

### In Claude Code, with large models

A long text can also become a **plugin for Claude Code**: the passages that fit arrive together with your question. No graphics card is needed, and the plugin is ready in about a second.

```
python -m nskills export manual.txt manual-plugin --hook
claude --plugin-dir manual-plugin
```

**On questions that need two passages, the small Haiku gets many more right with it than with an Agent Skill. On other questions it gets about as many right, at a lower cost. On [programming tasks](#programming-tasks) it saves nothing.**

| 200 two-passage questions | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| **Neural Skills plugin** | **88.5% · $0.08** | **90% · $1.33** | **94% · $2.83** |
| Agent Skill with search | 73% · $0.14 | 87% · $1.96 | 94.5% · $3.63 |
| Difference (95% interval) | **+15.5** (+9.0 to +22.0) | +3.0 (−1.0 to +7.5) | −0.5 (−3.5 to +2.5) |

| 200 ordinary questions | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| **Neural Skills plugin** | **90.5% · $0.07** | **93.5% · $1.14** | **95.5% · $2.35** |
| Agent Skill with an index | 87.5% · $0.15 | 94.5% · $2.01 | 96% · $3.49 |
| Agent Skill with search | 86% · $0.16 | 92.5% · $2.29 | 96% · $4.05 |

The second number is the cost of 100 questions.

- **Only the gain on Haiku is proven.** On Sonnet and Opus the difference could be chance: read it as a tie, at 22 to 43% less cost than the cheapest Agent Skill.
- **What changed in this version:** the search used to fill every place with passages about one of the two things asked. Now each passage chosen makes room for what is still missing. In the test before this one, the plugin was 7 points behind on Sonnet and 3 on Opus.
- **100% is out of reach here.** In the test before this one, 5 of 100 two-passage questions were missed by every model and method. Several of the expected answers are themselves wrong.
- **The first question is where most of the saving comes from** if your alternative is the whole text inside SKILL.md: later questions cost almost the same on Sonnet and Opus. We measured that with the previous version of the plugin only.
- **Only tested with English texts here.** The Portuguese version of the plugin has the same rules, but was not measured on large models.
- **The plugin now leaves unrelated messages alone:** on 7 long texts it had never seen, it attached passages to 2.3% of them (1 in 43), against 30% for the version before. General knowledge questions slip through more often (3.7%) than programming requests (0.2%). Once a conversation has been about your text it is less strict: 7%.
- **The price:** it stays silent on 8% of the first questions that are about the text, and on 35% in a very broad text (35 encyclopedia articles in one). The agent then opens the skill by itself: in 30 such questions Haiku did so every time and got 25 right, against 24 with the version before, but took about 2 seconds longer. (The prompts named the text, which makes this easier than in real use.)
- **Correction:** this page used to say 1 in 7 unrelated messages. That came from two texts only; on more texts the old version let through 15 to 80%.
- These tables were measured before the plugin learned to treat tasks unlike questions. 392 of the 400 questions still get exactly the same passages; the other 8 have no question mark and now get more. With the stricter plugin below, 9 of the 400 would get nothing if they opened a conversation.
- **Newest test, with the stricter plugin and two unseen long texts, one of them invented so that no model knows it by heart** (99 questions, against an Agent Skill with search): Haiku 83 against 72, Sonnet 85 against 90, Opus 89 against 92, at 41 to 47% less cost. All three together: +1.0 (−3.4 to +5.1). Our bar was a lower end above −3, so **this test missed it**: on Sonnet and Opus expect about as many right answers or slightly fewer, for about half the price.
- **GPT, first look** (gpt-6-luna in Codex, `nskills export` without `--hook`): on the same questions 57 right against 68 for the Agent Skill. Often it opened the skill and did not run its search. The export now tells it to; on 50 new questions it got 44 right, against 41 with the old export and 43 with the Agent Skill. These differences could be chance. Gemini was not tested.
- The questions were written by other people. Costs are the estimate Claude Code prints, with 10 questions per conversation.

#### Programming tasks

25 small functions to write in Python, each following rules that stand only in a 58,000-character company handbook. The code was run on hidden cases.

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| Tasks right: plugin, and both Agent Skills | all | all | all |
| Cost of the plugin against the cheapest Agent Skill | **17% more** | **6% more** | **6% more** |

**No advantage in quality, and our goal of 15% less cost was missed.** The tasks turned out too easy to tell the methods apart: without the handbook Haiku got none right; with it, every method got them all. The plugin did need fewer tool calls (1.5 to 1.8 per task instead of 3.8 to 5.0), and was 13 to 25% faster on Sonnet and Opus, but slower on Haiku. With 25 tasks in one long conversation it saved nothing either. On Haiku the count is for the 8 tasks that were new to the plugin. The tasks were written by the same AI as the project, and three of them could be read in two ways, so both readings count. [Tasks and results](benchmark/coding).

#### Full tables, one per model

![In Claude Code, Haiku 5.5](docs/agent-haiku-en.svg)

![In Claude Code, Sonnet 5.5](docs/agent-sonnet-en.svg)

![In Claude Code, Opus 5.5](docs/agent-opus-en.svg)

### What got better

![This version against the one before, small local model. Skill named: 86.4 and 82.5%. Not named: 83 and 74.3%. Applying a rule: 76.7 and 70%. Encyclopedia: 71.9 and 63.5%. Comparing two texts: 48.1 and 4%. Unrelated messages that got passages from the plugin: 2.3 and 30.4%. Everyday questions that woke a skill: 3.3 and 6.7%](docs/improvement-en.svg)

On 206 unseen questions about 10 new texts, this version got more right than the one that was here before: **+3.9 points with the skill named** (95% interval +1.9 to +6.4) and **+8.7 without naming it** (+4.4 to +13.6). For the plugin on Claude, what is shown to be better is that it leaves unrelated messages alone; the two versions were not asked the same questions, so there is no figure for right answers.

#### Every version, same questions

![Every version on 150 unseen questions. Applies the rule: 88.3% now, 86.7% in the previous version, 33.3% in the two before. Without naming the skill: 88.3, 73.3, 21.7 and 10.0%. Admits it is not in the text without naming the skill: 90, 80, 65 and 10%. Everyday questions that wake a skill: 4, 5, 4 and 0 of 40](docs/versions-en.svg)

This chart was made before the present way of choosing a skill by itself; for that, see [below](#asking-without-naming-the-skill-experimental). The previous version was tested with packages made by the new compiler; the two older ones with packages made by their own.

What this version adds:

- **A new detector** that decides whether the text answers the question: on the encyclopedia, 71.9% right against 63.5% before.
- **Far fewer interruptions** when no skill is named: 2 of 200 everyday questions wake a skill, instead of 20 (later checks: 4 of 200, 2 of 60 and 2 of 60), with [as many right answers as before](#asking-without-naming-the-skill-experimental).
- **More rules compared by code**: guarantees, "every 60 days", "under 7 may not", exceptions, and opening hours.
- **Comparisons of two texts** ("which is cheaper, A or B?", local model, no skill named): each half is asked of its own text, and the reply gives both facts, without saying which is more. Works in part: on two unread sets both facts were right in 15 of 25 and 11 of 29 (1 of 25 before). A wording it does not know gets "The source does not say", and 3 of the 54 replies gave a wrong or misleading figure.
- **The compiler** accepts short texts that it used to refuse.
- **The Claude Code plugin** finds both passages when a question needs two.

On an earlier set of 150 short questions the gain with the skill named was only one question.

### Asking without naming the skill (experimental)

If you do not say which skill you want, the runtime first decides whether the question is about one of your texts at all. If it is, it reads the 4 closest ones and answers with the one that holds the answer. If several do, each gives its own, with its name in front.

```console
> python -m nskills ask barbearia.nskill petshop.nskill -q "Quanto tempo leva?"
petshop: O serviço leva cerca de duas horas.
barbearia: Meia hora.
```

(The question is "How long does it take?". The pet shop says about two hours; the barber shop says half an hour.)

Measured with 10 new skills installed, 150 questions about them, and 200 everyday questions that people really typed:

| | now | old way of choosing |
|---|---|---|
| everyday questions that woke a skill (goal: 5 at most) | **2 of 200** | 20 of 200 |
| the text has the answer: right | 95 of 110 | 95 of 110 |
| the text has no answer: a skill says so | 37 of 40 | 36 of 40 |
| all 150 questions | 88.0% | 87.3% |

With the skill named, the same questions got 90.7%, so choosing by itself costs 2.7 points (goal: 3 at most). **All five goals of this test were met, some of them narrowly.** The gain is in the everyday questions; in right answers it is a tie with the old way.

- **Questions by other people:** 104 first messages to two public offices (Doc2Dial) all reached a skill, 98 of them the right document. With those texts installed, 1.5 and 3% of the everyday questions woke a skill.
- **It still goes wrong when a question hides its subject.** "What happens if I am out?" was meant for the veg box and went to the theatre group. "Who directs?" was answered by the plain model.
- When the plain model answers, the program marks the reply as `NOT FROM YOUR TEXTS`. The mark goes to the error output, so a script that reads only the answer does not see it.

Use `--skill NAME` whenever you know which one you want. With `--only-skills`, the program says that no skill fits instead of answering from memory.

### In research: learning a procedure

Can the model learn a rule instead of looking it up? We gave it the text of a rule and 4 solved examples. It wrote 192 small programs, and the examples picked the right one. On two rules it had never seen, with 180 questions:

| | right |
|---|---|
| the program, run directly | **100%** |
| a trained adapter, **without the text** | **85.8%** |
| the model reading the text | 62.8% |
| the text plus the same 4 examples | 32.2% |
| an adapter trained on the 4 examples only | 9.4% |

These were two short arithmetic rules, written by the author of the method. **This is not in the program yet.**

## How it works

```mermaid
flowchart LR
    A[Text .txt] --> B[Compiler]
    B --> C[.nskill package]
    C --> D[Runtime]
    Q[Question] --> D
    D --> E{"Does the text answer it?"}
    E -->|yes| F[Answer]
    E -->|no| G["The source does not say."]
```

- **Compiler:** reads the text, separates its statements, and builds a selector and a self-test. No weights are trained per document.
- **Prepared context:** the document is kept as a precomputed attention state, together with the 8 sentences closest to the question. This is where the facts come from.
- **Neural detector:** a 23 MB adapter, shared by all skills, decides whether the text answers the question.
- **The model is never changed:** skills are added beside it while they work, and nothing is written into its weights.
- **Safe packages:** a `.nskill` holds data only, no code. Size, contents and checksums are checked before anything is installed. Checksums reveal damage, not forgery; a signature shows which key made the package.

## Installation

You need Python 3.12 or newer and an NVIDIA card with 8 GB. Tested on Windows 11 (Python 3.12) and on Ubuntu under WSL 2 (Python 3.14), both on the same computer.

```
git clone https://github.com/goldssh/Neural-Skills.git
cd Neural-Skills
python install.py
.venv\Scripts\activate
```

On Linux, activate with `source .venv/bin/activate`. The installer keeps everything inside the folder and downloads about 7 GB of models; run it again if it stops halfway.

Only want the Claude Code plugin? Skip the installation: `export` needs Python and nothing else. [What works with what](docs/COMPATIBILITY.md).

## Usage

```
python -m nskills compile examples/bike-shop.txt bike-shop.nskill --name bike-shop
python -m nskills ask bike-shop.nskill --skill bike-shop -q "How much does a full tune-up cost?"
```

| command | what it does |
|---|---|
| `compile TEXT OUTPUT --name NAME` | builds the package |
| `ask PACKAGE... --skill NAME -q "QUESTION"` | asks a question; without `--skill`, it picks by itself (see [above](#asking-without-naming-the-skill-experimental)), and `--only-skills` keeps it from answering from memory; without `-q`, the model stays loaded and answers one question per line |
| `export TEXT-OR-PACKAGE FOLDER --hook` | makes a Claude Code plugin from a long text (above 6,000 characters); run it on the kind of system that will use it; without `--hook`, an ordinary skill folder |
| `verify PACKAGE` | checks that the package is intact and says who signed it, if anyone |
| `key FILE`, `sign PACKAGE FILE` | optional: make a private key and sign a package with it (needs `pip install cryptography`) |
| `inspect PACKAGE` | shows the package's data |
| `validate PACKAGE` | runs the full self-test |

- **Compiling** takes about 2 minutes per document (median 128 s, maximum 213 s), plus loading the model.
- **Every command loads the model**, which took from 17 seconds to 1 minute here. For several questions, use `ask` without `-q`.

Tests, after downloading the models (they do not use the graphics card and take about 5 to 10 minutes):

```
python -m pytest tests -q
```

## Limitations

- The facts come from the **context**, not from learning in the weights. The neural part is the detector. Teaching the facts to the weights is still research. In development, on 3 documents, a trained adapter without the text answered 71% of 42 new questions, against 17% for the plain model. But it declined only 14% of the questions with no answer, and it made replies worse when the text was there. So it is off.
- Tested for use with **Qwen2.5-3B-Instruct** only, on one 8 GB card, with one seed. It does not work with just any model.
- There has been no independent evaluation. The rules and scoring were written by the same AI that helped build the project, and so were the questions about the short texts. The SQuAD and HotpotQA questions were written by other people.
- Documents of up to 3,500 tokens were evaluated. One text of 8,300 tokens was tried as well. Above 9,000 tokens only the three nearest passages are read, and a message with two separate questions often gets only one answer (both answered in 6 of 24).
- The detector sometimes denies a fact that is in the text, above all in encyclopedia prose.
- The small model can still reason badly. Hours, days, simple maximums and minimums are now compared by code. Anything else, such as "Can a 16 year old train without a coach?", is still up to the model.
- The self-test (`validate`) used to reject many good packages. With the new rule, 54 of 60 earlier packages pass instead of 36. Of 10 good packages it passed 8, and it rejected all 20 whose text was swapped or half missing. **But 3 of 10 packages with every number changed still passed**, so check important numbers yourself. With fewer than 12 questions it proves little; the report then shows `selfcheck_conclusive: false`.
- English and Portuguese only.

Some code comments mention research files (`src/...`, `PILOT...`) that are not part of this repository.

## Licenses

Copyright (c) 2026 goldssh. The code, charts and documentation are under **[CC BY-NC-SA 4.0](LICENSE)**. In short:

- **You may** use, study, modify and share it, giving credit and saying what you changed.
- **You may not** use it commercially.
- **If you share a modified version**, it must carry the same license.

The source is available for non-commercial use. The full text in [LICENSE](LICENSE) is what counts. These parts have their own licenses:

- `nskills/detector/` is derived from Qwen2.5-3B-Instruct and follows the **Qwen Research License**, for non-commercial use only. The text is in `nskills/detector/LICENSE`.
- `nskills/about.json` was fitted on the inner states of Qwen2.5-3B-Instruct and follows the same **Qwen Research License**.
- The sets `squad2.json` and `agent-*.json` in `benchmark/` hold text and questions of SQuAD 2.0 and HotpotQA, both under **CC BY-SA 4.0**, cut and rearranged. So do `articles40.json` and the results made from it.
- The detector was trained on **SQuAD 2.0** (CC BY-SA 4.0) and on 250 manuals, skills and text files of programs on the author's machine. About four in five are MIT or Apache 2.0. **The others have no license we could find, or a copyleft one, or all rights reserved.** Those texts are not distributed here, and whether they bind the weights is an open legal question.
- The downloaded models follow their own licenses: Qwen Research License (Qwen2.5-3B) and MIT (multilingual-e5-small).

Part by part, with sources: [docs/LICENSES.md](docs/LICENSES.md).

Built with Qwen.
