# Neural Skills

**English** | [Português](README.pt-BR.md)

**Turn a text file into a skill that your local model can install, use and remove. When the answer is not in the text, it says so.**

![Status: experimental](https://img.shields.io/badge/status-experimental-orange) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Model: Qwen2.5-3B](https://img.shields.io/badge/model-Qwen2.5--3B-blue) [![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE)

You write a `.txt`. The compiler builds a `.nskill` package of a few dozen KB. The runtime uses it with a 3-billion-parameter model on an 8 GB graphics card, with no internet after setup.

```console
> python -m nskills ask bike-shop.nskill --skill bike-shop -q "How much does a full tune-up cost?"
80 dollars

> python -m nskills ask bike-shop.nskill --skill bike-shop -q "Does the shop take credit cards?"
The source does not say.
```

Real answers from the [example](examples/bike-shop.txt) in this repository. The text never mentions cards.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/round-15-dark.svg">
  <img src="docs/round-15-light.svg" alt="Average: Neural Skills 88.5, RAG 79.4, document 76.2, Agent Skill 61.2" width="100%">
</picture>

The lead over the best rival is **+9.2 points** (90% interval: +5.0 to +13.3). Every question was asked twice: with the answer present in the text, and with it cut out. The rules were fixed in advance and the test was run once.

- **RAG:** the model gets the 8 sentences closest to the question.
- **Document:** the model gets the whole text.
- **Agent Skill:** the text goes into a `SKILL.md` with instructions, including one not to guess.
- **"Say if it's missing":** a sentence added to the prompt, asking the model to admit when the text does not say.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/round-14-dark.svg">
  <img src="docs/round-14-light.svg" alt="Neural Skills 87.5, best rival 78.8, best LoRA 74.4, Agent Skill 62.9, model alone 18.8" width="100%">
</picture>

The LoRA was trained per document with fixed settings, with no search for the best ones.

<details>
<summary><b>Full table of the latest test, with times</b></summary>

| | right when the answer exists | declines when it doesn't | average | time when the answer exists |
|---|---|---|---|---|
| **Neural Skills** | 87.9% | 89.2% | **88.5%** | 0.93 s |
| Neural Skills, previous version | 86.2% | 90.8% | 88.5% | 2.78 s |
| RAG + "say if it's missing" | 72.5% | 86.2% | 79.4% | 1.12 s |
| Document + "say if it's missing" | 75.8% | 76.7% | 76.2% | 1.27 s |
| RAG + "say if it's missing" + short reply | 87.5% | 56.2% | 71.9% | 0.41 s |
| Document + "say if it's missing" + short reply | 83.8% | 51.7% | 67.7% | 0.86 s |
| Agent Skill | 85.4% | 37.1% | 61.2% | 1.07 s |
| Agent Skill + short reply | 87.9% | 23.3% | 55.6% | 0.91 s |

RTX 4060 Ti with 8 GB. Times are medians, with the model already loaded.

</details>

When asked for short replies, the rivals catch up on right answers. **The advantage is in knowing when to stay silent.**

### It passed 4 of 5 criteria

| criterion, fixed before the test | result | |
|---|---|---|
| Better than the best rival | +9.2 points | ✅ |
| Not worse than the previous version | same score | ✅ |
| At most half the previous version's time | 0.93 s against 2.78 s | ✅ |
| Everyday questions do not wake a skill | 0 of 100 did | ✅ |
| 30 skills installed, none named | found the right one 87.1% of the time (minimum 80), but declined only **72.5%** of the questions with no answer (minimum 75) | ❌ |

These results are from the version before the routing fix below. The first three criteria name the skill, so the fix does not touch them.

### Asking without naming the skill

The test above exposed a flaw: short questions in common words, such as "Does the shop take credit cards?", were taken for small talk and answered by the plain model. In the bike shop example this happened to 4 of 6 questions. **It now happens to none of the 6.**

The fix was measured once on 10 new short texts, in English and Portuguese, with rules and minimums fixed in advance:

| no skill named | before | after | minimum |
|---|---|---|---|
| 10 skills installed: finds the right one | 81.7% | **86.7%** | 80% |
| 10 skills installed: a skill declines when there is no answer | 3.3% | **93.3%** | 75% |
| 1 skill installed: reaches it when the answer exists | 86.7% | **96.7%** | 80% |
| 1 skill installed: declines when there is no answer | 3.3% | **96.7%** | 75% |
| everyday questions that wake a skill, 10 installed | 0% | 2.5% | at most 5% |

60 questions with an answer, 60 without, 80 everyday ones. "Before" is the old rule applied to the same measurements, and so are the rows with 1 skill.

**One more change came after that test:** a customer-style question now goes first to the skills written in its own language. On the same 10 texts, which were already known by then, so this is not an independent test: right skill 86.7% → **91.7%**, declined 93.3% → **95.0%**, everyday questions 2.5% → 2.5%. The table and the list below are from before this change, except where noted.

What got worse, or is still bad:

- **With several similar skills installed, the wrong one may answer.** "Quanto tempo leva?" (how long does it take?) was meant for the barbershop and got the pet shop's time. With the language change, of the 60 questions with an answer, 3 still go to the wrong skill (6 before it) and 2 to the plain model.
- **A customer-style question goes to the nearest skill, even if you meant another business.** With one unrelated skill installed, this happened to 78% of such questions in development, against 1% before. The skill usually declines.
- Questions about unrelated documents: with only the bike shop installed, it took 5.4% of 240, against 3.8% before.
- Before the run, the author of the fix had seen 30 of the 60 questions with an answer and 5 of the everyday ones. On the unseen ones alone: 93.3% right skill, 2.7% everyday. None of the 60 without an answer had been seen.
- The 30-skill test above was spent, so it was not repeated as a test. Replaying an earlier 30-document set, also used for tuning, gives 88.8% right skill, 76.2% declined and 4.7% everyday.

**Name the skill with `--skill NAME` whenever you know which one you want.** It is still the safest way.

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
- **Clean removal:** after a skill is uninstalled, the model's weights are identical, bit for bit.

## Installation

You need Python 3.12 and an NVIDIA card with 8 GB. Tested on Windows 11 only.

```
git clone https://github.com/goldssh/Neural-Skills.git
cd Neural-Skills
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python download_models.py
```

The last command downloads about 7 GB into the `models` folder.

## Usage

```
python -m nskills compile examples/bike-shop.txt bike-shop.nskill --name bike-shop
python -m nskills ask bike-shop.nskill --skill bike-shop -q "How much does a full tune-up cost?"
```

| command | what it does |
|---|---|
| `compile TEXT OUTPUT --name NAME` | builds the package |
| `ask PACKAGE... --skill NAME -q "QUESTION"` | asks a question; without `--skill`, it picks a package by itself or uses none (see [above](#asking-without-naming-the-skill)) |
| `verify PACKAGE` | checks that the package is intact |
| `inspect PACKAGE` | shows the package's data |
| `validate PACKAGE` | runs the full self-test |

- **Compiling** takes about 2 minutes per document (median 128 s, maximum 213 s), plus loading the model.
- **`compile`, `ask` and `validate` load the model on every command**, which took from 17 seconds to 1 minute here.

Tests, after downloading the models (they do not use the graphics card and take about 5 minutes):

```
python -m pytest tests -q
```

## Limitations

- The facts come from the **context**, not from learning in the weights. The neural part is the detector.
- Tested for use with **Qwen2.5-3B-Instruct** only, on one 8 GB card, with one seed. It does not work with just any model.
- The test questions and the scoring rules were written by the same AI that helped build the project. There has been no independent evaluation.
- The 30 documents are unseen, but some come from public collections that had already appeared during development.
- The test texts belong to third parties and the research scripts are not included. So **the numbers cannot be reproduced from this repository alone**.
- Documents of up to 3,500 tokens were evaluated. Above 6,000 tokens the code takes another path, which was never evaluated.
- The detector sometimes denies a fact that is in the text.
- The small model can still reason badly. In the bike shop example it said the shop is closed on Thursday at 7 pm, although it is open until 8 pm.
- The self-test (`validate`) rejects many good packages: this version passed only 24 of 60 in development. The previous one passed 36 of 60.
- English and Portuguese only.

Some code comments mention research files (`src/...`, `PILOT...`) that are not part of this repository.

## Licenses

Copyright (c) 2026 goldssh. The code, charts and documentation are under **[CC BY-NC-SA 4.0](LICENSE)**. In short:

- **You may** use, study, modify and share it, giving credit and saying what you changed.
- **You may not** use it commercially.
- **If you share a modified version**, it must carry the same license.

The source is available for non-commercial use. The full text in [LICENSE](LICENSE) is what counts. These parts have their own licenses:

- `nskills/detector/` is derived from Qwen2.5-3B-Instruct and follows the **Qwen Research License**, for non-commercial use only. The text is in `nskills/detector/LICENSE`.
- The detector was trained on technical documentation, skills and text files of programs installed on the author's machine. Their licenses vary and **were not checked one by one**. Those texts are not distributed here.
- The downloaded models follow their own licenses: Qwen Research License (Qwen2.5-3B) and MIT (multilingual-e5-small).

Built with Qwen.
