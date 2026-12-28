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

### Newest test: small businesses

10 invented businesses, 5 in English and 5 in Portuguese, with 140 questions. Texts, questions, raw results and the script are [in this repository](benchmark), so **you can run this test yourself**. After the [installation](#installation), it takes about half an hour:

```
python benchmark/run.py result.json --set shops2.json --everyday everyday2.json --work work-shops2
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/shops-dark.svg">
  <img src="docs/shops-light.svg" alt="Limits: Neural Skills 87, previous version 28, document 68, RAG 65, Agent Skill 68. Facts: 90, 90, 90, 88, 75. Declines: 100, 100, 75, 80, 92" width="100%">
</picture>

A **limit** is a question such as "Can I cancel 2 days before?" when the text says "up to 5 days before". The model finds the rule in the text and ordinary code compares the numbers, days and hours. The reply quotes the rule:

```console
> python -m nskills ask bike-shop.nskill --skill bike-shop -q "Is the shop open on Thursday at 7 pm?"
Yes. The text says: "On Thursdays it stays open until 8 pm."
```

With all 10 businesses installed and **none named**:

| | previous version | now |
|---|---|---|
| limits: the right business gives the right answer | 21.7% | **86.7%** |
| facts: the right business gives the right answer | 82.5% | **90.0%** |
| no answer in the text: a skill declines | 77.5% | **85.0%** |
| everyday questions that wake a skill | 3 of 50 | 4 of 50 |

It passed 5 of 6 [criteria fixed in advance](benchmark/PROTOCOL.md). **It failed the last one:** at most 5% of everyday questions may wake a skill, and 8% did.

What you should know about this test:

- **It is the second try.** On a first set of 12 businesses the version of that moment failed 3 of 5 criteria. Its mistakes were fixed and a new set was run once. That set was written about 40 minutes before the fixes were finished, by the same author, so the rules may fit it better than they fit a stranger's questions.
- The same AI wrote the code, the texts and the questions. It is not an independent evaluation.
- The chart is generous to everyone: a reply without a clear yes or no counts as right. Counting only a clear yes or no, the limits are 87 for Neural Skills, 67 for the document, 62 for RAG and 23 for the Agent Skill.
- Three faults this test found were fixed afterwards, with unit tests: "we close at" was not understood, weekday hours were applied to Saturdays, and one Portuguese question was answered in Chinese. The numbers above are from before those fixes.

### Longer documents by other authors

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/round-15-dark.svg">
  <img src="docs/round-15-light.svg" alt="Average: Neural Skills 88.5, RAG 79.4, document 76.2, Agent Skill 61.2" width="100%">
</picture>

The lead over the best rival is **+9.2 points** (90% interval: +5.0 to +13.3). Every question was asked twice: with the answer present in the text, and with it cut out. 30 documents, 240 questions. The rules were fixed in advance and the test was run once.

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
<summary><b>Full table of this test, with times</b></summary>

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

These results are from the first version. Routing without a name has changed since; see below.

### Asking without naming the skill

If you do not say which skill you want, the runtime reads the 4 closest ones and answers with the one that holds the answer. **If several do, each gives its own**, with its name in front:

```console
> python -m nskills ask barbearia.nskill petshop.nskill -q "Quanto tempo leva?"
petshop: O banho leva 1 hora.
barbearia: 30 minutos
```

(The question is "How long does it take?". The pet shop says a bath takes 1 hour; the barber shop says 30 minutes.)

What is still weak:

- **Not every business that could answer does.** In the English version of the example above, only the barber answered.
- **Everyday questions with a number are the hardest.** "Is 5 pm too late for a coffee?" woke a skill, which declined. In development this happened to 6 of 24 such questions, and to 5 of 150 ordinary ones.
- Some questions with no answer in the text still go to the plain model, which may invent one: 6 of 40 in the newest test.
- A customer-style question goes to the nearest skill, even if you meant a business that is not installed. The skill usually declines.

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
- **The model is never changed:** skills are added beside it while they work, and nothing is written into its weights.
- **Safe packages:** a `.nskill` holds data only, no code. Size, contents and checksums are checked before anything is installed. Checksums reveal damage, not forgery; a signature shows which key made the package.

## Installation

You need Python 3.12 or newer and an NVIDIA card with 8 GB. Tested on Windows 11 (Python 3.12) and on Ubuntu under WSL 2 (Python 3.14), both on the same computer.

```
git clone https://github.com/goldssh/Neural-Skills.git
cd Neural-Skills
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python download_models.py
```

On Linux, activate with `source .venv/bin/activate` and skip the `pip install torch` line: the regular package already supports the card.

The last command downloads about 7 GB into the `models` folder.

## Usage

```
python -m nskills compile examples/bike-shop.txt bike-shop.nskill --name bike-shop
python -m nskills ask bike-shop.nskill --skill bike-shop -q "How much does a full tune-up cost?"
```

| command | what it does |
|---|---|
| `compile TEXT OUTPUT --name NAME` | builds the package |
| `ask PACKAGE... --skill NAME -q "QUESTION"` | asks a question; without `--skill`, it picks by itself (see [above](#asking-without-naming-the-skill)); without `-q`, the model stays loaded and answers one question per line |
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
- The test questions and the scoring rules were written by the same AI that helped build the project. There has been no independent evaluation.
- The 30 documents are unseen, but some come from public collections that had already appeared during development.
- The longer documents belong to third parties and are not included, so **those two older tests cannot be reproduced from this repository**. The newest one can.
- Documents of up to 3,500 tokens were evaluated. One text of 8,300 tokens was tried as well. Above 9,000 tokens only the three nearest passages are read, and questions that need two places of the text are often missed (6 of 24 found).
- The detector sometimes denies a fact that is in the text.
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
- The detector was trained on technical documentation, skills and text files of programs installed on the author's machine. Their licenses vary and **were not checked one by one**. Those texts are not distributed here.
- The downloaded models follow their own licenses: Qwen Research License (Qwen2.5-3B) and MIT (multilingual-e5-small).

Built with Qwen.
