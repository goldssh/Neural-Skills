# Protocol

Written on 27 December 2026, before the first run on `shops.json`.

**Set.** 12 invented businesses, 6 in English and 6 in Portuguese. 180 questions: 60 facts, 72 limits (yes or no against a number of the text, half and half), 48 that the text does not answer. The texts and questions were written by the same AI that wrote the code, after the code; they are not an independent evaluation. They were not used for tuning before this date.

**What is tested.** Two changes against version `62a933a`: questions about limits are compared by code, and an ambiguous customer question is answered by every shop that holds an answer.

**Bars, fixed before the run.**

| | bar |
|---|---|
| B1 limits, skill named | at least 80 %, and at least 20 points above `62a933a` |
| B2 no answer in the text, skill named | at least 85 % declined, and at most 3 points below `62a933a` |
| B3 facts, skill named | at most 2 points below `62a933a` |
| B4 12 skills installed, none named, facts and limits | the right shop gives the right answer in at least 80 % |
| B5 12 skills installed, none named, no answer in the text | declined by a skill in at least 85 % |

One run counts. After it the set is spent: later versions may be measured on it, but not as a confirmation.

**Added on 28 December 2026, while the run was going and before any result was seen.** The rules for days and opening hours in `nskills/limits.py` were finished after these questions had been written, using other development questions only. The author of the rules is also the author of the questions, so the rules may fit them better than they fit a stranger's.

## Second set, written on 28 December 2026 before any version saw it

**Order of events.** The questions were written at 00:50. The rules in `limits.py` and the routing were still being corrected until 01:30, with the first set and other development questions, and the run began after that. No version had answered these questions, but their author was also the author of the corrections.

The first run missed B1 by one question (57 of 72, 79.2 %) and missed B4 and B5 clearly. Its replies showed three causes, all changed since: short Portuguese texts were taken for English, simple bounds ("closes at 11 pm", "up to 5 days before") were left to the model, and questions such as "How deep is the lake?" went to the plain model. `shops.json` is spent: numbers of later versions on it are development numbers.

`shops2.json` holds 10 other invented businesses, 5 in English and 5 in Portuguese, 140 questions: 40 facts, 60 limits, 40 that the text does not answer. `everyday2.json` holds 50 everyday questions, 10 of them with a number. Same author as the code, so again no independent evaluation. The code is frozen before the run and the set is not used to change it.

Bars B1 to B5 stay as they are. One is added: **B6** everyday questions that wake a skill, all shops installed: at most 5 %. One run counts.

## Results

In %, except where a count is given. "Before" is `62a933a`. Raw replies are in `results/`.

| | first set | second set |
|---|---|---|
| B1 limits, named (before) | 79.2 (43.1), **failed** | 86.7 (28.3), passed |
| B2 no answer, named (before) | 100 (100), passed | 100 (100), passed |
| B3 facts, named (before) | 96.7 (96.7), passed | 90.0 (90.0), passed |
| B4 facts and limits, none named | 68.9, **failed** | 88.0, passed |
| B5 no answer, none named | 54.2 (64.6), **failed** | 85.0 (77.5), passed exactly at the bar |
| B6 everyday questions that woke a skill | not a bar yet | 4 of 50 (3 of 50), **failed** |

Against giving the model the whole document, limits with the skill named: +22.2 points on the first set (90 % interval +9.7 to +34.7) and +20.0 on the second (+15.0 to +25.0), whole businesses resampled.

By language on the second set, skill named: English 95.0 facts, 90.0 limits; Portuguese 85.0 and 83.3.

**After the second run**, its errors were used to fix three faults (see the README). Both sets are now spent. The code in this repository gives, for the record and not as a test, 92.5 facts, 91.7 limits and 100 declined on the second set with the skill named; 92.5, 91.7 and 85.0 with none named; 4 of 50 everyday questions still wake a skill (`results/set2-shipped.json`).

**Grading.** A limit counts as right only with a clear yes or no. An older chart also accepted a reply without either ("It opens at 10 am"), for every method.

# Round of 28 and 29 December 2026

Every bar below was fixed before its run, each run was made once, and failures are listed with the rest. The questions on short texts are by the same AI as the code; SQuAD 2.0 and HotpotQA questions (CC BY-SA 4.0) are by other people, drawn by seed, none picked, dropped or reworded. The models have probably seen both sets, which holds for every method alike.

**Correction.** Until this round the Agent Skill arm of `run.py` had numbered instructions, and Qwen2.5-3B often replied with the number of one. Five wordings were compared on the first two sets; the best one is now the arm `agent-skill`, the old one is `agent-skill-numbered`. On the first two sets it goes from 52.2 and 57.9 % right to 83.3 and 81.4 %. All earlier numbers of that arm, in every chart, are withdrawn.

## Small model, set 3 (`documents3.json`, 140 questions, and `everyday3.json`)

| | facts | limits | no answer |
|---|---|---|---|
| Neural Skills, named | 97.5 | 88.3 | 97.5 |
| Neural Skills, none named | 97.5 | 78.3 | 75.0 |
| Agent Skill, new wording, measured afterwards | 100 | 66.7 | 95.0 |
| RAG, 3 sentences | 95.0 | 71.7 | 82.5 |
| RAG, 8 sentences | 100 | 63.3 | 75.0 |
| document | 95.0 | 58.3 | 80.0 |
| document and solved examples | 95.0 | 66.7 | 57.5 |
| the model alone | 15.0 | 16.7 | 35.0 |
| *measured afterwards with the wording of the Agent Skill:* | | | |
| document+ | 90.0 | 61.7 | 95.0 |
| rag+, 8 sentences | 90.0 | 58.3 | 95.0 |
| rag3+, 3 sentences | 87.5 | 68.3 | 95.0 |
| paragraphs+, 3 paragraphs | 82.5 | 55.0 | 95.0 |

- Named skill above every registered rival, 95 % interval of the paired difference above 0: **passed.** RAG with 3 sentences +12.1 [5.0, 19.3], RAG with 8 sentences +16.4 [9.3, 23.6], document +18.6 [11.4, 25.7], document and examples +21.4 [13.6, 29.3].
- Not a bar, measured afterwards on questions already used: Agent Skill in its new wording +9.3 [2.9, 16.4], and the four arms with + between +12.1 [5.0, 19.3] and +19.3 [11.4, 27.1].
- None named: at least 85 % of the unanswerable declined (75.0) and at most 2 of 50 everyday questions waking a skill (6): **both failed.**

## Small model, SQuAD 2.0 (`squad2.json`, 100 answerable and 100 unanswerable)

Neural Skills named 75 and 50; none named 72 and 18; Agent Skill 70 and 12; RAG with 3 sentences 68 and 44; RAG with 8 sentences 70 and 29; document 65 and 17; document and examples 75 and 12; the model alone 24 and 12. With the wording of the Agent Skill, measured afterwards: document 73 and 29, RAG with 8 sentences 75 and 48, with 3 sentences 66 and 50, with 3 paragraphs 77 and 33.

- Above every rival with an interval above 0: **failed**, +6.5 [-1.5, +14.5] over RAG with 3 sentences. Against the strongest rival measured since, RAG with 8 sentences and the new wording, it is a tie: +1.0 [-5.5, +8.0].
- At least 80 and 60: **failed**, 75 and 50.

## Large models in Claude Code

Ten questions per conversation, no user settings, the same tools for every method. Replies are graded by a model that sees the source and not the method, three votes, majority. Dollars are the estimate Claude Code prints, not a bill. Rivals: an Agent Skill with the whole text in SKILL.md, with an index and one file per subject, and one told to search the text. "Cheapest" is the cheapest rival on that model.

| test | bar | result |
|---|---|---|
| K, first plugin, 100 questions | accuracy: lower end above -5 points | +0.3 [-2.0, +2.7], **passed** |
| | cost at most 60 % of the cheapest | 61, 65 and 78 % (Haiku, Sonnet, Opus), **failed** |
| L, each passage sent once, 90 questions | accuracy as in K | -0.4 [-2.6, +2.2], **passed** |
| | cost at most 70 %, upper end below 80 % | 47, 48 and 60 %, **passed** |
| | reported, no bar: questions after the first against the whole text from the cache | 74, 94 and 98 % of its cost: almost no saving on Sonnet and Opus |
| N, questions that need two passages, 100 | accuracy as in K | -10.3 [-18.7, -2.7], **failed** |
| | cost as in L | 48, 56 and 70 % [60, 80], **failed** on Opus |

After N the plugin was changed: it sends more passages and tells the agent to look up a missing name before it declines.

Test O, the changed plugin on new questions: 100 that need two passages and 100 ordinary ones. The search of this version was replaced after the test, see Q.

| bar | result |
|---|---|
| two passages, accuracy against the best rival (search): lower end above -5 points | +3.0 [-2.0, +8.0], **passed**; by model +19, -7 and -3 (Haiku, Sonnet, Opus) |
| ordinary, the same | -0.7 [-4.3, +3.0], **passed** |
| ordinary, cost at most 70 % of the cheapest | 53, 59 and 63 %, **passed** |
| two passages, cost at most 85 % | 71, 70 and 89 %, **failed** on Opus |

The whole gap on two-passage questions came from the 13 of 100 for which the search had left out a passage: with every passage sent, plugin and search were level on Sonnet and Opus. Passages are now chosen one by one, a word already covered counts less for the next, and the hook reads the whole question instead of cutting it after a quotation mark or an initial.

Test Q, the plugin with the new search, on new questions: 200 that need two passages (HotpotQA) and 200 ordinary ones, half without an answer (SQuAD). This is the version in this repository, and the one in the README.

| bar | result |
|---|---|
| two passages, against the Agent Skill with search, on each model: lower end above -5 points | Haiku +15.5 [+9.0, +22.0], Sonnet +3.0 [-1.0, +7.5], Opus -0.5 [-3.5, +2.5], **passed** |
| two passages, mean of the three: lower end above 0 | +6.0 [+2.8, +9.0], **passed**; Haiku carries it, Sonnet and Opus together +1.2 [-1.8, +4.2] |
| ordinary, mean of the three: lower end above -5 | against the index +0.5 [-1.7, +2.5], against search +1.7 [-0.8, +4.3], **passed** |
| cost at most 85 % of the cheapest rival, each model and kind | two passages 58, 68 and 78 %, ordinary 49, 57 and 67 %, **passed** |

The Agent Skill with an index was left out of the two-passage questions of Q: in O search was cheaper and more often right than the index on all three models.

To run it again: `python benchmark/agent.py OUT.json --model haiku --set agent-ordinary-2.json --arms common-index,common-search,nskill-hook --turns 10`, then `benchmark/judge.py`. The questions of Q are `agent-ordinary-2` and `-3` and `agent-two-steps-3` to `-6`. It uses your own Claude Code account.

## The new detector and the final version, small model, 29 December 2026

Everything in this section is Qwen2.5-3B, one run per arm, unseen texts, intervals by text. "Shipped" is `feb9582`. The Agent Skill has its best wording; RAG is `rag+`, the 8 nearest sentences with the same wording, the strongest rival on SQuAD before.

**P, a detector trained further on SQuAD articles, cut at 0** (mean of answerable accepted and unanswerable declined): **failed.** 20 unseen articles +9.8 points [+6.2, +13.8], but sets 2 and 3 of short texts -7.5 and -7.0 (bar: at most -1). Not used.

**R, the same detector with its cut moved to 2.0.** The cut was chosen on the answers of P, then fixed and tested on other questions: 40 other unseen articles 73.5 to 83.4, +9.9 [+7.5, +12.1]; eight new short texts 85.8 to 88.6, +2.8 [+0.6, +5.1]: **passed.**

**S, the whole product with it**, named skill. `articles40.json`, 800 questions, half without an answer:

| | answered | declined | all | new minus it |
|---|---|---|---|---|
| new | 69.5 | 74.2 | 71.9 | |
| shipped | 66.2 | 60.8 | 63.5 | +8.4 [+6.2, +10.6], **passed** |
| Agent Skill | 67.5 | 14.8 | 41.1 | +30.8 [+27.4, +34.1] |
| RAG | 66.8 | 47.8 | 57.2 | +14.6 [+11.1, +18.0] |

`documents4.json`, 120 questions: new 95.8, shipped 94.2 (bar: at most one question fewer, **passed**), Agent Skill 81.7, RAG 77.5. The compiler of `feb9582` refused the first of these texts for having too few checked questions, so they were packed directly for every arm; the compiler was repaired afterwards.

**T, the final version.** After S, rules in `limits.py`, the compiler and the automatic choice were repaired on sets 2, 3 and 4. So a new set was written, and the bars fixed, before the last run: `documents5.json`, ten texts, 150 questions, and `everyday5.json`, 40 questions, by the same AI as the project.

| | facts | limits | declined | all |
|---|---|---|---|---|
| final, named | 94.0 | 88.3 | 100 | 93.3 |
| shipped, named | 94.0 | 86.7 | 100 | 92.7 |
| Agent Skill | 94.0 | 58.3 | 87.5 | 78.0 |
| RAG | 84.0 | 55.0 | 95.0 | 75.3 |
| final, none named | 94.0 | 88.3 | 90.0 | 90.7 |
| shipped, none named | 94.0 | 73.3 | 80.0 | 82.0 |

Measured afterwards on the same questions, since another RAG had been stronger on set 3: 3 sentences (`rag3+`) 82.0 / 56.7 / 100, all 76.7, final minus it +16.7 [+12.0, +22.0]; 3 paragraphs 74.7, +18.7 [+14.0, +24.0]; the whole document 74.0, +19.3 [+12.7, +27.3]. The README shows `rag3+`, the strongest.

Older versions, each with packages of its own compiler, named and none named: `62a933a` 94.0 / 33.3 / 100 and 88.0 / 21.7 / 65.0, everyday 4 of 40; `d763089` 94.0 / 33.3 / 100 and 82.0 / 10.0 / 10.0, everyday 0 of 40. `feb9582` ran on the packages of the final compiler.

- All ten texts compile: **passed.**
- Named, above both rivals with an interval above 0: +15.3 [+10.7, +20.0] and +18.0 [+13.3, +22.7], **passed.**
- Named, at most one question fewer than shipped: one more, **passed.** That is no measurable gain: +0.7 [-1.3, +2.7].
- The 800 questions again with the repaired code: none changed, **passed.**
- None named, at least 85 % declined and at most 4 % of the everyday questions waking a skill: 90 %, but 4 of 40 (10 %; shipped 5 of 40), **failed.** Against shipped, right replies with no skill named: +8.7 [+2.7, +14.7].

To run it again: `python benchmark/run.py OUT.json --set documents5.json --everyday everyday5.json --arms named,unnamed,agent-skill,rag+`.

## A procedure learned from its text and 4 solved examples (research, not in the package)

Two rules never used before, 180 questions. The model writes 192 programs, the 4 examples pick one, and the worked answers it confirms train an adapter. Program run directly 100 %, adapter without the text 85.8 % (two seeds), text 62.8 %, text and the same examples 32.2 %, adapter trained on the 4 examples 9.4 %.

- The program picked is right on 300 of 300 inputs: **passed.** Program at least 20 points above text and examples: +67.8, **passed.** Adapter at least 10 above it: +53.6, **passed.** Against the text alone, the stronger rival: +37.2 and +23.1.
- The same idea without the examples failed twice before: the model could not tell its right programs from the wrong ones.

# Checks of 29 December 2026, after the results above

## Does the training of the detector overlap with the questions?

All training texts and questions of the detector were compared with every published set: runs of 13 words for the texts, equal words and closeness of the sentence vectors for the questions.

| set | texts shared | equal questions | closeness of .95 or more |
|---|---|---|---|
| the short texts (all sets) | 0 | 0 | 0 |
| `articles40.json` | no article; one sentence of census wording | 2 ("In what year did World War I start?" and "... end?") | 6 of 800 |
| `squad2.json` | 0 | 0 | 1 of 200 |
| `agent-two-steps-*`, `agent-ordinary` | 0 | 0 | not compared |
| `agent-ordinary-2`, `-3` | **all** | 0 | not compared |

- The texts of `agent-ordinary-2` and `-3` are SQuAD articles the detector was trained on. The Claude Code plugin does not use the detector, so those results do not change. Do not use these two sets to test the detector.
- Of the 800 encyclopedia questions, 489 have a training question with a closeness of .85 or more. Without them the gain over `feb9582` is +9.3 [+6.1, +12.6] and over RAG +15.4 [+10.3, +20.6], no smaller than with them; over the Agent Skill it falls from +30.8 to +25.1.
- **The encyclopedia is still the same kind of text as the training** (SQuAD 2.0, other articles). It is a test on unseen articles, not on an unseen kind of text. The 40 articles had also served to choose a setting one round before.

## The large-model sessions were not fenced in

In a later test, a session without the handbook found its rules in another file on the same disk. From then on every session is locked into its own folder and each call is logged. The sessions of the tables above were not. The plugin answered there in 1.0 to 1.2 turns on average, almost always without any tool, so it cannot have gained from this. A rival could have.

## The question tables and the present plugin

The tables of 200 ordinary and 200 two-passage questions were measured before the plugin told tasks from questions. Compared offline, the plugin of that time and the present one hand over the same text for 392 of these 400 questions. The other 8 have no question mark; they now count as tasks and get more passages. They were not asked again.

## Programming tasks in Claude Code

25 small Python functions whose rules stand only in a company handbook of 58,000 characters (`coding/`). A task counts when the written code gives the right result on every hidden case. The bars were written before the first session.

| one task per conversation | Haiku 5.5 (8 tasks) | Sonnet 5.5 (25) | Opus 5.5 (25) |
|---|---|---|---|
| Agent Skill with an index: done, dollars, tool calls, seconds per task | 8, 0.037, 5.0, 15 | 25, 1.82, 4.2, 15 | 25, 3.65, 4.8, 23 |
| Agent Skill with search | 8, 0.035, 3.8, 16 | 25, 1.63, 4.0, 14 | 25, 3.37, 4.3, 24 |
| Neural Skills plugin | 8, 0.041, 1.8, 18 | 25, 1.72, 1.5, 13 | 25, 3.55, 1.6, 18 |
| no handbook | 0 | – | – |

- Tasks done, the lower end of the interval above -10 points: **passed**, but only because everyone did everything. The tasks are too easy to tell the methods apart.
- Cost at most 85 % of the cheapest rival: **failed.** The plugin cost 6 to 17 % more. It reads fewer tokens and calls fewer tools, but in a short session nearly all the money goes into opening the session and writing the code.
- **Long session, all tasks in one conversation:** done, of 24, index / search / plugin: Haiku 23 / 24 / 22, Sonnet and Opus 24 each. Dollars: Haiku 0.078 / 0.065 / 0.068, Sonnet 0.59 / 0.58 / 0.57, Opus 1.41 / 1.19 / 1.28. No saving either.
- **No harm:** 24 questions of mathematics, logic and code, with the plugin installed and without any skill: 24 of 24 both ways on all three models. **Passed.**
- **Development, not proof:** on 17 of these tasks Haiku with the plugin as it was did 14, the rivals 16 and 15. The plugin then learned to treat tasks unlike questions, and did 15. The 8 tasks of the Haiku column were written after that.
- **Faults of the test:** three tasks could be read in two ways; both count, for every method. With one reading only, the plugin is 1.7 points behind (-10.3 to +4.9). One case of `valid_event` has a space that the handbook does not mention; the task is left out of the long session, where it cost some sessions the point. A first run was thrown away because of the leak described above.
- Tasks, handbook and grading are by the same AI as the project.

To grade the stored replies again: `cd benchmark/coding && python regrade.py`.

## The automatic choice, and a detector from data with a known licence (30 December 2026)

Everything was frozen and the bars were written before the single run. `documents6.json` holds 10 new texts and 150 questions by the same AI as the project; `everyday6.json` holds 200 first messages that people sent to an assistant (OpenAssistant). All ten skills were installed.

| in % | skill named | no skill named | everyday questions that woke a skill |
|---|---|---|---|
| old choice | 91.3 | 87.3 | 23 of 200 |
| **new choice of that day (replaced, see the next section)** | 91.3 | 81.3 | **4 of 200** |
| new choice with the clean detector | 91.3 | 80.7 | 4 of 200 |
| Agent Skill, given the right text | 85.3 | – | – |
| best RAG, given the right text | 78.0 | – | – |

- At most 5 of 200 everyday questions wake a skill: **passed.**
- No skill named, at most 3 points below named: **failed**, 10.0 below.
- New choice minus old, lower end of the interval above -3: **failed**, -6.0 [-10.0, -2.7]. All but one of the lost questions have no answer in the text: 25 of 40 declined by a skill, 33 before. The others get a reply of the plain model, marked as not from the texts, and count as wrong here.
- Skill named, at least 90 %: **passed.**
- Counted afterwards, not a bar: 13 of the 15 missed questions without an answer went to the plain model (before: 5 of 7). With `--only-skills` these are declined, which would give 38 of 40 with either choice.

**The clean detector** is trained by `training/train_detector.py` on RepLiQA only. Mean of answerable questions accepted and unanswerable ones declined, on texts neither detector had seen:

| | present | clean | difference (95 %) |
|---|---|---|---|
| SQuAD 2.0, 20 articles: the kind of text the present one was trained on | 84.7 | 84.5 | -0.2 (-3.0 to +2.5) |
| RepLiQA, 60 documents of a later split: the kind of text the clean one was trained on | 87.4 | 97.5 | +10.1 (+6.4 to +14.1) |
| QASPER, 57 scientific papers: new to both | 69.0 | 73.0 | +4.0 (-1.1 to +9.3) |

- All three together not more than 3 points worse: **passed**, +4.6 (+2.2 to +7.0). QASPER alone and the short texts: **passed.**
- Against it: on 60 long packages used in development it was 5.2 points worse (-8.5 to -1.9).
- It is not part of this version.

## The automatic choice looks at the text (30 December 2026)

The choice above lost questions that no text answers. The present one adds a reading of the model's inner state while the nearest text is in view. It was fitted on earlier sets, on RepLiQA and on questions by people (Doc2Dial, two offices). Code, questions and bars were fixed before the single run. `documents7.json` holds 10 new texts and 150 questions by the same AI as the project; `everyday7.json` holds 200 questions by people (Dolly in English, Aya in Portuguese).

| | facts | limits | no answer | all | everyday questions that woke a skill |
|---|---|---|---|---|---|
| skill named | 46 of 50 | 50 of 60 | 40 of 40 | 90.7 % | – |
| **no skill named, this version** | 45 | 50 | 37 | 88.0 % | **2 of 200** |
| no skill named, choice of the section above | 45 | 49 | 31 | 83.3 % | 4 of 200 |
| no skill named, old choice | 45 | 50 | 36 | 87.3 % | 20 of 200 |
| Agent Skill, given the right text | 49 | 45 | 32 | 84.0 % | – |
| best RAG, given the right text | 46 | 37 | 37 | 80.0 % | – |

- At most 5 of 200 everyday questions wake a skill: **passed.**
- No skill named, at most 3 points below named: **passed**, 2.7 below. One more lost question would have failed it.
- This choice minus each earlier one, lower end of the interval above -3: **passed**, +4.7 [0.7, 9.3] and +0.7 [0.0, 2.0].
- Skill named, at least 90 %: **passed**, by one question.
- First messages by people to two offices that took no part in the fitting, share sent to a skill not more than 2 points below the choice of the section above: **passed**, 104 of 104 for both. A test where both reach the ceiling cannot show a gain. Everyday questions woken there: 9 of 400, before 19.
- **Fault of the test:** one of the two offices first ran without any text, because no document had the 8 questions the rule asked for. That was seen from a printed time of 0 ms. The repair, 6 questions per document, was written down before it was run; the bar stayed. The other office had 7 such documents instead of the 8 planned, so 56 questions instead of 64; it stands as it ran.
- Not bars, skill named: minus the Agent Skill +6.7 [-0.7, 14.7], which this set alone does not prove; minus RAG +10.7 [3.3, 18.7].

## Four more unseen sets (30 and 31 December 2026)

Each set: 10 new texts and their questions written by Opus, answer keys checked by a second model, disputed items dropped before the run, bars fixed before the run, one run. Texts: `documents8.json` to `documents11.json`; everyday messages: `everyday8.json` to `everyday11.json`; pairs of texts: `pairs10.json`, `pairs11.json`; replies: `results/set8-*` to `results/set11-*` and `results/comparisons*`.

| set | questions | skill named: right | Agent Skill | RAG | everyday messages that woke a skill |
|---|---|---|---|---|---|
| 8 | 150 | 133 | 121 | 116 | 4 of 200 |
| 9 | 150 | 136 | 132 | 125 | 2 of 60 |
| 10 | 150 | 137 | 131 | 124 | 2 of 60 |
| 11 | 206 | 178 | 164 | not run | 2 of 60 |

- **Failed bars.** At most 1 of 60 everyday messages wakes a skill: 2 in each of sets 9, 10 and 11 (in set 9 repaired afterwards on the same messages). Comparisons of two texts, both facts right in at least 60 %: 15 of 25 in set 10 passed, 11 of 29 in set 11 failed. The repairs of the rules made after set 8 did not raise the score on sets 9, 10 and 11: against the version before them +0.0, -0.7 and +1.0 [0.0, 2.4].
- The version published before (feb9582) was run on set 11 afterwards, with packages of its own compiler (`results/set11-feb9582.json`): 170 right named, 153 not named, 4 of 60 everyday messages. The present one minus it: +3.9 [1.9, 6.4] and +8.7 [4.4, 13.6]. No bar was set for this.
- After set 11 three faults of the rules were repaired, each with a test. They were not scored on set 11 again.
- The difference over all seven sets (5 to 11) was computed afterwards. The interval draws whole texts.
- The 99 questions put to Claude and GPT are not in this folder.

## When the Claude Code plugin speaks up (30 December 2026)

The plugin used to compare a message only with the text, so a word that is rare in the text but common everywhere counted as evidence. Now `export` weighs each word of the text against 6,297 messages that people sent to assistants, and sets a cut for that text. The formula was chosen among 11 on 13 texts; the code and the bars were fixed before the single run on 7 texts it had not seen and 500 messages nobody had read (300 general questions from Dolly, 200 programming requests from MBPP).

| in % | about the text: kept | unrelated: let through | the version before: kept, let through |
|---|---|---|---|
| public office for veterans (Doc2Dial) | 92.0 | 1.2 | 94.4, 30.6 |
| public office for student loans (Doc2Dial) | 92.0 | 1.4 | 96.7, 48.0 |
| RepLiQA, local economy | 99.2 | 1.6 | 99.2, 14.6 |
| RepLiQA, sports | 97.6 | 4.0 | 93.6, 20.6 |
| RepLiQA, food | 100.0 | 3.0 | 96.0, 18.6 |
| RepLiQA, health | 99.2 | 2.0 | 98.4, 19.2 |
| SQuAD, 35 articles in one text | **64.7** | 3.0 | 97.0, 61.2 |
| **mean** | **92.1** | **2.3** | 96.5, 30.4 |

- Unrelated messages let through, mean at most 2.5 %: **passed**, 2.3. No text above 5 %: **passed**, 4.0. Questions kept, mean at least 90 %: **passed**, 92.1. At the wider cut, used once the conversation has been about the text, at least 95 %: **passed**, 97.2; it lets 7.3 % of the unrelated ones through.
- The mean hides two things: general questions alone slip through at 3.7 %, above the 2.5; and the one very broad text loses a third of its first questions.
- **What a silent plugin costs** (measured afterwards, not a bar): 30 questions of the broad text that the new version misses, asked to Haiku 5.5 in fresh conversations. It opened the skill by itself 30 of 30 times: 25 right, against 24 with the version before; 8.0 s against 5.8, and 0.25 against 0.21 dollars per 100 questions. As in all our agent tests, the prompt names the title of the text, which makes finding the skill easier than in real use.
- On the 400 questions of the tables for Claude Code, 391 pass the first cut and 398 the wider one (before: 397). They were not asked again.
- In Portuguese only messages were new, not the text: 1.0 % of 300 let through.
- No text in a language other than that of the question was tried.
