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

**Grading.** A limit counts as right only with a clear yes or no. The chart in the README also accepts a reply without either ("It opens at 10 am"), for every method, because the Agent Skill often writes that way.
