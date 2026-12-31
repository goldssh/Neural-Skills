# Changelog

**English** | [Português](CHANGELOG.pt-BR.md)

## Unreleased: 0.2.0 beta candidate

Not a stable release: see [what is still missing](README.md#limitations).

### Added
- `python install.py` installs everything in one command.
- The Claude Code plugin tells tasks from questions. A task ("write a function that...") gets more passages, the sections those passages refer to, and the order to look up what is not defined. Anything without a question mark counts as a task; questions with one work as before.
- Tables of [what works with what](docs/COMPATIBILITY.md) and [licences part by part](docs/LICENSES.md); format and contribution guide in Portuguese.
- A detector further trained on encyclopedia articles.
- A new automatic choice, which looks at the nearest text before it calls a question everyday. 2 of 200 everyday questions wake a skill, instead of 20, with as many right answers.
- A public recipe to train a detector from one dataset with a known licence (`training/`).
- Comparisons of two texts on the local model, without naming a skill. Works in part: 26 of 54 unseen ones.
- Charts of every model tested, and four more unseen test sets with their raw results.
- More rules compared by code: guarantees, "every 60 days", "under 7 may not", exceptions, opening hours.

### Fixed
- `export` asked for numpy, though the page said that Python alone is enough.
- The plugin attached passages to many unrelated messages: 30% on 7 unseen texts, not 1 in 7 as the page said. `export` now measures each text against everyday messages, and 2.3% remain. Export your plugins again to get this.
- The plugin gave all its room to one half of a two-part question.
- The compiler refused some short texts.
- "Closed on Mondays and Tuesdays" made the program deny the open days too; "50%" was read as 50 hours; "8 to 20 players" lost its upper end; and other rules about hours, floors and ages.

## 0.1.0, 27 to 29 December 2026

First public versions: compiler, runtime, detector, plugin for Claude Code, benchmarks.
