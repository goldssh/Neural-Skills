# Changelog

**English** | [Português](CHANGELOG.pt-BR.md)

## Unreleased: 0.2.0 beta candidate

Not a stable release: see [what is still missing](README.md#limitations).

### Added
- `python install.py` installs everything in one command.
- The Claude Code plugin tells tasks from questions. A task ("write a function that...") gets more passages, the sections those passages refer to, and the order to look up what is not defined. Questions work as before.
- Tables of [what works with what](docs/COMPATIBILITY.md) and [licences part by part](docs/LICENSES.md); format and contribution guide in Portuguese.
- A detector further trained on encyclopedia articles, and an automatic choice that needs a word in common before it answers from a skill.
- More rules compared by code: guarantees, "every 60 days", "under 7 may not", exceptions, opening hours.

### Fixed
- `export` asked for numpy, though the page said that Python alone is enough.
- The plugin gave all its room to one half of a two-part question.
- The compiler refused some short texts.

## 0.1.0, 27 to 29 December 2026

First public versions: compiler, runtime, detector, plugin for Claude Code, benchmarks.
