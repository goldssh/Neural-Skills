# What works with what

**English** | [Português](COMPATIBILITY.pt-BR.md)

"Measured" means that numbers are on the page. "Opens" means that it starts and answers, with no claim about how well. "Not tried" means just that.

## Models

| model | how | state |
|---|---|---|
| Qwen2.5-3B-Instruct, 4 bit | `ask`, with the trained detector | measured, the only one the local results speak for |
| Qwen2.5-1.5B-Instruct | text-only packages; an untrained stand-in replaces the detector | opens |
| SmolLM2-1.7B-Instruct | the same | opens |
| other chat models with a template | the same | not tried |
| Claude Haiku, Sonnet and Opus 5.5 | the plugin or skill folder from `export`, in Claude Code | measured, English texts |
| GPT, Gemini and others | the folder from `export` without `--hook` is an ordinary Agent Skill (`SKILL.md` and a Python script). [Codex](https://developers.openai.com/codex/skills) and [Gemini CLI](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/skills.md) both look for it in `.agents/skills/NAME/` of your project | not tried |

The plugin with `--hook` uses hooks of Claude Code and is for Claude Code only. No weights go to a closed model: it receives chosen passages of the text and rules for using them.

## Systems

| | Windows 11 | Ubuntu (WSL 2) | macOS |
|---|---|---|---|
| Python | 3.12 | 3.14 | not tried |
| tests | pass | pass | not tried |
| `ask` on an NVIDIA card with 8 GB | measured | opens | no |
| `export` (Python alone) | measured | opens | not tried |

A plugin calls `python` on Windows and `python3` elsewhere: export it on the kind of system that will use it.

## Parts of a package on another model

See the table at the end of [FORMAT.md](FORMAT.md#what-can-move-to-another-model).
