# The .nskill format, version 2

**English** | [Português](FORMAT.pt-BR.md)

A `.nskill` file is a ZIP archive **without compression** that holds `manifest.json` and data files. It never holds code. This page describes what `nskills/nformat.py` accepts; where the two differ, that is a bug.

## Limits

| | |
|---|---|
| allowed file types | `.json`, `.safetensors` |
| entries | at most 64 plus the manifest, no duplicates (upper and lower case count as equal) |
| names | letters, digits, `_`, `-` and `/`; no `..`, no absolute paths |
| whole package | 512 MiB |
| one JSON file / manifest | 64 MiB / 1 MiB |
| statements | 50,000 |

A reader loads the file once, checks it, and uses exactly what it checked.

## manifest.json

| field | required | meaning |
|---|---|---|
| `format_version` | yes | `2`. Version 1 is still read, but its digest covers only the files |
| `name`, `version` | yes | up to 64 letters, digits, `_`, `-` (the version may also hold `.` and `+`) |
| `base_model` | yes | `{"id", "revision"}`: the model used for compiling |
| `system_prompt` | yes | text |
| `files` | yes | `{path: {"sha256", "bytes"}}` for every other entry; nothing unlisted is allowed |
| `digest` | yes | SHA-256 of the manifest without `digest` and `signature`, as JSON with sorted keys |
| `language` | no | `en` (default) or `pt` |
| `target` | no | fingerprint of the base: tokenizer, chat template, layers, width, kinds of linear layers |
| `signature` | no | `{"key", "sig"}`: Ed25519 over `nskill signature 1\0` + digest |
| `adapter`, `source`, `compiler`, `created`, `license` | no | information |

**Integrity is not authenticity.** The digest shows damage. Anyone can compute a new one. Only a signature tells which key made the package, and the reader must know whose key that is. There is no way yet to revoke a key.

## Data files

| path | contents |
|---|---|
| `context/docs.json` | the text. For a compiled document: `mode: "compiled"`, `title`, `text`, `statements`, `passages` (statements per passage), `retrieval: "semantic"`, `tokens` (counted again by the runtime) |
| `context/source.json` | `{"text"}`: the original file, word for word |
| `context/drafts.json` | sentences that speed up writing; they never change an answer |
| `context/coverage.json` | `{"practice"}`: training examples behind each statement. Without a complete record the adapter is not used |
| `selector/selector.json` | `strong`, `weak`, `namespace`, `ambiguous` (word lists) and a linear classifier over a sentence embedding (`coef`, `intercept`, `hi`, `lo`, `embedder`) |
| `precise/rules.json`, `precise/lookup.json` | declarative rules (`all`, `any`, `none`, `answer`) and lines to look up (`terms`, `line`) |
| `adapter/*` | a plain LoRA adapter in PEFT layout. DoRA, rsLoRA, per-layer ranks and extra modules are refused |
| `validation/selfcheck.json` | `[{"q", "a"}]`, `a` is `null` when the text has no answer |

## What can move to another model

| | without `adapter/` | with `adapter/` |
|---|---|---|
| text, statements, selector, self-test | any base | any base |
| weights | none | only the base in `base_model`, with an equal `target` |
| installs on another base | yes | no |

Installing is not the same as being tested. See the [compatibility table](COMPATIBILITY.md) for the bases that were measured.
