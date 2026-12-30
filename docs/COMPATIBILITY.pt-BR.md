# O que funciona com o quê

[English](COMPATIBILITY.md) | **Português**

"Medido" quer dizer que há números na página. "Abre" quer dizer que inicia e responde, sem promessa sobre a qualidade. "Não testado" é só isso.

## Modelos

| modelo | como | situação |
|---|---|---|
| Qwen2.5-3B-Instruct, 4 bits | `ask`, com o detector treinado | medido, o único a que se referem os resultados locais |
| Qwen2.5-1.5B-Instruct | pacotes só de texto; um substituto sem treino fica no lugar do detector | abre |
| SmolLM2-1.7B-Instruct | igual | abre |
| outros modelos de conversa | igual | não testado |
| Claude Haiku, Sonnet e Opus 5.5 | o plugin ou a pasta de skill do `export`, no Claude Code | medido, textos em inglês |
| GPT, Gemini e outros | a pasta do `export` sem `--hook` é uma Agent Skill comum (`SKILL.md` e um script em Python). O [Codex](https://developers.openai.com/codex/skills) e o [Gemini CLI](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/skills.md) a procuram em `.agents/skills/NOME/` do seu projeto | não testado |

O plugin com `--hook` usa ganchos do Claude Code e só serve para ele. Nenhum peso vai para um modelo fechado: ele recebe trechos escolhidos do texto e regras para usá-los.

## Sistemas

| | Windows 11 | Ubuntu (WSL 2) | macOS |
|---|---|---|---|
| Python | 3.12 | 3.14 | não testado |
| testes | passam | passam | não testado |
| `ask` em placa NVIDIA de 8 GB | medido | abre | não |
| `export` (só Python) | medido | abre | não testado |

O plugin chama `python` no Windows e `python3` nos outros: exporte no mesmo tipo de sistema que vai usá-lo.

## Partes de um pacote em outro modelo

Veja a tabela no fim de [FORMAT.pt-BR.md](FORMAT.pt-BR.md#o-que-pode-ir-para-outro-modelo).
