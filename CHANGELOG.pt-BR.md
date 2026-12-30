# Registro de versões

[English](CHANGELOG.md) | **Português**

## Ainda não publicada: candidata a beta 0.2.0

Não é uma versão estável: veja [o que ainda falta](README.pt-BR.md#limites).

### Novidades
- `python install.py` instala tudo em um comando.
- O plugin do Claude Code distingue tarefa de pergunta. Uma tarefa ("escreva uma função que...") recebe mais trechos, as seções que esses trechos citam e a ordem de consultar o que não está definido. Perguntas funcionam como antes.
- Tabelas de [o que funciona com o quê](docs/COMPATIBILITY.pt-BR.md) e de [licenças, parte por parte](docs/LICENSES.pt-BR.md); formato e guia de contribuição em português.
- Um detector treinado também com artigos de enciclopédia, e uma escolha automática que exige uma palavra em comum antes de responder por uma skill.
- Mais regras comparadas por código: garantias, "a cada 60 dias", "menores de 7 não podem", exceções, horários de funcionamento.

### Correções
- O `export` pedia o numpy, embora a página dissesse que basta o Python.
- O plugin gastava todo o espaço com uma metade de uma pergunta de duas partes.
- O compilador recusava alguns textos curtos.

## 0.1.0, 27 a 29 de dezembro de 2026

Primeiras versões públicas: compilador, programa, detector, plugin para o Claude Code, benchmarks.
