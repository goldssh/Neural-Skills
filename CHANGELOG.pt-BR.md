# Registro de versões

[English](CHANGELOG.md) | **Português**

## Ainda não publicada: candidata a beta 0.2.0

Não é uma versão estável: veja [o que ainda falta](README.pt-BR.md#limites).

### Novidades
- `python install.py` instala tudo em um comando.
- O plugin do Claude Code distingue tarefa de pergunta. Uma tarefa ("escreva uma função que...") recebe mais trechos, as seções que esses trechos citam e a ordem de consultar o que não está definido. O que não tem ponto de interrogação conta como tarefa; perguntas com ele funcionam como antes.
- Tabelas de [o que funciona com o quê](docs/COMPATIBILITY.pt-BR.md) e de [licenças, parte por parte](docs/LICENSES.pt-BR.md); formato e guia de contribuição em português.
- Um detector treinado também com artigos de enciclopédia.
- Uma escolha automática nova, que olha o texto mais próximo antes de tratar a pergunta como comum. 2 de 200 perguntas do dia a dia ativam uma skill, em vez de 20, com tantos acertos quanto antes.
- Uma receita pública para treinar um detector com um único conjunto de dados de licença conhecida (`training/`).
- Comparação entre dois textos no modelo local, sem dizer a skill. Funciona em parte: 26 de 54 inéditas.
- Gráficos de todos os modelos testados e mais quatro conjuntos inéditos, com os resultados brutos.
- Mais regras comparadas por código: garantias, "a cada 60 dias", "menores de 7 não podem", exceções, horários de funcionamento.

### Correções
- O `export` pedia o numpy, embora a página dissesse que basta o Python.
- O plugin juntava trechos a muitas mensagens sem relação: 30% em 7 textos inéditos, e não 1 em cada 7, como a página dizia. O `export` agora compara cada texto com mensagens do dia a dia, e sobram 2,3%. Exporte seus plugins de novo para ganhar isso.
- O plugin gastava todo o espaço com uma metade de uma pergunta de duas partes.
- O compilador recusava alguns textos curtos.
- "Fechado às segundas e terças" fazia o programa negar também os dias abertos; "50%" era lido como 50 horas; "8 a 20 jogadores" perdia o limite de cima; e outras regras de horário, andar e idade.

## 0.1.0, 27 a 29 de dezembro de 2026

Primeiras versões públicas: compilador, programa, detector, plugin para o Claude Code, benchmarks.
