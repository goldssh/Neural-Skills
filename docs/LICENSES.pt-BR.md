# Licenças e créditos, parte por parte

[English](LICENSES.md) | **Português**

Conferido em 29 de dezembro de 2026 nas fontes ligadas aqui. Isto não é orientação jurídica, e um ponto está em aberto.

| parte | feita de | licença | o que significa |
|---|---|---|---|
| código, gráficos, documentação | trabalho próprio | [CC BY-NC-SA 4.0](../LICENSE) | não comercial, com crédito, mesma licença. Não é uma licença de código aberto no sentido da [OSI](https://opensource.org/osd) |
| `nskills/detector/` | pesos treinados sobre o Qwen2.5-3B-Instruct; exemplos do SQuAD 2.0 e de 250 documentos (abaixo) | [Qwen Research License](../nskills/detector/LICENSE) | só uso não comercial, seja qual for a licença do resto |
| `nskills/probe.json` | um vetor para o Qwen2.5-1.5B (Apache 2.0) e outro para o Qwen2.5-3B (Qwen Research License), ajustados com documentos do computador do autor | a do modelo | o vetor do 3B é não comercial; a origem dos documentos faz parte do ponto em aberto abaixo. Só é usado com um modelo de base sem detector |
| `nskills/asked.json` | 384 números, ajustados com perguntas próprias, [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (CC BY 4.0) e [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) (Apache 2.0) | a do código | o crédito é dado aqui |
| `nskills/about.json` | 2.048 números, ajustados sobre estados internos do Qwen2.5-3B-Instruct, com perguntas próprias, [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (CC BY 4.0), [Doc2Dial](https://doc2dial.github.io/) (IBM Research, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)) e [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) (Apache 2.0) | [Qwen Research License](../nskills/detector/LICENSE) | só uso não comercial; o crédito é dado aqui |
| `nskills/everyday.json` | os começos das palavras, em ordem alfabética, de 6.297 mensagens: [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) em inglês e português, [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset) (comunidade Cohere Labs) em português | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | crédito e aviso das mudanças, os dois dados aqui |
| textos de terceiros em `benchmark/` | SQuAD 2.0, HotpotQA, RepLiQA, QASPER, OpenAssistant, Dolly, Aya, MBPP, Doc2Dial | a licença de cada fonte | veja [benchmark/NOTICE.md](../benchmark/NOTICE.md) |
| Qwen2.5-3B, multilingual-e5-small | baixados por você, fora deste repositório | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), [MIT](https://huggingface.co/intfloat/multilingual-e5-small) | – |

Built with Qwen.

## O ponto em aberto: com o que o detector foi treinado

- O **SQuAD 2.0** é CC BY-SA 4.0. A [Creative Commons](https://creativecommons.org/wp-content/uploads/2025/05/Using-CC-licensed-Works-for-AI-Training.pdf) não diz que pesos são sempre uma adaptação dos dados de treino, nem que nunca são: depende do país e do que o modelo memorizou. O conselho cauteloso dela é compartilhar o modelo sob a mesma licença. Aqui a licença do Qwen não permite isso. O crédito é dado; se ele basta, não está decidido.
- **250 documentos** (manuais, skills e arquivos de texto de programas do computador do autor) foram conferidos depois. Cerca de quatro em cada cinco vêm de projetos sob MIT ou Apache 2.0. Nos demais, não encontramos licença, ou ela é copyleft, ou todos os direitos são reservados.
- Nenhum desses textos está no repositório.

Quem precisa de certeza deve treinar o próprio detector com a receita abaixo.

## Um detector sem esse ponto em aberto

A pasta [`training/`](../training) treina o detector a partir do Qwen2.5-3B original e de um único conjunto de dados, o [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (CC BY 4.0, que pede crédito). Na prova ele ficou igual ao atual ou melhor em textos inéditos, mas pior em pacotes longos no desenvolvimento ([números](../training/README.pt-BR.md)). Os pesos dele não fazem parte desta versão.

Isso não derruba o limite de uso não comercial: ele vem da licença do Qwen2.5-3B, e nenhuma escolha de dados de treino muda isso. Isso combina com o projeto, que é para pesquisa e uso não comercial.
