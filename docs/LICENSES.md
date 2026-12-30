# Licences and credits, part by part

**English** | [Português](LICENSES.pt-BR.md)

Checked on 29 December 2026 against the sources linked here. This is not legal advice, and one point is open.

| part | made from | licence | what that means |
|---|---|---|---|
| code, charts, documentation | own work | [CC BY-NC-SA 4.0](../LICENSE) | non-commercial, credit, same licence. This is not an open-source licence in the sense of the [OSI](https://opensource.org/osd) |
| `nskills/detector/` | weights trained on top of Qwen2.5-3B-Instruct; examples from SQuAD 2.0 and from 250 documents (below) | [Qwen Research License](../nskills/detector/LICENSE) | non-commercial only, whatever the rest of the project does |
| `nskills/probe.json` | one vector each for Qwen2.5-1.5B (Apache 2.0) and Qwen2.5-3B (Qwen Research License), fitted on documents from the author's computer | as the model | the 3B vector is non-commercial; the origin of the documents is part of the open point below. Only used for a base model that has no detector |
| `nskills/asked.json` | 384 numbers, fitted on own questions, [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (CC BY 4.0) and [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) (Apache 2.0) | as the code | credit is given here |
| `nskills/about.json` | 2,048 numbers, fitted on inner states of Qwen2.5-3B-Instruct, with own questions, [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (CC BY 4.0), [Doc2Dial](https://doc2dial.github.io/) (IBM Research, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)) and [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) (Apache 2.0) | [Qwen Research License](../nskills/detector/LICENSE) | non-commercial only; credit is given here |
| `nskills/everyday.json` | the word beginnings, in alphabetical order, of 6,297 messages: [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) in English and Portuguese, [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Cohere Labs community) in Portuguese | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | credit and a note of the changes, both given here |
| texts of others in `benchmark/` | SQuAD 2.0, HotpotQA, RepLiQA, QASPER, OpenAssistant, Dolly, Aya, MBPP, Doc2Dial | the licence of each source | see [benchmark/NOTICE.md](../benchmark/NOTICE.md) |
| Qwen2.5-3B, multilingual-e5-small | downloaded by you, not in this repository | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), [MIT](https://huggingface.co/intfloat/multilingual-e5-small) | – |

Built with Qwen.

## The open point: what the detector was trained on

- **SQuAD 2.0** is CC BY-SA 4.0. [Creative Commons](https://creativecommons.org/wp-content/uploads/2025/05/Using-CC-licensed-Works-for-AI-Training.pdf) does not say that weights are always an adaptation of the training data, nor that they never are: it depends on the country and on what the model memorised. Its cautious advice is to share such a model under the same licence. The Qwen licence does not allow that here. Credit is given; whether credit is enough is not settled.
- **250 documents** (manuals, skills and text files of programs on the author's computer) were checked afterwards. About four in five come from projects under MIT or Apache 2.0. For the others no licence was found, or it is copyleft, or all rights are reserved.
- None of these texts is in the repository.

If you need certainty, train your own detector with the recipe below.

## A detector without this open point

[`training/`](../training) trains the detector from the untouched Qwen2.5-3B and one dataset, [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (CC BY 4.0, which asks for credit). In the test it was as good as the present one or better on unseen texts, but worse on long packages in development ([numbers](../training/README.md)). Its weights are not part of this version.

It does not lift the non-commercial limit: that comes from the licence of Qwen2.5-3B, and no choice of training data changes it. That fits the project, which is meant for research and non-commercial use.
