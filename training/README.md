# Train the detector yourself

**English** | [Português](README.pt-BR.md)

The detector decides whether a text answers a question. This recipe trains one from the untouched Qwen2.5-3B and a single public dataset, [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (ServiceNow, CC BY 4.0): invented documents, with questions and "not in the document" labels by people. The detector that comes with this version was trained on other data, part of it [without a clear licence](../docs/LICENSES.md).

You need the [installation](../README.md#installation), an NVIDIA card with 8 GB, about 2 GB of disk and one hour.

```
pip install pyarrow
python training/train_detector.py data
python training/train_detector.py train --seed 2
python training/train_detector.py export my-detector --shift -2.0
```

If training stops, start it again: it goes on from the last checkpoint. To use the result, keep a copy of the files in `nskills/detector/` and put the two new ones in their place.

## What was measured

| | present detector | this recipe | difference (95%) |
|---|---|---|---|
| three kinds of unseen text (909 questions), detector alone | 80.4 | **85.0** | **+4.6** (+2.2 to +7.0) |
| of these, scientific papers: new to both | 69.0 | 73.0 | +4.0 (-1.1 to +9.3) |
| 150 questions on short texts, skill named, whole program | 91.3 | 91.3 | 0.0 (-2.0 to +2.0) |
| 800 encyclopedia questions, whole program | 71.9 | 71.2 | -0.6 (-2.6 to +1.6) |
| 60 long packages, in development | | | **-5.2** (-8.5 to -1.9) |

- The gain comes mostly from the kind of text it was trained on. Elsewhere read it as a tie, and on the long packages as a loss.
- The 800 encyclopedia questions had helped to choose the setting, so that row is not a test on new questions. The first three rows are.
- `--shift` moves the point from which a question counts as answered. -2.0 was chosen on development questions.
- One full training was done, with seed 2, by the research version of this script. This version prepares the same texts and questions and gave nearly the same losses over the first 30 steps. It was not run to the end.

## Licence

The result is derived from Qwen2.5-3B and stays under the [Qwen Research License](../nskills/detector/LICENSE): non-commercial. If you share it, credit RepLiQA as well.
