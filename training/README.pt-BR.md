# Treine o detector você mesmo

[English](README.md) | **Português**

O detector decide se um texto responde a uma pergunta. Esta receita treina um a partir do Qwen2.5-3B original e de um único conjunto de dados público, o [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (ServiceNow, CC BY 4.0): documentos inventados, com perguntas e marcações de "não está no documento" feitas por pessoas. O detector que vem nesta versão foi treinado com outros dados, parte deles [sem licença clara](../docs/LICENSES.pt-BR.md).

Precisa da [instalação](../README.pt-BR.md#instalação), de uma placa NVIDIA com 8 GB, de uns 2 GB de disco e de uma hora.

```
pip install pyarrow
python training/train_detector.py data
python training/train_detector.py train --seed 2
python training/train_detector.py export my-detector --shift -2.0
```

Se o treino parar, rode de novo: ele continua do último ponto salvo. Para usar o resultado, guarde uma cópia dos arquivos de `nskills/detector/` e ponha os dois novos no lugar.

## O que foi medido

| | detector atual | esta receita | diferença (95%) |
|---|---|---|---|
| três tipos de texto inéditos (909 perguntas), só o detector | 80,4 | **85,0** | **+4,6** (+2,2 a +7,0) |
| entre eles, artigos científicos: novos para os dois | 69,0 | 73,0 | +4,0 (-1,1 a +9,3) |
| 150 perguntas em textos curtos, dizendo a skill, programa inteiro | 91,3 | 91,3 | 0,0 (-2,0 a +2,0) |
| 800 perguntas de enciclopédia, programa inteiro | 71,9 | 71,2 | -0,6 (-2,6 a +1,6) |
| 60 pacotes longos, em desenvolvimento | | | **-5,2** (-8,5 a -1,9) |

- O ganho vem quase todo do tipo de texto com que ele foi treinado. Fora dali, leia como empate, e nos pacotes longos como perda.
- As 800 perguntas de enciclopédia ajudaram a escolher o ajuste, então essa linha não é uma prova com perguntas novas. As três primeiras são.
- `--shift` muda o ponto a partir do qual a pergunta conta como respondida. -2,0 foi escolhido com perguntas de desenvolvimento.
- Foi feito um treino completo, com a semente 2, pela versão de pesquisa deste script. Esta versão prepara os mesmos textos e perguntas e deu quase as mesmas perdas nos primeiros 30 passos. Ela não foi rodada até o fim.

## Licença

O resultado é derivado do Qwen2.5-3B e continua sob a [Qwen Research License](../nskills/detector/LICENSE): uso não comercial. Se compartilhar, dê crédito também ao RepLiQA.
