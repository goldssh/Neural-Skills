# Como contribuir

[English](CONTRIBUTING.md) | **Português**

Contestar os resultados vale tanto quanto melhorar o código.

## Preparar e testar

```
python install.py
python -m pytest tests -q
```

Os testes rodam no processador. Para rodar só os rápidos, acrescente `-k "not end_to_end and not txt_to_validated"`.

## Antes de um pull request

- Uma mudança por pull request, com um teste que falha sem ela.
- Mudou respostas ou a escolha da skill? Traga os números de `benchmark/run.py` de antes e de depois, com os dois arquivos de resultado.
- Todos os conjuntos de perguntas publicados já foram usados. Para afirmar que algo melhorou, escreva perguntas novas primeiro, registre-as junto com a meta e rode uma vez.
- Conte também o que piorou.
- Pacotes `.nskill` vêm de estranhos. Um campo novo precisa de uma conferência em `nformat.py` e de uma linha em [docs/FORMAT.md](docs/FORMAT.md).
- Dados novos, de treino ou de teste, precisam vir com origem e licença. Sem isso não entram.

## O que mais ajuda

- Perguntas escritas por quem não escreveu o código.
- Resultados em outras placas, outros sistemas e outros modelos.
- Pacotes que o `validate` julga errado.
- Outros idiomas além de inglês e português.

As contribuições são publicadas sob a [licença](LICENSE) do projeto, CC BY-NC-SA 4.0.
