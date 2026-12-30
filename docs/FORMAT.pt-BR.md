# O formato .nskill, versão 2

[English](FORMAT.md) | **Português**. Se as duas páginas divergirem, vale a inglesa.

Um arquivo `.nskill` é um ZIP **sem compressão** com um `manifest.json` e arquivos de dados. Ele nunca contém código. Esta página descreve o que `nskills/nformat.py` aceita; se os dois divergirem, é um erro.

## Limites

| | |
|---|---|
| tipos de arquivo aceitos | `.json`, `.safetensors` |
| entradas | no máximo 64 além do manifesto, sem repetição (maiúsculas e minúsculas contam como iguais) |
| nomes | letras, dígitos, `_`, `-` e `/`; sem `..` e sem caminhos absolutos |
| pacote inteiro | 512 MiB |
| um arquivo JSON / manifesto | 64 MiB / 1 MiB |
| frases | 50.000 |

Quem lê carrega o arquivo uma vez, confere e usa exatamente o que conferiu.

## manifest.json

| campo | obrigatório | significado |
|---|---|---|
| `format_version` | sim | `2`. A versão 1 ainda é lida, mas a soma dela cobre só os arquivos |
| `name`, `version` | sim | até 64 letras, dígitos, `_`, `-` (a versão também aceita `.` e `+`) |
| `base_model` | sim | `{"id", "revision"}`: o modelo usado para compilar |
| `system_prompt` | sim | texto |
| `files` | sim | `{caminho: {"sha256", "bytes"}}` de cada outra entrada; nada fora da lista é aceito |
| `digest` | sim | SHA-256 do manifesto sem `digest` e `signature`, como JSON com as chaves em ordem |
| `language` | não | `en` (padrão) ou `pt` |
| `target` | não | impressão digital do modelo: tokenizador, modelo de conversa, camadas, largura, tipos de camada linear |
| `signature` | não | `{"key", "sig"}`: Ed25519 sobre `nskill signature 1\0` + digest |
| `adapter`, `source`, `compiler`, `created`, `license` | não | informação |

**Integridade não é autenticidade.** A soma mostra danos, e qualquer pessoa pode calcular outra. Só a assinatura diz qual chave fez o pacote, e quem lê precisa saber de quem é a chave. Ainda não há como revogar uma chave.

## Arquivos de dados

| caminho | conteúdo |
|---|---|
| `context/docs.json` | o texto. Em um documento compilado: `mode: "compiled"`, `title`, `text`, `statements`, `passages` (frases por trecho), `retrieval: "semantic"`, `tokens` (contados de novo pelo programa) |
| `context/source.json` | `{"text"}`: o arquivo original, palavra por palavra |
| `context/drafts.json` | frases que aceleram a escrita; nunca mudam uma resposta |
| `context/coverage.json` | `{"practice"}`: exemplos de treino por trás de cada frase. Sem registro completo, o adaptador não é usado |
| `selector/selector.json` | `strong`, `weak`, `namespace`, `ambiguous` (listas de palavras) e um classificador linear sobre a representação da frase (`coef`, `intercept`, `hi`, `lo`, `embedder`) |
| `precise/rules.json`, `precise/lookup.json` | regras declarativas (`all`, `any`, `none`, `answer`) e linhas de consulta (`terms`, `line`) |
| `adapter/*` | um adaptador LoRA simples no formato PEFT. DoRA, rsLoRA, postos por camada e módulos extras são recusados |
| `validation/selfcheck.json` | `[{"q", "a"}]`; `a` é `null` quando o texto não tem a resposta |

## O que pode ir para outro modelo

| | sem `adapter/` | com `adapter/` |
|---|---|---|
| texto, frases, seletor, autoteste | qualquer modelo | qualquer modelo |
| pesos | nenhum | só o modelo em `base_model`, com `target` igual |
| instala em outro modelo | sim | não |

Instalar não é o mesmo que ter sido testado. Veja a [matriz de compatibilidade](COMPATIBILITY.pt-BR.md).
