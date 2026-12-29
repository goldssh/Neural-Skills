# Neural Skills

[English](README.md) | **Português**

**Transforme um arquivo de texto em uma skill que o seu modelo local instala, usa e remove. Quando a resposta não está no texto, ela diz que não sabe.**

![Status: experimental](https://img.shields.io/badge/status-experimental-orange) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Modelo: Qwen2.5-3B](https://img.shields.io/badge/modelo-Qwen2.5--3B-blue) [![Licença: CC BY-NC-SA 4.0](https://img.shields.io/badge/licen%C3%A7a-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE)

Você escreve um `.txt`. O compilador gera um pacote `.nskill` de dezenas de KB. O runtime o usa com um modelo de 3 bilhões de parâmetros, numa placa de 8 GB, sem internet depois da instalação. Um texto longo também pode virar um [plugin do Claude Code](#no-claude-code-com-modelos-grandes).

```console
> python -m nskills ask oficina.nskill -q "Quanto custa a revisão completa?"
A revisão completa custa 190 reais.

> python -m nskills ask oficina.nskill -q "A oficina aceita cartão de crédito?"
A fonte não diz.
```

Saídas reais do [exemplo](examples/oficina.txt) deste repositório. O texto não fala de cartão.

## Resultados

### No modelo pequeno, local

![No modelo pequeno, todas as perguntas: Neural Skills 93,6%, Agent Skill 84,3%, melhor RAG 81,4%, melhor documento 79,3%, modelo sozinho 21,4%. Enciclopédia: 62,5, 41,0, 61,5, 51,0 e 18,0%](docs/local-pt.svg)

A vantagem vem de **aplicar regras** ("posso cancelar 2 dias antes?" quando o texto diz "até 5 dias antes"). Em fatos simples, e em admitir que o texto não diz, uma Agent Skill bem instruída vai praticamente igual.

O que você precisa saber sobre esta prova:

- **Nas perguntas de enciclopédia, só empatamos com um bom RAG** (+1,0 ponto, margem de −5,5 a +8,0), e falhamos nas nossas duas metas. Dos nossos 25 erros em perguntas com resposta, 15 foram "a fonte não diz" quando o texto dizia.
- Os 10 textos curtos e as perguntas deles foram escritos pela mesma IA que ajudou a construir o projeto. As perguntas de enciclopédia (SQuAD 2.0) são de outras pessoas.
- **Correção:** versões antigas desta página mostravam a Agent Skill bem pior. O nosso teste dava a ela instruções numeradas, e o modelo pequeno muitas vezes respondia só o número de uma instrução. Com instruções melhores, ela sobe de 58% para 81% em um dos nossos conjuntos. Aqueles números foram retirados, e os outros métodos foram medidos de novo com as mesmas instruções.

### No Claude Code, com modelos grandes

Um texto longo também pode virar um **plugin do Claude Code**: os trechos certos chegam junto com a sua pergunta. Não precisa de placa de vídeo, e o plugin fica pronto em cerca de um segundo.

```
python -m nskills export manual.txt plugin-manual --hook
claude --plugin-dir plugin-manual
```

**Nas perguntas que precisam de dois trechos, o Haiku, que é o modelo menor, acerta bem mais com ele do que com uma Agent Skill. No resto, acerta praticamente o mesmo, e sempre custa menos.**

| 200 perguntas de dois trechos | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| **Plugin do Neural Skills** | **88,5% · US$ 0,08** | **90% · US$ 1,33** | **94% · US$ 2,83** |
| Agent Skill com busca | 73% · US$ 0,14 | 87% · US$ 1,96 | 94,5% · US$ 3,63 |
| Diferença (intervalo de 95%) | **+15,5** (+9,0 a +22,0) | +3,0 (−1,0 a +7,5) | −0,5 (−3,5 a +2,5) |

| 200 perguntas comuns | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| **Plugin do Neural Skills** | **90,5% · US$ 0,07** | **93,5% · US$ 1,14** | **95,5% · US$ 2,35** |
| Agent Skill com índice | 87,5% · US$ 0,15 | 94,5% · US$ 2,01 | 96% · US$ 3,49 |
| Agent Skill com busca | 86% · US$ 0,16 | 92,5% · US$ 2,29 | 96% · US$ 4,05 |

O segundo número é o custo de 100 perguntas.

- **Só o ganho no Haiku está comprovado.** No Sonnet e no Opus a diferença pode ser acaso: leia como empate, custando de 22 a 43% menos que a Agent Skill mais barata.
- **O que mudou nesta versão:** a busca enchia todos os lugares com trechos sobre uma só das duas coisas perguntadas. Agora cada trecho escolhido abre espaço para o que ainda falta. Na prova anterior, o plugin ficou 7 pontos atrás no Sonnet e 3 no Opus.
- **Aqui não dá para chegar a 100%.** Na prova anterior, 5 de 100 perguntas de dois trechos foram erradas por todos os modelos e métodos. Várias das respostas esperadas estão, elas mesmas, erradas.
- **A maior parte da economia vem da primeira pergunta** quando a alternativa é o texto inteiro no SKILL.md: as seguintes custam quase o mesmo no Sonnet e no Opus. Medimos isso só com a versão anterior do plugin.
- **Aqui só testamos textos em inglês.** A versão em português do plugin tem as mesmas regras, mas não foi medida em modelos grandes.
- O plugin adivinha se a mensagem é sobre o seu texto. No desenvolvimento, ele juntou trechos a cerca de 1 em cada 7 mensagens sem relação, o que gasta alguns tokens.
- As perguntas são de outras pessoas. Os custos são a estimativa que o Claude Code mostra, com 10 perguntas por conversa.

<details>
<summary><b>Tabelas completas, uma por modelo</b></summary>

![No Claude Code, Haiku 5.5](docs/agent-haiku-pt.svg)

![No Claude Code, Sonnet 5.5](docs/agent-sonnet-pt.svg)

![No Claude Code, Opus 5.5](docs/agent-opus-pt.svg)

</details>

### Todas as versões, mesmas perguntas

![Todas as versões. Aplica a regra: 88,3% agora, 33,3% nas duas anteriores. Sem dizer a skill: 78,3, 30,0 e 18,3%. Fatos seguem em 97,5%. Perguntas comuns que ativam uma skill: 6, 6 e 1 de 50](docs/versions-pt.svg)

O que esta versão acrescenta:

- **Regras com horários, dias e limites** são comparadas por código, não adivinhadas pelo modelo.
- **Plugin para o Claude Code** (`export --hook`), feito direto de um `.txt`.
- **Textos de até 9.000 tokens** são lidos inteiros; antes o limite era 6.000.
- **`--only-skills`**: quando nenhuma skill serve para a pergunta, ele avisa em vez de responder de memória.
- **Pacotes assinados** (opcional): a assinatura mostra qual chave fez o pacote.
- **Textos em português** que antes eram confundidos com inglês agora são reconhecidos.

Fatos simples e a enciclopédia não melhoraram entre as versões.

### Perguntar sem dizer qual skill (experimental)

Se você não disser qual skill quer, o programa lê as 4 mais próximas e responde com a que tem a resposta. Se várias tiverem, cada uma dá a sua, com o nome na frente.

```console
> python -m nskills ask barbearia.nskill petshop.nskill -q "Quanto tempo leva?"
petshop: O banho leva 1 hora.
barbearia: 30 minutos
```

**Não atingiu as nossas metas.** Recusou 75% das perguntas sem resposta (meta: 85%), e 6 de 50 perguntas do dia a dia ativaram uma skill (meta: no máximo 2). Use `--skill NOME` sempre que souber qual quer, ou acrescente `--only-skills`.

### Em pesquisa: aprender um procedimento

O modelo consegue aprender uma regra, em vez de consultá-la? Demos a ele o texto de uma regra e 4 exemplos resolvidos. Ele escreveu 192 pequenos programas, e os exemplos escolheram o certo. Em duas regras que ele nunca tinha visto, com 180 perguntas:

| | acertos |
|---|---|
| o programa, executado direto | **100%** |
| um adaptador treinado, **sem o texto** | **85,8%** |
| o modelo lendo o texto | 62,8% |
| o texto mais os mesmos 4 exemplos | 32,2% |
| um adaptador treinado só nos 4 exemplos | 9,4% |

Eram duas regras curtas de aritmética, escritas pelo autor do método. **Isto ainda não está no programa.**

## Como funciona

```mermaid
flowchart LR
    A[Texto .txt] --> B[Compilador]
    B --> C[Pacote .nskill]
    C --> D[Runtime]
    Q[Pergunta] --> D
    D --> E{"O texto responde?"}
    E -->|sim| F[Resposta]
    E -->|não| G["A fonte não diz."]
```

- **Compilador:** lê o texto, separa as afirmações, cria um seletor e um autoteste. Nenhum peso é treinado por documento.
- **Contexto preparado:** o documento fica guardado como estado de atenção já calculado, junto das 8 frases mais próximas da pergunta. É daqui que vêm os fatos.
- **Detector neural:** um adaptador de 23 MB, um só para todas as skills, decide se o texto responde à pergunta.
- **O modelo nunca é alterado:** as skills trabalham ao lado dele, e nada é escrito nos pesos.
- **Pacotes seguros:** um `.nskill` tem só dados, nenhum código. Tamanho, conteúdo e somas de verificação são conferidos antes de instalar. As somas revelam dano, não falsificação; uma assinatura mostra qual chave fez o pacote.

## Instalação

Precisa de Python 3.12 ou mais novo e de uma placa NVIDIA com 8 GB. Testado no Windows 11 (Python 3.12) e no Ubuntu dentro do WSL 2 (Python 3.14), os dois no mesmo computador.

```
git clone https://github.com/goldssh/Neural-Skills.git
cd Neural-Skills
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python download_models.py
```

No Linux, ative com `source .venv/bin/activate` e pule a linha do `pip install torch`: o pacote comum já aceita a placa.

O último comando baixa cerca de 7 GB para a pasta `models`.

## Uso

```
python -m nskills compile examples/oficina.txt oficina.nskill --name oficina
python -m nskills ask oficina.nskill --skill oficina -q "Quanto custa a revisão completa?"
```

| comando | o que faz |
|---|---|
| `compile TEXTO SAIDA --name NOME` | cria o pacote |
| `ask PACOTE... --skill NOME -q "PERGUNTA"` | pergunta; sem `--skill`, escolhe sozinho (veja [acima](#perguntar-sem-dizer-qual-skill-experimental)), e `--only-skills` impede que responda de memória; sem `-q`, o modelo fica carregado e responde uma pergunta por linha |
| `export TEXTO-OU-PACOTE PASTA --hook` | faz um plugin do Claude Code a partir de um texto longo (acima de 6.000 caracteres); rode no mesmo tipo de sistema que vai usá-lo; sem `--hook`, uma pasta de skill comum |
| `verify PACOTE` | confere se o pacote está íntegro e diz quem assinou, se alguém assinou |
| `key ARQUIVO`, `sign PACOTE ARQUIVO` | opcional: cria uma chave privada e assina um pacote com ela (precisa de `pip install cryptography`) |
| `inspect PACOTE` | mostra os dados do pacote |
| `validate PACOTE` | roda o autoteste completo |

- **Compilar** leva uns 2 minutos por documento (mediana de 128 s, máximo de 213 s), fora o carregamento do modelo.
- **Cada comando carrega o modelo**, o que levou de 17 segundos a 1 minuto aqui. Para várias perguntas, use `ask` sem `-q`.

Testes, depois de baixar os modelos (não usam a placa de vídeo e levam de 5 a 10 minutos):

```
python -m pytest tests -q
```

## Limites

- Os fatos vêm do **contexto**, não de aprendizado nos pesos. A parte neural é o detector. Ensinar os fatos aos pesos ainda é pesquisa. Em desenvolvimento, com 3 documentos, um adaptador treinado respondeu sem o texto 71 % de 42 perguntas novas, contra 17 % do modelo puro. Mas recusou só 14 % das perguntas sem resposta e piorou as respostas quando o texto estava presente. Por isso fica desligado.
- Testado para uso só com **Qwen2.5-3B-Instruct**, em uma placa de 8 GB, com uma semente. Não é compatível com qualquer modelo.
- Não houve avaliação independente. As regras e a correção das provas foram escritas pela mesma IA que ajudou a desenvolver o projeto, assim como as perguntas dos textos curtos. As do SQuAD e do HotpotQA são de outras pessoas.
- Documentos de até 3.500 tokens foram avaliados. Um texto de 8.300 tokens também foi testado. Acima de 9.000 tokens só os três trechos mais próximos são lidos, e uma mensagem com duas perguntas separadas costuma receber só uma resposta (as duas em 6 de 24).
- O detector às vezes nega um fato que está no texto, principalmente em prosa de enciclopédia.
- O modelo pequeno ainda pode raciocinar errado. Horários, dias, máximos e mínimos simples agora são comparados por código. O resto, como "Quem tem 16 anos pode treinar sem professor?", ainda depende do modelo.
- O autoteste (`validate`) reprovava muitos pacotes bons. Com a regra nova, 54 de 60 pacotes antigos passam, em vez de 36. De 10 pacotes bons ele aprovou 8, e reprovou todos os 20 com o texto trocado ou pela metade. **Mas 3 de 10 pacotes com todos os números trocados ainda passaram**, então confira você mesmo os números importantes. Com menos de 12 perguntas ele prova pouco; nesse caso o relatório mostra `selfcheck_conclusive: false`.
- Só português e inglês.

Alguns comentários do código citam arquivos de pesquisa (`src/...`, `PILOT...`) que não fazem parte deste repositório.

## Licenças

Copyright (c) 2026 goldssh. O código, os gráficos e a documentação usam a **[CC BY-NC-SA 4.0](LICENSE)**. Em resumo:

- **Pode** usar, estudar, modificar e compartilhar, dando crédito e indicando o que mudou.
- **Não pode** usar para fins comerciais.
- **Quem compartilhar uma versão modificada** precisa usar a mesma licença.

O código é aberto para uso não comercial. O texto completo em [LICENSE](LICENSE) é o que vale. As partes abaixo têm licença própria:

- `nskills/detector/` é derivado do Qwen2.5-3B-Instruct e segue a **Qwen Research License**, só para uso não comercial. O texto está em `nskills/detector/LICENSE`.
- Os conjuntos `squad2.json` e `agent-*.json` em `benchmark/` têm texto e perguntas do SQuAD 2.0 e do HotpotQA, ambos sob **CC BY-SA 4.0**, recortados e reorganizados.
- O detector foi treinado com documentação técnica, skills e arquivos de texto de programas instalados na máquina do autor. As licenças são variadas e **não foram conferidas uma a uma**. Os textos não são distribuídos aqui.
- Os modelos baixados seguem as próprias licenças: Qwen Research License (Qwen2.5-3B) e MIT (multilingual-e5-small).

Built with Qwen.
