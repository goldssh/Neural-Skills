# Neural Skills

[English](README.md) | **Português**

**Transforme um arquivo de texto em uma skill que o seu modelo local instala, usa e remove. Diga qual skill quer, e ela avisa quando a resposta não está no texto.**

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

### Todos os modelos testados

![Todos os modelos testados, respostas certas, Neural Skills contra uma Agent Skill comum. Qwen 3B: 90,1 e 83,1%; enciclopédia: 71,9 e 41,1%. Haiku 5.5: 90,5 e 87,5%. Sonnet 5.5: 93,5 e 94,5%. Opus 5.5: 95,5 e 96%. GPT-6 Luna: 88 e 86%. Teste mais novo: Haiku 83,8 e 72,7, Sonnet 85,9 e 90,9, Opus 89,9 e 92,9%. Custo de 100 perguntas: US$ 0,07 e 0,15, 1,14 e 2,01, 2,35 e 3,49](docs/models-pt.svg)

- **Modelo pequeno, local: mais respostas certas.** Em sete testes com textos curtos inéditos, 997 de 1.106 contra 919 da Agent Skill: +7,1 pontos (intervalo de 95%: +4,7 a +9,4).
- **Claude: mais ou menos os mesmos acertos por cerca de metade a dois terços do preço**, e mais rápido. Mais acertos, só no Haiku ficou demonstrado. No teste mais novo, Sonnet e Opus acertaram um pouco menos.
- **GPT: cedo para dizer.** Um teste pequeno depois de um conserto, e uma derrota antes dele. O Gemini não foi testado.

### No modelo pequeno, local

![No modelo pequeno, todas as perguntas de 10 textos curtos: Neural Skills 93,3%, Agent Skill 78,0%, melhor RAG 76,7%. Enciclopédia: 71,9, 41,1 e 57,2%](docs/local-pt.svg)

**Acerta mais que a Agent Skill e que o RAG, em textos curtos e em artigos de enciclopédia.** A vantagem vem de duas coisas:

- **Aplicar regras** ("posso cancelar 2 dias antes?" quando o texto diz "até 5 dias antes"): 88% contra 58%.
- **Dizer que o texto não responde**, em vez de inventar: na enciclopédia, 74% contra 15% da Agent Skill e 48% do RAG.

| Neural Skills menos o rival | Agent Skill | melhor RAG |
|---|---|---|
| 150 perguntas em textos curtos (intervalo de 95%) | **+15,3** (+10,7 a +20,0) | **+16,7** (+12,0 a +22,0) |
| 150 outras perguntas, em 10 textos curtos mais novos | **+6,0** (+2,7 a +9,3) | **+13,3** (+6,7 a +20,7) |
| Mais 150, em outros 10 textos curtos | +6,7 (−0,7 a +14,7) | **+10,7** (+3,3 a +18,7) |
| Mais 150 | **+8,0** (+2,7 a +14,0) | **+11,3** (+6,0 a +16,7) |
| Mais 150 | +2,7 (−3,3 a +9,3) | **+7,3** (+1,3 a +12,7) |
| Mais 150 | +4,0 (−0,7 a +7,3) | **+8,7** (+4,0 a +14,0) |
| Mais 206, o mais novo | **+6,8** (+0,5 a +13,1) | não medido |
| **Os sete testes em textos curtos juntos** | **+7,1** (+4,7 a +9,4) | **+11,6** (+8,9 a +14,2) |
| 800 perguntas em 40 artigos de enciclopédia | **+30,8** (+27,4 a +34,1) | **+14,6** (+11,1 a +18,0) |

O que você precisa saber sobre esta prova:

- **A vantagem depende dos textos.** A diferença para a Agent Skill ficou entre 2,7 e 15,3 pontos, e em três dos sete testes em textos curtos ela pode ser acaso. O programa mudou um pouco entre os testes.
- **Ele recusa demais.** No teste mais novo, respondeu "a fonte não diz" a 18 de 170 perguntas que o texto responde; a Agent Skill fez isso 3 vezes. Em troca, não inventou nada em 36 perguntas sem resposta, contra 3 vezes.
- **Achar um fato que está no texto não é um ponto forte.** Nos 10 primeiros textos curtos ele empata com a Agent Skill (94% cada), e na enciclopédia também (70% contra 68%). Nos dois grupos seguintes de textos curtos a Agent Skill achou mais: 99 de 100 fatos, contra 94.
- Os 10 textos curtos e as perguntas deles foram escritos pela mesma IA que ajudou a construir o projeto. As perguntas de enciclopédia (SQuAD 2.0) são de outras pessoas.
- O detector foi treinado com outros artigos do SQuAD, então enciclopédia é um tipo de texto que ele já praticou. Em outro tipo de prosa, a vantagem pode ser menor. Nenhum artigo se repete entre o treino e a prova. Duas das 800 perguntas também aparecem no treino, sobre outros artigos; sem todas as perguntas parecidas com alguma do treino, a vantagem sobre o RAG se mantém (+15,4) e a vantagem sobre a Agent Skill cai para +25,1.
- **Correção:** versões desta página anteriores a 29 de dezembro de 2026 mostravam a Agent Skill bem pior, porque o nosso teste dava a ela instruções que confundiam o modelo pequeno. Aqueles números foram retirados.

### No Claude Code, com modelos grandes

Um texto longo também pode virar um **plugin do Claude Code**: os trechos certos chegam junto com a sua pergunta. Não precisa de placa de vídeo, e o plugin fica pronto em cerca de um segundo.

```
python -m nskills export manual.txt plugin-manual --hook
claude --plugin-dir plugin-manual
```

**Nas perguntas que precisam de dois trechos, o Haiku, que é o modelo menor, acerta bem mais com ele do que com uma Agent Skill. Nas outras perguntas, acerta praticamente o mesmo e custa menos. Em [tarefas de programação](#tarefas-de-programação) não economiza nada.**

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
- **O plugin agora deixa em paz as mensagens sem relação:** em 7 textos longos que ele nunca tinha visto, juntou trechos a 2,3% delas (1 em 43), contra 30% na versão anterior. Perguntas de conhecimento geral escapam mais (3,7%) do que pedidos de programação (0,2%). Quando a conversa já foi sobre o seu texto, ele é menos rígido: 7%.
- **O preço:** ele se cala em 8% das primeiras perguntas que são sobre o texto, e em 35% num texto muito variado (35 artigos de enciclopédia juntos). O agente então abre a skill sozinho: em 30 perguntas assim, o Haiku fez isso todas as vezes e acertou 25, contra 24 com a versão anterior, mas levou uns 2 segundos a mais. (Os pedidos citavam o nome do texto, o que facilita em relação ao uso real.)
- **Correção:** esta página dizia 1 em cada 7 mensagens sem relação. Isso vinha de só dois textos; em mais textos, a versão antiga deixava passar de 15 a 80%.
- Estas tabelas foram medidas antes de o plugin tratar tarefas de um jeito e perguntas de outro. 392 das 400 perguntas ainda recebem exatamente os mesmos trechos; as outras 8 não têm ponto de interrogação e agora recebem mais. Com o plugin mais rígido descrito abaixo, 9 das 400 não receberiam nada se abrissem a conversa.
- **Teste mais novo, com o plugin mais rígido e dois textos longos inéditos, um deles inventado, para nenhum modelo saber de cor** (99 perguntas, contra uma Agent Skill com busca): Haiku 83 contra 72, Sonnet 85 contra 90, Opus 89 contra 92, custando de 41 a 47% menos. Os três juntos: +1,0 (−3,4 a +5,1). O nosso critério era o intervalo começar acima de −3, então **este teste não passou**: no Sonnet e no Opus, espere mais ou menos os mesmos acertos, ou um pouco menos, por cerca de metade do preço.
- **GPT, primeira medição** (gpt-6-luna no Codex, `nskills export` sem `--hook`): nas mesmas perguntas, 57 certas contra 68 da Agent Skill. Muitas vezes ele abria a skill e não rodava a busca. A exportação agora manda buscar; em 50 perguntas novas, acertou 44, contra 41 com a exportação antiga e 43 com a Agent Skill. Essas diferenças podem ser acaso. O Gemini não foi testado.
- As perguntas são de outras pessoas. Os custos são a estimativa que o Claude Code mostra, com 10 perguntas por conversa.

#### Tarefas de programação

25 funções pequenas para escrever em Python, cada uma seguindo regras que só estão em um manual de empresa com 58.000 caracteres. O código foi executado em casos escondidos.

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| Tarefas certas: o plugin e as duas Agent Skills | todas | todas | todas |
| Custo do plugin contra a Agent Skill mais barata | **17% a mais** | **6% a mais** | **6% a mais** |

**Nenhuma vantagem em qualidade, e a nossa meta de custar 15% menos não foi cumprida.** As tarefas eram fáceis demais para separar os métodos: sem o manual, o Haiku não acertou nenhuma; com ele, todos os métodos acertaram todas. O plugin precisou de menos chamadas de ferramenta (1,5 a 1,8 por tarefa, em vez de 3,8 a 5,0) e foi de 13 a 25% mais rápido no Sonnet e no Opus, mas mais lento no Haiku. Com 25 tarefas em uma conversa longa, também não economizou. No Haiku, a conta vale para as 8 tarefas que eram novas para o plugin. As tarefas foram escritas pela mesma IA do projeto, e três delas podiam ser lidas de dois jeitos, então as duas leituras contam. [Tarefas e resultados](benchmark/coding).

#### Tabelas completas, uma por modelo

![No Claude Code, Haiku 5.5](docs/agent-haiku-pt.svg)

![No Claude Code, Sonnet 5.5](docs/agent-sonnet-pt.svg)

![No Claude Code, Opus 5.5](docs/agent-opus-pt.svg)

### O que melhorou

![Esta versão contra a anterior, modelo pequeno local. Dizendo a skill: 86,4 e 82,5%. Sem dizer: 83 e 74,3%. Aplicar uma regra: 76,7 e 70%. Enciclopédia: 71,9 e 63,5%. Comparar dois textos: 48,1 e 4%. Mensagens sem relação que receberam trechos do plugin: 2,3 e 30,4%. Perguntas do dia a dia que ativaram uma skill: 3,3 e 6,7%](docs/improvement-pt.svg)

Em 206 perguntas inéditas sobre 10 textos novos, esta versão acertou mais que a que estava aqui antes: **+3,9 pontos dizendo a skill** (intervalo de 95%: +1,9 a +6,4) e **+8,7 sem dizer** (+4,4 a +13,6). No plugin para o Claude, o que ficou demonstrado é que ele deixa em paz as mensagens sem relação; as duas versões não responderam às mesmas perguntas, então não há número para acertos.

#### Todas as versões, mesmas perguntas

![Todas as versões em 150 perguntas inéditas. Aplica a regra: 88,3% agora, 86,7% na versão anterior, 33,3% nas duas antes dela. Sem dizer a skill: 88,3, 73,3, 21,7 e 10,0%. Admite que não está no texto, sem dizer a skill: 90, 80, 65 e 10%. Perguntas comuns que ativam uma skill: 4, 5, 4 e 0 de 40](docs/versions-pt.svg)

Este gráfico foi feito antes do jeito atual de escolher a skill sozinho; sobre ele, veja [abaixo](#perguntar-sem-dizer-qual-skill-experimental). A versão anterior foi testada com pacotes feitos pelo compilador novo; as duas mais antigas, com pacotes feitos pelo compilador delas.

O que esta versão acrescenta:

- **Um detector novo**, que decide se o texto responde à pergunta: na enciclopédia, 71,9% de acertos contra 63,5% antes.
- **Muito menos intromissão** quando você não diz a skill: 2 de 200 perguntas do dia a dia ativam uma skill, em vez de 20 (medições seguintes: 4 de 200, 2 de 60 e 2 de 60), com [tantos acertos quanto antes](#perguntar-sem-dizer-qual-skill-experimental).
- **Mais regras comparadas por código**: garantias, "a cada 60 dias", "menores de 7 não podem", exceções e horários de funcionamento.
- **Comparação entre dois textos** ("qual é mais barato, A ou B?", modelo local, sem dizer a skill): cada metade é perguntada ao seu próprio texto, e a resposta traz os dois fatos, sem dizer qual é maior. Funciona em parte: em dois conjuntos inéditos, os dois fatos vieram certos em 15 de 25 e 11 de 29 (1 de 25 antes). Um jeito de perguntar que ele não conhece recebe "A fonte não diz", e 3 das 54 respostas deram um número errado ou enganoso.
- **O compilador** aceita textos curtos que antes recusava.
- **O plugin do Claude Code** acha os dois trechos quando a pergunta precisa de dois.

Num conjunto anterior, de 150 perguntas curtas, o ganho dizendo a skill foi de uma pergunta só.

### Perguntar sem dizer qual skill (experimental)

Se você não disser qual skill quer, o programa primeiro decide se a pergunta é sobre algum dos seus textos. Se for, lê os 4 mais próximos e responde com o que tem a resposta. Se vários tiverem, cada um dá a sua, com o nome na frente.

```console
> python -m nskills ask barbearia.nskill petshop.nskill -q "Quanto tempo leva?"
petshop: O serviço leva cerca de duas horas.
barbearia: Meia hora.
```

Medido com 10 skills novas instaladas, 150 perguntas sobre elas e 200 perguntas do dia a dia digitadas por pessoas de verdade:

| | agora | jeito antigo de escolher |
|---|---|---|
| perguntas do dia a dia que ativaram uma skill (meta: no máximo 5) | **2 de 200** | 20 de 200 |
| o texto tem a resposta: acertos | 95 de 110 | 95 de 110 |
| o texto não tem a resposta: uma skill avisa | 37 de 40 | 36 de 40 |
| todas as 150 perguntas | 88,0% | 87,3% |

Dizendo a skill, as mesmas perguntas tiveram 90,7%, então escolher sozinho custa 2,7 pontos (meta: no máximo 3). **As cinco metas desta prova foram cumpridas, algumas por pouco.** O ganho está nas perguntas do dia a dia; em acertos, é empate com o jeito antigo.

- **Perguntas de outras pessoas:** 104 primeiras mensagens a dois órgãos públicos (Doc2Dial, em inglês) chegaram todas a uma skill, 98 delas ao documento certo. Com esses textos instalados, 1,5 e 3% das perguntas do dia a dia ativaram uma skill.
- **Ainda erra quando a pergunta esconde o assunto.** "O que preciso levar?" era para o curso de costura e foi para o cineclube.
- Quando o modelo comum responde, o programa marca a resposta com `NOT FROM YOUR TEXTS` (não veio dos seus textos). O aviso sai pela saída de erros, então um script que lê só a resposta não o vê.

Use `--skill NOME` sempre que souber qual quer. Com `--only-skills`, o programa diz que nenhuma skill serve, em vez de responder de memória.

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
python install.py
.venv\Scripts\activate
```

No Linux, ative com `source .venv/bin/activate`. O instalador deixa tudo dentro da pasta e baixa cerca de 7 GB de modelos; se parar no meio, rode de novo.

Só quer o plugin do Claude Code? Pule a instalação: o `export` precisa só do Python. [O que funciona com o quê](docs/COMPATIBILITY.pt-BR.md).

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
- `nskills/about.json` foi ajustado sobre os estados internos do Qwen2.5-3B-Instruct e segue a mesma **Qwen Research License**.
- Os conjuntos `squad2.json` e `agent-*.json` em `benchmark/` têm texto e perguntas do SQuAD 2.0 e do HotpotQA, ambos sob **CC BY-SA 4.0**, recortados e reorganizados. O mesmo vale para `articles40.json` e os resultados feitos com ele.
- O detector foi treinado com o **SQuAD 2.0** (CC BY-SA 4.0) e com 250 manuais, skills e arquivos de texto de programas da máquina do autor. Cerca de quatro em cada cinco são MIT ou Apache 2.0. **Os outros não têm licença que encontrássemos, ou têm uma copyleft, ou reservam todos os direitos.** Esses textos não são distribuídos aqui, e se eles obrigam os pesos a algo é uma questão jurídica em aberto.
- Os modelos baixados seguem as próprias licenças: Qwen Research License (Qwen2.5-3B) e MIT (multilingual-e5-small).

Parte por parte, com as fontes: [docs/LICENSES.pt-BR.md](docs/LICENSES.pt-BR.md).

Built with Qwen.
