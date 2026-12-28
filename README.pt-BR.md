# Neural Skills

[English](README.md) | **Português**

**Transforme um arquivo de texto em uma skill que o seu modelo local instala, usa e remove. Quando a resposta não está no texto, ela diz que não sabe.**

![Status: experimental](https://img.shields.io/badge/status-experimental-orange) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Modelo: Qwen2.5-3B](https://img.shields.io/badge/modelo-Qwen2.5--3B-blue) [![Licença: CC BY-NC-SA 4.0](https://img.shields.io/badge/licen%C3%A7a-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE)

Você escreve um `.txt`. O compilador gera um pacote `.nskill` de dezenas de KB. O runtime o usa com um modelo de 3 bilhões de parâmetros, numa placa de 8 GB, sem internet depois da instalação.

```console
> python -m nskills ask oficina.nskill -q "Quanto custa a revisão completa?"
A revisão completa custa 190 reais.

> python -m nskills ask oficina.nskill -q "A oficina aceita cartão de crédito?"
A fonte não diz.
```

Saídas reais do [exemplo](examples/oficina.txt) deste repositório. O texto não fala de cartão.

## Resultados

### Prova mais recente: pequenos negócios

10 negócios inventados, 5 em inglês e 5 em português, com 140 perguntas. Os textos, as perguntas, os resultados brutos e o programa estão [neste repositório](benchmark), então **você mesmo pode refazer esta prova**. Depois da [instalação](#instalação), leva cerca de meia hora:

```
python benchmark/run.py result.json --set shops2.json --everyday everyday2.json --work work-shops2
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/empresas-dark.svg">
  <img src="docs/empresas-light.svg" alt="Limites: Neural Skills 87, versão anterior 28, documento 68, RAG 65, Agent Skill 68. Fatos: 90, 90, 90, 88, 75. Recusas: 100, 100, 75, 80, 92" width="100%">
</picture>

**Limite** é uma pergunta como "Posso cancelar 2 dias antes?" quando o texto diz "até 5 dias antes". O modelo acha a regra no texto, e um código comum compara os números, dias e horários. A resposta cita a regra. No exemplo em inglês:

```console
> python -m nskills ask bike-shop.nskill --skill bike-shop -q "Is the shop open on Thursday at 7 pm?"
Yes. The text says: "On Thursdays it stays open until 8 pm."
```

Com os 10 negócios instalados e **sem dizer qual**:

| | versão anterior | agora |
|---|---|---|
| limites: o negócio certo dá a resposta certa | 21,7 % | **86,7 %** |
| fatos: o negócio certo dá a resposta certa | 82,5 % | **90,0 %** |
| sem resposta no texto: uma skill recusa | 77,5 % | **85,0 %** |
| perguntas do dia a dia que ativam uma skill | 3 de 50 | 4 de 50 |

Passou em 5 de 6 [critérios fixados antes](benchmark/PROTOCOL.md). **Falhou no último:** no máximo 5 % das perguntas do dia a dia podem ativar uma skill, e foram 8 %.

O que você precisa saber sobre esta prova:

- **É a segunda tentativa.** Em um primeiro conjunto de 12 negócios, a versão daquele momento falhou em 3 de 5 critérios. Os erros foram corrigidos, e um novo conjunto foi usado uma vez. Ele foi escrito uns 40 minutos antes de as correções terminarem, pelo mesmo autor, então as regras podem servir melhor a ele do que às perguntas de um estranho.
- A mesma IA escreveu o código, os textos e as perguntas. Não é uma avaliação independente.
- O gráfico é generoso com todos: resposta sem um sim ou não claro conta como certa. Contando só sim ou não claros, os limites são 87 para o Neural Skills, 67 para o documento, 62 para o RAG e 23 para o Agent Skill.
- Três defeitos que esta prova revelou foram corrigidos depois, com testes: "we close at" não era entendido, o horário de dias úteis valia para o sábado, e uma pergunta em português foi respondida em chinês. Os números acima são de antes dessas correções.

### Documentos maiores, de outros autores

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prova-15-dark.svg">
  <img src="docs/prova-15-light.svg" alt="Média: Neural Skills 88,5; RAG 79,4; documento 76,2; Agent Skill 61,2" width="100%">
</picture>

A vantagem sobre o melhor rival é de **+9,2 pontos** (intervalo de 90 %: +5,0 a +13,3). Cada pergunta foi feita com a resposta presente no texto e com ela cortada. 30 documentos, 240 perguntas. Regras fixadas antes, execução única.

- **RAG:** o modelo recebe as 8 frases mais próximas da pergunta.
- **Documento:** o modelo recebe o texto inteiro.
- **Agent Skill:** o texto vai em um `SKILL.md` com instruções, inclusive a de não adivinhar.
- **"Diga se não consta":** pedido somado ao prompt para o modelo admitir quando não sabe.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prova-14-dark.svg">
  <img src="docs/prova-14-light.svg" alt="Neural Skills 87,5; melhor rival 78,8; melhor LoRA 74,4; Agent Skill 62,9; modelo sozinho 18,8" width="100%">
</picture>

O LoRA foi treinado por documento com parâmetros fixos, sem busca dos melhores.

<details>
<summary><b>Tabela completa desta prova, com tempos</b></summary>

| | acerta quando há resposta | nega quando não há | média | tempo quando há resposta |
|---|---|---|---|---|
| **Neural Skills** | 87,9 % | 89,2 % | **88,5 %** | 0,93 s |
| Neural Skills, versão anterior | 86,2 % | 90,8 % | 88,5 % | 2,78 s |
| RAG + "diga se não consta" | 72,5 % | 86,2 % | 79,4 % | 1,12 s |
| Documento + "diga se não consta" | 75,8 % | 76,7 % | 76,2 % | 1,27 s |
| RAG + "diga se não consta" + resposta curta | 87,5 % | 56,2 % | 71,9 % | 0,41 s |
| Documento + "diga se não consta" + resposta curta | 83,8 % | 51,7 % | 67,7 % | 0,86 s |
| Agent Skill | 85,4 % | 37,1 % | 61,2 % | 1,07 s |
| Agent Skill + resposta curta | 87,9 % | 23,3 % | 55,6 % | 0,91 s |

RTX 4060 Ti de 8 GB. O tempo é a mediana, com o modelo já carregado.

</details>

Com resposta curta, os rivais empatam nos acertos. **A vantagem está em saber quando calar.**

### Passou em 4 de 5 critérios

| critério, fixado antes da prova | resultado | |
|---|---|---|
| Acima do melhor rival | +9,2 pontos | ✅ |
| Não pior que a versão anterior | igual | ✅ |
| No máximo metade do tempo da versão anterior | 0,93 s contra 2,78 s | ✅ |
| Perguntas do dia a dia não ativam uma skill | 0 de 100 ativaram | ✅ |
| 30 skills instaladas, sem dizer qual usar | achou a certa em 87,1 % (mínimo 80), mas negou só **72,5 %** das perguntas sem resposta (mínimo 75) | ❌ |

Esses resultados são da primeira versão. A escolha da skill sem nome mudou desde então; veja abaixo.

### Perguntar sem dizer qual skill

Se você não disser qual skill quer, o programa lê as 4 mais próximas e responde com a que tem a resposta. **Se várias tiverem, cada uma dá a sua**, com o nome na frente:

```console
> python -m nskills ask barbearia.nskill petshop.nskill -q "Quanto tempo leva?"
petshop: O banho leva 1 hora.
barbearia: 30 minutos
```

O que ainda é fraco:

- **Nem todo negócio que poderia responder responde.** Na versão em inglês do exemplo acima, só a barbearia respondeu.
- **Perguntas do dia a dia com número são as mais difíceis.** "5 da tarde é tarde para um café?" ativou uma skill, que recusou. Em desenvolvimento isso aconteceu em 6 de 24 perguntas desse tipo e em 5 de 150 comuns.
- Algumas perguntas sem resposta no texto ainda vão para o modelo puro, que pode inventar: 6 de 40 na prova mais recente.
- Uma pergunta de cliente vai para a skill mais próxima, mesmo que você pensasse em um negócio não instalado. Em geral a skill recusa.

**Use `--skill NOME` sempre que souber qual skill quer.** Continua sendo o jeito mais seguro.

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
| `ask PACOTE... --skill NOME -q "PERGUNTA"` | pergunta; sem `--skill`, escolhe sozinho (veja [acima](#perguntar-sem-dizer-qual-skill)); sem `-q`, o modelo fica carregado e responde uma pergunta por linha |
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
- As perguntas e as regras de correção das provas foram escritas pela mesma IA que ajudou a desenvolver o projeto. Não houve avaliação independente.
- Os 30 documentos são inéditos, mas parte vem de coleções públicas que já tinham aparecido no desenvolvimento.
- Os documentos maiores são de terceiros e não estão aqui, então **aquelas duas provas antigas não podem ser refeitas com este repositório**. A mais recente pode.
- Documentos de até 3.500 tokens foram avaliados. Um texto de 8.300 tokens também foi testado. Acima de 9.000 tokens só os três trechos mais próximos são lidos, e perguntas que dependem de duas partes do texto costumam falhar (6 de 24 encontradas).
- O detector às vezes nega um fato que está no texto.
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
- O detector foi treinado com documentação técnica, skills e arquivos de texto de programas instalados na máquina do autor. As licenças são variadas e **não foram conferidas uma a uma**. Os textos não são distribuídos aqui.
- Os modelos baixados seguem as próprias licenças: Qwen Research License (Qwen2.5-3B) e MIT (multilingual-e5-small).

Built with Qwen.
