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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/prova-15-dark.svg">
  <img src="docs/prova-15-light.svg" alt="Média: Neural Skills 88,5; RAG 79,4; documento 76,2; Agent Skill 61,2" width="100%">
</picture>

A vantagem sobre o melhor rival é de **+9,2 pontos** (intervalo de 90 %: +5,0 a +13,3). Cada pergunta foi feita com a resposta presente no texto e com ela cortada. Regras fixadas antes, execução única.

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
<summary><b>Tabela completa da prova mais recente, com tempos</b></summary>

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

Esses resultados são da versão anterior ao conserto abaixo. Os três primeiros critérios dizem qual skill usar, então o conserto não mexe neles.

### Perguntar sem dizer qual skill

A prova acima mostrou um defeito: perguntas curtas com palavras comuns, como "Aceita cartão?", eram tratadas como conversa e respondidas pelo modelo puro. No exemplo em inglês isso aconteceu em 4 de 6 perguntas. **Agora não acontece em nenhuma das 6.**

O conserto foi medido uma única vez em 10 textos curtos novos, em inglês e português, com regras e limites fixados antes:

| sem dizer a skill | antes | depois | limite |
|---|---|---|---|
| 10 skills instaladas: acha a certa | 81,7 % | **86,7 %** | mínimo 80 % |
| 10 skills instaladas: uma skill nega quando não há resposta | 3,3 % | **93,3 %** | mínimo 75 % |
| 1 skill instalada: chega a ela quando há resposta | 86,7 % | **96,7 %** | mínimo 80 % |
| 1 skill instalada: nega quando não há resposta | 3,3 % | **96,7 %** | mínimo 75 % |
| perguntas do dia a dia que ativam uma skill, 10 instaladas | 0 % | 2,5 % | máximo 5 % |

60 perguntas com resposta, 60 sem e 80 do dia a dia. O "antes" é a regra antiga aplicada às mesmas medições, assim como as linhas com 1 skill.

**Depois dessa prova veio mais uma mudança:** uma pergunta de cliente agora vai primeiro para as skills escritas no idioma dela. Nos mesmos 10 textos, que já eram conhecidos e por isso não valem como prova independente: skill certa 86,7 % → **91,7 %**, negadas 93,3 % → **95,0 %**, dia a dia 2,5 % → 2,5 %. A tabela e a lista abaixo são de antes dessa mudança, salvo onde indicado.

O que piorou ou continua ruim:

- **Com várias skills parecidas instaladas, a errada pode responder.** "Quanto tempo leva?" era para a barbearia e recebeu o tempo do pet shop. Com a mudança do idioma, das 60 perguntas com resposta, 3 ainda vão para a skill errada (antes dela, 6) e 2 para o modelo puro.
- **Uma pergunta de cliente vai para a skill mais próxima, mesmo que você pensasse em outro negócio.** Com uma só skill, de outro assunto, isso aconteceu em 78 % dessas perguntas em desenvolvimento, contra 1 % antes. Em geral a skill nega.
- Perguntas sobre outros documentos: só com a loja de bicicletas instalada, ela pegou 5,4 % de 240, contra 3,8 % antes.
- Antes da medição, o autor do conserto tinha visto 30 das 60 perguntas com resposta e 5 das do dia a dia. Só nas não vistas: 93,3 % na skill certa e 2,7 % do dia a dia. Nenhuma das 60 sem resposta tinha sido vista.
- A prova com 30 skills já estava gasta e não foi repetida como prova. Reaplicando a regra a um conjunto anterior de 30 documentos, também usado no ajuste, dá 88,8 % na skill certa, 76,2 % negadas e 4,7 % do dia a dia.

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
- **Remoção limpa:** depois de desinstalar a skill, os pesos do modelo são idênticos, bit a bit.

## Instalação

Precisa de Python 3.12 e de uma placa NVIDIA com 8 GB. Testado só no Windows 11.

```
git clone https://github.com/goldssh/Neural-Skills.git
cd Neural-Skills
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python download_models.py
```

O último comando baixa cerca de 7 GB para a pasta `models`.

## Uso

```
python -m nskills compile examples/oficina.txt oficina.nskill --name oficina
python -m nskills ask oficina.nskill --skill oficina -q "Quanto custa a revisão completa?"
```

| comando | o que faz |
|---|---|
| `compile TEXTO SAIDA --name NOME` | cria o pacote |
| `ask PACOTE... --skill NOME -q "PERGUNTA"` | pergunta; sem `--skill`, escolhe um pacote sozinho ou não usa nenhum (veja [acima](#perguntar-sem-dizer-qual-skill)) |
| `verify PACOTE` | confere se o pacote está íntegro |
| `inspect PACOTE` | mostra os dados do pacote |
| `validate PACOTE` | roda o autoteste completo |

- **Compilar** leva uns 2 minutos por documento (mediana de 128 s, máximo de 213 s), fora o carregamento do modelo.
- **`compile`, `ask` e `validate` carregam o modelo a cada comando**, o que levou de 17 segundos a 1 minuto aqui.

Testes, depois de baixar os modelos (não usam a placa de vídeo e levam uns 5 minutos):

```
python -m pytest tests -q
```

## Limites

- Os fatos vêm do **contexto**, não de aprendizado nos pesos. A parte neural é o detector.
- Testado para uso só com **Qwen2.5-3B-Instruct**, em uma placa de 8 GB, com uma semente. Não é compatível com qualquer modelo.
- As perguntas e as regras de correção das provas foram escritas pela mesma IA que ajudou a desenvolver o projeto. Não houve avaliação independente.
- Os 30 documentos são inéditos, mas parte vem de coleções públicas que já tinham aparecido no desenvolvimento.
- Os textos das provas são de terceiros e os scripts de pesquisa não estão aqui. Por isso, **os números não podem ser reproduzidos só com este repositório**.
- Documentos de até 3.500 tokens foram avaliados. Acima de 6.000 tokens há outro caminho no código, nunca avaliado.
- O detector às vezes nega um fato que está no texto.
- O modelo pequeno ainda pode raciocinar errado. No exemplo em inglês, disse que a loja está fechada na quinta às 19h, embora feche às 20h.
- O autoteste (`validate`) reprova muitos pacotes bons: esta versão aprovou só 24 de 60 em desenvolvimento. A anterior aprovava 36 de 60.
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
