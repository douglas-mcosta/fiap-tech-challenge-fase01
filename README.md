# Tech Challenge — Fase 2

Otimização de modelos de diagnóstico com algoritmo genético e explicações em linguagem natural. Projeto da Pós-Tech FIAP, Projeto 1 da Fase 2.

O projeto parte dos dois modelos da Fase 1, Regressão Logística e KNN, que classificam tumores mamários como benignos ou malignos. Usa a base **Breast Cancer Wisconsin (Diagnostic)**: 569 registros, 357 benignos e 212 malignos, com 30 características numéricas.

> Ferramenta de apoio. A decisão final sobre um diagnóstico é sempre de um profissional de saúde.

| Quero ver | Onde está |
|---|---|
| Relatório técnico | [docs/relatorio_tecnico_fase2.md](docs/relatorio_tecnico_fase2.md) e [versão em Word](docs/Relatorio_Tecnico_Tech_Challenge_Fase2_v1.docx) |
| Resultados do algoritmo genético | [experimentos/genetico/RESULTADOS.md](experimentos/genetico/RESULTADOS.md) |
| Decisões de implementação | [specs/algoritmo-genetico/design.md](specs/algoritmo-genetico/design.md) |
| Entrega da Fase 1, com o desafio de pneumonia | [versão final no histórico](https://github.com/douglas-mcosta/fiap-tech-challenge-fase01/tree/f80d759e33886a874b0a8fa2c820e5546a5f2360) |

## Algoritmo genético

Um algoritmo genético implementado no próprio projeto otimiza os hiperparâmetros e o limiar de decisão dos dois modelos da Fase 1: Regressão Logística e KNN.

```mermaid
flowchart LR
    dados["database/data.csv<br/>569 registros"] --> dev["Desenvolvimento<br/>455 registros"]
    dados --> teste["Teste<br/>114 registros"]
    dev --> ag["Algoritmo genético<br/>otimizar.py"]
    ag --> melhores["Melhores configurações<br/>melhores.json"]
    melhores --> comparar["Original x otimizado<br/>comparar.py"]
    teste --> comparar
    ag --> tela["Janela ao vivo<br/>visualizar.py"]
```

### Como funciona

| Parte | Implementação |
|---|---|
| Genes da Regressão Logística | `C`, `penalty`, `class_weight` e limiar de decisão |
| Genes do KNN | `n_neighbors`, `weights`, `p` e limiar de decisão |
| Fitness | 0,5 × recall + 0,5 × F1, em validação cruzada (5 partes, 3 repetições) |
| Seleção | Torneio de 3 |
| Cruzamento | Uniforme, com probabilidade de 0,9 |
| Mutação | Por gene, com taxa de 0,10 ou 0,30 |
| Elitismo | Os 2 melhores passam para a geração seguinte |
| Parada | 130 gerações ou 5 seguidas sem melhora |

São 3 experimentos, cada um com 5 sementes por modelo:

| Experimento | População | Taxa de mutação |
|---|---:|---:|
| A: referência | 20 | 0,10 |
| B: população maior | 50 | 0,10 |
| C: mutação maior | 20 | 0,30 |

### Resultados

No conjunto de teste (114 registros, 42 malignos), com os modelos treinados nos mesmos 455 registros:

| Modelo | Versão | Accuracy | Recall | F1 | Falsos negativos | Falsos positivos |
|---|---|---:|---:|---:|---:|---:|
| Regressão Logística | Original | 96,49% | 92,86% | 95,12% | 3 | 1 |
| Regressão Logística | Otimizado | 98,25% | 97,62% | 97,62% | 1 | 1 |
| KNN | Original | 95,61% | 90,48% | 93,83% | 4 | 1 |
| KNN | Otimizado | 97,37% | 97,62% | 96,47% | 1 | 2 |

O teste é pequeno, então o ganho deve ser lido com cautela. Uma validação cruzada aninhada, com os 569 registros, mostrou que:

- **Regressão Logística:** otimizado e original têm desempenho praticamente igual;
- **KNN:** o recall sobe de 92,8% para 95,3%, mas a accuracy cai de 96,8% para 95,3%, por causa de mais falsos positivos.

O método completo, os gráficos, a comparação com busca aleatória e as limitações estão em [experimentos/genetico/RESULTADOS.md](experimentos/genetico/RESULTADOS.md). As decisões de implementação estão em [specs/algoritmo-genetico/design.md](specs/algoritmo-genetico/design.md).

![Janela do algoritmo genético com a Regressão Logística](experimentos/genetico/prints/2_configuracao_final/regressao_logistica_vencedora_3_fim_geracao_9.png)

## Interface, LLM e monitoramento

A interface em Streamlit tem duas áreas:

- **Analisar paciente:** mostra lado a lado o diagnóstico real, o modelo original e o otimizado. O paciente pode ser um caso da base, dados digitados ou uma linha de um CSV. Um botão explica o resultado em linguagem natural.
- **Resultados técnicos:** dashboard com o antes e o depois da otimização, um simulador de limiar, a evolução do algoritmo genético, a qualidade das explicações e o uso do app.

![Tela Analisar paciente](docs/prints_app/1_tres_resultados.jpg)

![Dashboard de resultados](docs/prints_app/3_dashboard.jpg)

```mermaid
flowchart LR
    ag["Algoritmo genético<br/>melhores.json"] --> artefatos["gerar_artefatos.py"]
    artefatos --> modelos["models/optimized<br/>results/comparison.json"]
    modelos --> app["app/app.py<br/>Streamlit"]
    app --> llm["src/llm<br/>OpenAI gpt-4o-mini"]
    app --> logs["src/monitoring<br/>logs/events.jsonl"]
    llm --> logs
```

- **LLM (`src/llm/`):** explica a previsão com base na probabilidade, no limiar e nas 5 características mais discrepantes do caso. Uma rubrica de 0 a 100 avalia cada explicação.
- **Monitoramento (`src/monitoring/`):** registra experimentos, previsões e chamadas à LLM em `logs/events.jsonl`.
- **Nuvem (opcional):** `render.yaml` descreve a publicação no Render, a partir da branch `fase02`.

## Como executar

### Ambiente

Use Python 3.11, na raiz do repositório.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

No Windows, crie o ambiente com `py -3.11 -m venv .venv` e ative com `.venv\Scripts\activate`.

### Interface

```bash
cp .env.example .env   # opcional: preencha OPENAI_API_KEY
streamlit run app/app.py
```

Abra **http://localhost:8501**. Sem a chave, o app usa um texto padrão local no lugar da LLM.

Para refazer a avaliação das explicações: `python -m src.llm.evaluator`. O resultado atual, em `results/llm_evaluation.json`, ainda foi gerado sem a chave da OpenAI.

### Algoritmo genético

**Pela tela, sem terminal:** abra o app e escolha a aba **Executar o algoritmo**. Selecione o experimento e a semente, clique em **Executar** e acompanhe cada geração. Em "Personalizado", dá para mudar a população, a mutação e os limites. É uma demonstração: não altera os resultados salvos nem o modelo de diagnóstico.

**Pelo terminal:** rode os comandos na raiz do projeto, com o ambiente ativado (`source .venv/bin/activate`).

**1. Ver o algoritmo evoluindo, em uma janela.** Não altera nenhum resultado salvo.

Regressão Logística, na execução que venceu:

```bash
python src/visualizar.py --modelo regressao_logistica --experimento B --semente 1
```

KNN, na execução que venceu:

```bash
python src/visualizar.py --modelo knn --experimento C --semente 2
```

Na janela: espaço pausa, setas para cima e para baixo mudam a velocidade, `S` salva a imagem e `Esc` sai.

**2. Refazer os 3 experimentos.** Leva cerca de 1 minuto em um Mac com 10 núcleos e atualiza `experimentos/genetico/`.

```bash
python src/otimizar.py
```

**3. Comparar original e otimizado no teste.**

```bash
python src/comparar.py
```

**4. Levar o resultado para o app.** Treina os modelos com a melhor configuração encontrada. Se o app estiver aberto, reinicie-o depois.

```bash
python src/gerar_artefatos.py
```

**5. Testar os seus próprios parâmetros**, sem mexer nos resultados oficiais. Copie a configuração:

```bash
mkdir -p meu_teste && cp experimentos/genetico/config.json meu_teste/config.json
```

Edite `meu_teste/config.json` e rode:

```bash
python src/otimizar.py --config meu_teste/config.json --saida meu_teste
```

Para ver a sua configuração na janela:

```bash
python src/visualizar.py --modelo knn --experimento A --semente 1 --config meu_teste/config.json
```

#### Parâmetros da linha de comando

| Parâmetro | Onde vale | O que faz | Se omitir |
|---|---|---|---|
| `--modelo` | `visualizar.py` | Modelo a otimizar: `regressao_logistica` ou `knn` | `knn` |
| `--experimento` | `visualizar.py` | Qual configuração usar: `A`, `B` ou `C` | `A` |
| `--semente` | `visualizar.py` | Número que define os sorteios. A mesma semente repete a mesma evolução | `1` |
| `--config` | `visualizar.py`, `otimizar.py` | Arquivo com os parâmetros do algoritmo | `experimentos/genetico/config.json` |
| `--saida` | `otimizar.py` | Pasta onde salvar. Obrigatório com `--config` ou `--rapido` | `experimentos/genetico` |
| `--rapido` | `otimizar.py` | Versão mínima, só para conferir se tudo funciona. O resultado não serve para análise | desligado |
| `--nucleos` | `visualizar.py`, `otimizar.py` | Núcleos do processador usados. Muda o tempo, não o resultado | 2 na janela; todos menos 2 em `otimizar.py` |

#### Parâmetros do algoritmo (`config.json`)

| Parâmetro | Valor atual | O que significa | Se aumentar |
|---|---|---|---|
| `populacao` | 20 ou 50 | Quantas configurações de modelo existem em cada geração | Explora mais opções, mas demora mais |
| `taxa_de_mutacao` | 0,10 ou 0,30 | Chance de cada gene mudar ao criar um filho | Busca mais variada; em excesso, vira sorteio |
| `geracoes` | 130 | Limite de gerações | Dá mais tempo para melhorar; quase sempre a parada por `paciencia` vem antes |
| `paciencia` | 5 | Gerações seguidas sem melhora antes de parar | Insiste mais antes de desistir e demora mais |
| `sementes` | 1 a 5 | Repetições de cada experimento, com sorteios diferentes | Média mais confiável, com mais tempo de execução |

No arquivo, use ponto nos decimais (`0.10`). Mantenha os nomes `A`, `B` e `C` para poder abrir a configuração na janela.

#### Valores fixos no código

| Valor | O que significa | Onde está |
|---|---|---|
| Torneio de 3 | Sorteia 3 indivíduos, e o melhor vira pai ou mãe | `src/genetico/operadores.py` |
| Cruzamento de 0,9 | Em 90% das vezes os pais trocam genes; nas outras, os filhos começam como cópias | `src/genetico/operadores.py` |
| Intensidade de 0,15 | Tamanho típico da mudança em genes numéricos: 15% da faixa do gene | `src/genetico/operadores.py` |
| Elite de 2 | Os 2 melhores passam para a geração seguinte sem mudanças | `src/genetico/algoritmo.py` |

#### Genes: o que o algoritmo procura

| Modelo | Gene | Valores possíveis | O que controla |
|---|---|---|---|
| Regressão Logística | `C` | 0,001 a 100 | Liberdade para se ajustar aos dados. Menor é mais simples |
| Regressão Logística | `penalty` | `l1` ou `l2` | Como os pesos são reduzidos. `l1` pode zerar características |
| Regressão Logística | `class_weight` | nenhum ou `balanced` | Se compensa haver menos casos malignos |
| KNN | `n_neighbors` | 1 a 31 | Quantos vizinhos votam |
| KNN | `weights` | `uniform` ou `distance` | Se vizinhos mais próximos pesam mais |
| KNN | `p` | 1 a 3 | Como a distância é medida: 1 é Manhattan, 2 é Euclidiana e 3 é Minkowski |
| Os dois | `limiar` | 0,20 a 0,80 | Probabilidade a partir da qual o caso é maligno. Menor detecta mais malignos, com mais alarmes falsos |

#### Validações complementares

Opcionais e demoradas. Os resultados já estão salvos no repositório.

Comparação com busca aleatória, cerca de 20 minutos com 3 núcleos:

```bash
python src/comparar_busca.py --nucleos 3
```

Validação cruzada aninhada, cerca de 25 minutos com 5 núcleos:

```bash
python src/validar_aninhado.py --nucleos 5
```

### Testes e prints

```bash
python -m pytest
```

Para refazer os prints e gráficos do relatório:

```bash
python src/gerar_prints.py
```

### Docker

```bash
docker compose up --build
```

Abra **http://localhost:8501**. Para abrir o notebook da Fase 1 no JupyterLab, em http://localhost:8888/lab/tree/tech-challenge.ipynb:

```bash
docker run --rm -p 8888:8888 tech-challenge-fase2:latest notebook
```

O workflow `.github/workflows/docker-publish.yml` publica a imagem `tech-challenge-fase2` a cada push na branch principal. As imagens da Fase 1 não são alteradas.

## Estrutura do projeto

```text
.
├── app/                        # interface (Streamlit)
├── database/data.csv           # base de dados
├── docs/                       # relatório técnico e cronograma
├── experimentos/genetico/      # resultados, gráficos e prints
├── models/                     # modelos originais e otimizados
├── requisitos/                 # enunciado da Fase 2
├── results/                    # comparativo e avaliação da LLM
├── specs/                      # requisitos, design e tarefas
├── src/
│   ├── genetico/               # algoritmo genético
│   ├── diagnostico/            # regras do app: três resultados e validação de entradas
│   ├── baseline/               # modelos originais usados pelo app
│   ├── llm/                    # prompts, integração com a OpenAI e avaliação
│   ├── monitoring/             # logs estruturados
│   ├── train.py                # dados e treino da Fase 1, reaproveitados aqui
│   ├── otimizar.py             # executa os experimentos
│   ├── comparar.py             # original x otimizado no teste
│   ├── comparar_busca.py       # comparação com busca aleatória
│   ├── validar_aninhado.py     # validação cruzada aninhada
│   ├── gerar_artefatos.py      # modelos otimizados usados pelo app
│   ├── gerar_prints.py         # prints e gráficos do relatório
│   └── visualizar.py           # janela ao vivo com Pygame
├── tests/                      # testes automatizados
├── tech-challenge.ipynb        # notebook da Fase 1, origem dos modelos
├── Dockerfile e docker-compose.yml
└── render.yaml                 # publicação no Render (opcional)
```

## Base de dados

[Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data/data), no Kaggle. A cópia usada está em `database/data.csv`. O alvo é `diagnosis`: `B` (benigno) = 0 e `M` (maligno) = 1.
