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

O modelo otimizado alimenta uma interface em Streamlit, que mostra a previsão, explica o resultado em linguagem natural e registra o uso.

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

### Algoritmo genético e testes

| Comando | O que faz |
|---|---|
| `python src/visualizar.py --modelo regressao_logistica --experimento B --semente 1` | Abre a janela com a evolução ao vivo |
| `python src/otimizar.py` | Refaz os 3 experimentos (cerca de 1 minuto em um Mac com 10 núcleos) |
| `python src/comparar.py` | Compara original e otimizado no teste |
| `python src/gerar_prints.py` | Gera os prints e gráficos do relatório |
| `python src/gerar_artefatos.py` | Treina os modelos otimizados usados pelo app e pela LLM |
| `python -m pytest` | Executa os testes automatizados |

Validações complementares, opcionais e demoradas. Os resultados já estão salvos no repositório:

| Comando | Tempo aproximado |
|---|---|
| `python src/comparar_busca.py` | 20 minutos, com 3 núcleos |
| `python src/validar_aninhado.py` | 25 minutos, com 5 núcleos |

Na janela: espaço pausa, setas para cima e para baixo mudam a velocidade, `S` salva a imagem e `Esc` sai.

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
├── app/app.py                  # interface (Streamlit)
├── database/data.csv           # base de dados
├── docs/                       # relatório técnico e cronograma
├── experimentos/genetico/      # resultados, gráficos e prints
├── models/                     # modelos originais e otimizados
├── requisitos/                 # enunciado da Fase 2
├── results/                    # comparativo e avaliação da LLM
├── specs/                      # requisitos, design e tarefas
├── src/
│   ├── genetico/               # algoritmo genético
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
