# Tech Challenge — Fases 1 e 2

Projeto desenvolvido para o Tech Challenge da Pós-Tech, com o objetivo de construir uma solução inicial de Machine Learning para apoiar a classificação de tumores mamários como benignos ou malignos.

- **Fase 1:** análise dos dados, treinamento dos modelos e interface web.
- **Fase 2:** [otimização dos modelos com algoritmo genético](#fase-2-otimização-com-algoritmo-genético), [explicações com LLM e nova interface](#fase-2-explicações-com-llm-interface-e-monitoramento).

## Problema

O projeto utiliza o dataset **Breast Cancer Wisconsin (Diagnostic)**. A base contém características numéricas extraídas de imagens digitalizadas de massas mamárias, como raio, perímetro, área, concavidade e pontos côncavos dos núcleos celulares.

A variável alvo é `diagnosis`:

- `B`: benigno, codificado como `0`;
- `M`: maligno, codificado como `1`.

O modelo será desenvolvido como uma ferramenta de apoio à análise. A decisão final sobre um diagnóstico deve permanecer sob responsabilidade de profissionais de saúde.

## Estado atual (Fase 1)

O notebook contém:

- carregamento e inspeção da base;
- análise das dimensões, tipos e estatísticas descritivas;
- verificação de valores ausentes e registros duplicados;
- remoção das colunas `id` e `Unnamed: 32`;
- codificação da variável alvo;
- análise da distribuição das classes;
- histogramas e boxplots das características numéricas;
- comparação de características entre diagnósticos;
- análise de correlação;
- visualização das características mais correlacionadas com o diagnóstico.

As próximas etapas incluem a divisão dos dados em treino, validação e teste, criação do pipeline de pré-processamento, treinamento de pelo menos dois modelos, avaliação das métricas e interpretação dos resultados.

## Fase 2: otimização com algoritmo genético

Na Fase 2, um algoritmo genético implementado no próprio projeto otimiza os hiperparâmetros e o limiar de decisão dos dois modelos da Fase 1: Regressão Logística e KNN.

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

### Como executar a Fase 2

Use Python 3.11, na raiz do repositório.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

No Windows, crie o ambiente com `py -3.11 -m venv .venv` e ative com `.venv\Scripts\activate`.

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

## Fase 2: explicações com LLM, interface e monitoramento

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

Para abrir a interface, com o ambiente da seção anterior:

```bash
cp .env.example .env   # opcional: preencha OPENAI_API_KEY
streamlit run app/app.py
```

Abra **http://localhost:8501**. Sem a chave, o app usa um texto padrão local no lugar da LLM.

Para refazer a avaliação das explicações: `python -m src.llm.evaluator`. O resultado atual, em `results/llm_evaluation.json`, ainda foi gerado sem a chave da OpenAI.

O relatório técnico está em [docs/relatorio_tecnico_fase2.md](docs/relatorio_tecnico_fase2.md) e na [versão em Word](docs/Relatorio_Tecnico_Tech_Challenge_Fase2_v1.docx).

## Estrutura do projeto

```text
.
├── app/
│   ├── app.py              # interface da Fase 2 (Streamlit)
│   └── app_fase1.py        # interface da Fase 1
├── database/
│   └── data.csv
├── desafio-visao-computacional/   # imagem Docker da pneumonia
│   ├── app/app.py
│   ├── src/train.py
│   ├── models/                  # CNN treinada
│   ├── exemplos/                # raios-X de exemplo
│   ├── Dockerfile
│   └── Tech_Challenge_Fase1_Visao_Computacional.ipynb
├── src/
│   ├── train.py            # treino do modelo final (Fase 1)
│   ├── genetico/           # algoritmo genético (Fase 2)
│   ├── otimizar.py         # executa os experimentos
│   ├── comparar.py         # original x otimizado no teste
│   ├── visualizar.py       # janela ao vivo com Pygame
│   ├── gerar_prints.py     # prints e gráficos do relatório
│   ├── comparar_busca.py   # comparação com busca aleatória
│   ├── validar_aninhado.py # validação cruzada aninhada
│   ├── gerar_artefatos.py  # modelos otimizados usados pelo app
│   ├── baseline/           # modelos originais para o app da Fase 2
│   ├── llm/                # prompts, integração com a OpenAI e avaliação
│   └── monitoring/         # logs estruturados
├── models/                 # modelos originais e otimizados
├── results/                # comparativo e avaliação da LLM
├── docs/                   # relatório técnico e cronograma da Fase 2
├── experimentos/genetico/  # resultados, gráficos e prints da Fase 2
├── specs/algoritmo-genetico/   # requisitos, design e tarefas da Fase 2
├── tests/                  # testes automatizados
├── render.yaml             # publicação no Render (opcional)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt    # inclui pytest e Pygame (Fase 2)
├── requisitos/
│   ├── POSTECH - Tech Challenge - Fase 1.md
│   ├── POSTECH - Tech Challenge - Fase 1.pdf
│   ├── IADT - Fase 2 - Tech challenge.md
│   └── IADT - Fase 2 - Tech challenge.pdf
├── checklist.md
├── tech-challenge.ipynb
├── Relatorio_Tecnico_Tech_Challenge_Fase1_v1.docx
└── README.md
```

## Executar com Docker (recomendado para avaliação)

O projeto é entregue em **duas imagens independentes**, uma para cada desafio. As duas já vêm com todas as dependências e com o modelo treinado. Só é preciso ter o [Docker](https://www.docker.com/products/docker-desktop/) instalado.

| Desafio | Imagem | Endereço |
|---|---|---|
| Classificação de tumores mamários (Regressão Logística e KNN) | `ghcr.io/douglas-mcosta/tech-challenge-tumores` | http://localhost:8501 |
| Detecção de pneumonia em raio-X (CNN) | `ghcr.io/douglas-mcosta/tech-challenge-pneumonia` | http://localhost:8502 |

### Tumores mamários

```bash
docker run --rm -p 8501:8501 ghcr.io/douglas-mcosta/tech-challenge-tumores:latest
```

Abra **http://localhost:8501**. A imagem publicada traz a interface da Fase 1, que permite:

- classificar registros do conjunto de teste e comparar com o diagnóstico real;
- informar manualmente as 30 características e obter a probabilidade de maligno;
- enviar um CSV no formato de `database/data.csv` e baixar as previsões;
- ver as métricas de teste (Accuracy, Recall, F1, falsos negativos) da Regressão Logística e do KNN.

O modelo é treinado durante o `docker build` (`src/train.py`, com a mesma divisão e `random_state` do notebook).

### Pneumonia em raio-X

```bash
docker run --rm -p 8502:8501 ghcr.io/douglas-mcosta/tech-challenge-pneumonia:latest
```

Abra **http://localhost:8502** (a primeira abertura leva uns 15 segundos para carregar o TensorFlow). A interface permite:

- classificar imagens de exemplo do conjunto de teste (com acertos e erros do modelo) e comparar com o diagnóstico real;
- enviar um raio-X de tórax (JPEG/PNG) e obter a probabilidade de pneumonia;
- ver as métricas de teste (acurácia, recall, F1, AUC-ROC e matriz de confusão).

A CNN foi treinada uma vez com `desafio-visao-computacional/src/train.py` (mesma arquitetura e sementes do notebook) e o modelo salvo em `desafio-visao-computacional/models/` vai dentro da imagem. O dataset de 2 GB não é necessário para usar o app.

### Notebooks no JupyterLab

Qualquer uma das imagens abre o notebook correspondente no JupyterLab, sem senha:

```bash
docker run --rm -p 8888:8888 ghcr.io/douglas-mcosta/tech-challenge-tumores:latest notebook
```

Acesse **http://localhost:8888/lab/tree/tech-challenge.ipynb**. No caso da pneumonia, troque a imagem por `tech-challenge-pneumonia` e acesse `Tech_Challenge_Fase1_Visao_Computacional.ipynb`. Esse notebook baixa o dataset do Kaggle, então precisa de internet, e o treino na CPU é demorado.

### Construir as imagens localmente

A partir do código-fonte, sem baixar as imagens publicadas:

```bash
docker compose up --build
```

Os dois apps sobem juntos: tumores em http://localhost:8501 (interface da Fase 2) e pneumonia em http://localhost:8502.

Para abrir a interface da Fase 1 a partir da imagem construída localmente:

```bash
docker run --rm -p 8501:8501 tech-challenge-tumores:latest fase1
```

Para retreinar a CNN (precisa de internet, leva de 10 a 30 minutos na CPU):

```bash
docker run --rm -v "$(pwd)/desafio-visao-computacional:/app" tech-challenge-pneumonia:latest train
```

### Publicação das imagens

O workflow `.github/workflows/docker-publish.yml` publica as duas imagens no GitHub Container Registry a cada push na branch principal (amd64 e arm64, funciona em Windows, Linux e Mac com Apple Silicon). Após a primeira execução, deixe cada pacote **público** em *GitHub → Packages → (pacote) → Package settings → Change visibility*.

## Requisitos da Fase 1 (execução sem Docker)

- Python 3.9 ou superior;
- Jupyter Notebook ou uma IDE compatível, como o Visual Studio Code.

As bibliotecas utilizadas podem ser instaladas com:

```bash
python -m pip install numpy pandas matplotlib seaborn missingno scikit-learn jupyter
```

## Como executar a Fase 1

Clone o repositório:

```bash
git clone https://github.com/douglas-mcosta/fiap-tech-challenge-fase01.git
cd fiap-tech-challenge-fase01
```

Crie e ative um ambiente virtual:

```bash
python -m venv env
source env/bin/activate
```

No Windows, use:

```powershell
env\Scripts\activate
```

Instale as dependências e abra o notebook:

```bash
python -m pip install numpy pandas matplotlib seaborn missingno scikit-learn jupyter
jupyter notebook tech-challenge.ipynb
```

Execute as células em ordem para reproduzir a análise.

## Execução adicional por Notebook Colab (se necessário)

| Desafio  | Endereço |
|---|---|
| Tarefa principal -Classificação de tumores mamários (Regressão Logística e KNN) | https://colab.research.google.com/drive/1GL6NSUKcgPTa72Q3Nir3c4PeFhADeiqv?usp=sharing |
| EXTRA - Detecção de pneumonia em raio-X (CNN) | https://colab.research.google.com/drive/18w8GcFMcdsJVtHa9ulLU74akaCpIFGJk |

## Dataset

O dataset utilizado está disponível no Kaggle:

[Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data/data)

A cópia utilizada pelo notebook está em `database/data.csv`.

## Observações da análise exploratória

A base possui 569 registros: 357 benignos e 212 malignos. Não foram encontrados valores ausentes após a remoção da coluna completamente vazia, nem registros duplicados.

Características relacionadas ao tamanho e à irregularidade dos núcleos apresentaram associação positiva relevante com a classe maligna. Entre elas estão `concave points_worst`, `perimeter_worst`, `concave points_mean` e `radius_worst`. Também existem correlações elevadas entre raio, perímetro e área, indicando que algumas características carregam informações semelhantes.

Essas relações são exploratórias: correlação não representa causalidade e uma característica isolada não determina o diagnóstico.
