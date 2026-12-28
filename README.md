# Tech Challenge — Fase 2 (Projeto 1: Otimização de Modelos de Diagnóstico)

Sistema de apoio ao diagnóstico de tumores mamários (**Breast Cancer Wisconsin Diagnostic**) que evolui os modelos da Fase 1 (**Regressão Logística** e **KNN**) utilizando **Algoritmos Genéticos (AG)** para otimização de hiperparâmetros e **OpenAI (`gpt-4o-mini`)** para interpretabilidade clínica em linguagem natural.

> **Aviso Clínico:** Esta aplicação é uma ferramenta de apoio à decisão. A responsabilidade pelo diagnóstico final permanece exclusivamente com o profissional de saúde.

---

## Arquitetura da Solução

```mermaid
flowchart LR
    A["data/data.csv (Fase 1)"] --> B["src/baseline (LogReg + KNN Originais)"]
    A --> C["src/genetic (Motor AG + 3 Experimentos)"]
    C --> D["models/optimized + results/"]
    D --> E["src/llm (OpenAI gpt-4o-mini + Prompt Clínico)"]
    D --> F["src/monitoring (Logs JSONL)"]
    E --> F
    D --> G["app/app.py (Streamlit)"]
    E --> G
    F --> G
    G --> H["Docker + Render Free Tier (render.yaml IaC)"]
```

---

## Principais Resultados (Conjunto de Teste)

Comparativo direto mantendo o mesmo split estratificado da Fase 1 (**60% treino / 20% validação / 20% teste**, `random_state=42`):

| Modelo | Versão | Accuracy | Precision | Recall (Maligno) | F1-Score | ROC-AUC | Falsos Negativos (FN) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Regressão Logística** | Original (Fase 1) | 97,37% | 97,56% | 95,24% | 96,39% | 99,54% | 2 |
| **Regressão Logística** | **Otimizado (AG Fase 2)** | **98,25%** | **100,00%** | **95,24%** | **97,56%** | **99,70%** | **2** |
| **KNN** | Original (Fase 1) | 94,74% | 97,37% | 88,10% | 92,50% | 98,23% | 5 |
| **KNN** | **Otimizado (AG Fase 2)** | **94,74%** | 90,91% | **95,24%** | **93,02%** | 97,37% | **2 (-60%)** |

- Na **Regressão Logística**, o AG zerou os falsos positivos (`Precision = 100%`) e elevou `Accuracy` (+0,88 p.p.) e `F1-Score` (+1,17 p.p.).
- No **KNN**, a função fitness clínica elevou o **Recall em +7,14 p.p.** e reduziu os **Falsos Negativos de 5 para 2 (-60%)**.

---

## Estrutura do Projeto

```text
.
├── app/
│   └── app.py                        # Interface Streamlit (Diagnóstico + AG + LLM + Logs)
├── data/
│   └── data.csv                      # Dataset Breast Cancer Wisconsin (Fase 1)
├── docs/
│   └── relatorio_tecnico_fase2.md    # Relatório técnico completo da Fase 2
├── models/
│   ├── baseline/                     # Modelos originais da Fase 1 (.joblib)
│   └── optimized/                    # Modelos otimizados pelo AG (.joblib)
├── requisitos/
│   └── IADT - Fase 2 - Tech challenge.pdf
├── results/
│   ├── baseline_metrics.json
│   ├── ga_experiments.json           # Histórico dos 3 experimentos por modelo
│   ├── comparison.json               # Comparativo Original vs. Otimizado
│   ├── llm_evaluation.json           # Avaliação de qualidade das interpretações LLM
│   └── plots/                        # Gráficos de convergência e comparativo
├── src/
│   ├── baseline/                     # Carregamento de dados e modelos da Fase 1
│   ├── genetic/                      # Codificação, operadores, fitness e experimentos AG
│   ├── llm/                          # Prompts clínicos, cliente OpenAI e avaliador
│   └── monitoring/                   # Logging estruturado (logs/events.jsonl)
├── tests/                            # Suíte de testes automatizados (pytest)
├── Dockerfile                        # Imagem pronta para execução local e nuvem
├── docker-compose.yml                # Orquestração local simples
├── render.yaml                       # Infrastructure as Code (IaC) para Render Free Tier
├── pytest.ini
├── requirements.txt
└── .env.example
```

---

## Como Executar Localmente (Python `venv`)

1. Crie e ative o ambiente virtual:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Configure sua chave da OpenAI (opcional — sem chave, o sistema opera em modo fallback local):
   ```powershell
   copy .env.example .env
   # Edite .env e preencha OPENAI_API_KEY
   ```
3. Execute o baseline + 3 experimentos do Algoritmo Genético e a avaliação LLM:
   ```powershell
   python -m src.genetic.experiments
   python -m src.llm.evaluator
   ```
4. Execute os testes automatizados:
   ```powershell
   pytest
   ```
5. Suba a interface Streamlit:
   ```powershell
   streamlit run app/app.py
   ```
   Acesse **http://localhost:8501**.

---

## Como Executar com Docker

```bash
docker compose up --build
```

Acesse **http://localhost:8501**.

---

## Deploy Gratuito em Nuvem com IaC (Render Free Tier)

O arquivo [render.yaml](render.yaml) define toda a infraestrutura como código (**Render Blueprint**):

1. Faça push desta branch (`davi/fase-02`) para o GitHub.
2. Acesse [dashboard.render.com](https://dashboard.render.com) → **New** → **Blueprint**.
3. Selecione o repositório e a branch `davi/fase-02`.
4. O Render detectará automaticamente `render.yaml` (`plan: free`, `runtime: docker`, `healthCheckPath: /_stcore/health`).
5. Informe a variável secreta `OPENAI_API_KEY` quando solicitado e clique em **Apply**.

---

## Relatório Técnico

Consulte o detalhamento completo de decisões, experimentos, prompts, avaliação da LLM e arquitetura em [docs/relatorio_tecnico_fase2.md](docs/relatorio_tecnico_fase2.md).
