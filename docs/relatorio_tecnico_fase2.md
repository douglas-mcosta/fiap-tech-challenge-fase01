# Relatório Técnico — Tech Challenge Fase 2 (Projeto 1)

**Tema:** Otimização de Modelos de Diagnóstico com Algoritmos Genéticos e Interpretabilidade Clínica via LLM (OpenAI)  
**Dataset:** Breast Cancer Wisconsin (Diagnostic) — 569 amostras, 30 características celulares, classificação binária (`B=0` Benigno, `M=1` Maligno)

---

## 1. Introdução e Alinhamento com a Fase 1

Na Fase 1, foram desenvolvidos dois modelos baseline para apoio ao diagnóstico de tumores mamários — **Regressão Logística** e **KNN (`K=5`)** — utilizando `StandardScaler` e divisão estratificada de **60% treino (341), 20% validação (114) e 20% teste (114)** com `random_state=42`.

Na Fase 2, o objetivo foi evoluir essa solução em três frentes:
1. **Otimização de hiperparâmetros via Algoritmo Genético (AG)** para melhorar o desempenho clínico dos dois modelos originais.
2. **Integração com LLM pré-treinada (OpenAI `gpt-4o-mini`)** para traduzir predições numéricas em explicações claras e acionáveis para médicos, preparando a base para dados textuais na Fase 3.
3. **Engenharia, monitoramento e nuvem:** estrutura modular em Python, logging estruturado em JSONL, testes automatizados (`pytest`) e provisionamento em nuvem gratuita via IaC (`render.yaml` + `Dockerfile`).

---

## 2. Implementação do Algoritmo Genético

O motor de AG foi implementado do zero em `src/genetic/` para total transparência, controle e testabilidade:

### 2.1 Codificação (Representação de Genes)
Cada indivíduo (cromossomo) representa um conjunto completo de hiperparâmetros + limiar de decisão (`threshold`):

- **Regressão Logística:**
  - `C`: busca log-uniforme em $[10^{-3}, 100]$
  - `penalty`: `{"l1", "l2"}`
  - `solver`: `{"liblinear", "saga"}`
  - `class_weight`: `{None, "balanced"}`
  - `tol`: busca log-uniforme em $[10^{-5}, 10^{-2}]$
  - `threshold`: limiar de decisão em $[0.30, 0.70]$
- **KNN:**
  - `n_neighbors`: inteiro em $[1, 31]$
  - `weights`: `{"uniform", "distance"}`
  - `metric`: `{"euclidean", "manhattan", "minkowski"}`
  - `p`: inteiro em $[1, 5]$ (quando `metric="minkowski"`)
  - `leaf_size`: inteiro em $[10, 60]$
  - `threshold`: limiar de decisão em $[0.30, 0.70]$

### 2.2 Operadores Genéticos
- **Seleção:** suporte a **Torneio** (parâmetro `tournament_size`) e **Roleta proporcional ao fitness**, combinados com **Elitismo** (`elitism_count`) para preservar os melhores indivíduos entre gerações.
- **Crossover:** cruzamento uniforme gene a gene controlado por `crossover_rate`.
- **Mutação:** perturbação gaussiana (em escala linear ou logarítmica para genes contínuos), passo discreto para inteiros e troca aleatória para categóricos, controlada por `mutation_rate`.

### 2.3 Função Fitness Clínica
Para evitar *data leakage*, o fitness é calculado **exclusivamente no conjunto de validação** (nunca no conjunto de teste). Como falsos negativos em tumores malignos representam o maior risco clínico, a função fitness pondera:

$$\text{Fitness} = 0{,}50 \cdot \text{Recall} + 0{,}35 \cdot \text{F1} + 0{,}15 \cdot \text{Accuracy}$$

---

## 3. Resultados dos 3 Experimentos do Algoritmo Genético

Foram executados **3 experimentos com configurações distintas** para cada modelo:

| Experimento | População | Gerações | Taxa de Mutação | Crossover | Seleção | Elitismo |
|---|---:|---:|---:|---:|---|---:|
| `exp1_conservador` | 20 | 20 | 5% | 80% | Roleta | 1 |
| `exp2_balanceado` | 35 | 25 | 15% | 85% | Torneio (k=3) | 2 |
| `exp3_exploratorio` | 50 | 30 | 25% | 90% | Torneio (k=4) | 3 |

### Desempenho na Validação por Experimento

| Modelo | Experimento | Melhor Fitness (Val) | Recall (Val) | F1-Score (Val) | Tempo (s) |
|---|---|---:|---:|---:|---:|
| Regressão Logística | `exp1_conservador` | **0,9829** | 97,67% | 98,82% | **12,70** |
| Regressão Logística | `exp2_balanceado` | 0,9829 | 97,67% | 98,82% | 55,88 |
| Regressão Logística | `exp3_exploratorio` | 0,9829 | 97,67% | 98,82% | 45,89 |
| KNN | `exp1_conservador` | 0,9723 | 97,67% | 96,55% | 10,62 |
| KNN | `exp2_balanceado` | 0,9829 | 97,67% | 98,82% | 21,90 |
| KNN | `exp3_exploratorio` | **0,9843** | **100,00%** | 96,63% | 52,98 |

**Análise:**
- Na **Regressão Logística**, o espaço de busca é suave e todos os 3 experimentos convergiram para o mesmo ótimo na validação (`0,9829`), destacando o `exp1_conservador` pela eficiência computacional (12,7 s).
- No **KNN**, o aumento de diversidade populacional e taxa de mutação (`exp3_exploratorio`) permitiu escapar de ótimos locais do `exp1_conservador` (`0,9723`), atingindo **100% de Recall na validação**.

![Convergência Regressão Logística](../results/plots/convergencia_logistic_regression.png)
![Convergência KNN](../results/plots/convergencia_knn.png)

---

## 4. Comparativo: Modelos Originais (Fase 1) vs. Otimizados (Fase 2)

Avaliação final no **conjunto de teste intacto (114 pacientes)**:

| Modelo | Versão | Accuracy | Precision | Recall | F1-Score | ROC-AUC | VN | FP | FN | VP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regressão Logística | Original (Fase 1) | 97,37% | 97,56% | 95,24% | 96,39% | 99,54% | 71 | 1 | 2 | 40 |
| Regressão Logística | **Otimizado (AG)** | **98,25%** | **100,00%** | **95,24%** | **97,56%** | **99,70%** | **72** | **0** | **2** | **40** |
| KNN | Original (Fase 1) | 94,74% | 97,37% | 88,10% | 92,50% | 98,23% | 71 | 1 | 5 | 37 |
| KNN | **Otimizado (AG)** | **94,74%** | 90,91% | **95,24%** | **93,02%** | 97,37% | 68 | 4 | **2** | **40** |

**Hiperparâmetros vencedores:**
- **Regressão Logística (`exp1_conservador`):** `C=0.30585`, `penalty='l2'`, `solver='liblinear'`, `class_weight=None`, `tol=1.38e-4`, `threshold=0.5946`.
- **KNN (`exp3_exploratorio`):** `n_neighbors=2`, `weights='distance'`, `metric='minkowski'`, `p=5`, `leaf_size=41`, `threshold=0.4769`.

![Comparativo Baseline vs Otimizado](../results/plots/comparativo_baseline_vs_otimizado.png)

---

## 5. Integração com OpenAI (LLM) e Prompt Engineering

### 5.1 Abordagem e Arquitetura de Prompt
O módulo `src/llm/` utiliza a API oficial da **OpenAI (`gpt-4o-mini`)** com temperatura baixa (`0.2`) para máxima consistência clínica:
- **Extração de contexto por paciente:** para cada caso avaliado, calcula-se o *z-score* das 30 características em relação à base de treino, destacando as **Top 5 características mais discrepantes** comparadas às médias de casos benignos e malignos.
- **Prompt estruturado (`src/llm/prompts.py`):** define persona de apoio à decisão oncológica, proíbe invenção de dados, sinaliza proximidade do limiar de decisão e exige saída padronizada em 4 seções:
  1. *Resumo do Resultado*
  2. *Fatores Celulares Mais Relevantes*
  3. *Insights Acionáveis para a Equipe Médica*
  4. *Limitações e Aviso Clínico*
- **Preparação para o Módulo 3:** o prompt já aceita um campo opcional `clinical_notes` (anamnese/observações textuais), preparando a arquitetura para o assistente médico multimodal da próxima fase.
- **Resiliência:** caso a variável `OPENAI_API_KEY` não esteja configurada ou ocorra falha de rede, o sistema ativa um fallback local estruturado e registra o evento no log.

### 5.2 Avaliação da Qualidade das Interpretações
O módulo `src/llm/evaluator.py` aplica uma rubrica objetiva de **0 a 100 pontos** em casos representativos do conjunto de teste (Verdadeiro Positivo, Verdadeiro Negativo, Falso Positivo e Falso Negativo):
- **Estrutura completa (25 pts):** presença das 4 seções obrigatórias.
- **Fidelidade numérica (25 pts):** consistência entre a classe/probabilidade citada no texto e a saída real do modelo.
- **Uso de features clínicas (25 pts):** menção explícita às principais características celulares discrepantes do caso.
- **Segurança clínica (25 pts):** presença de *disclaimer* médico e ausência de afirmação de diagnóstico definitivo.

Resultado na avaliação automatizada (`results/llm_evaluation.json`): **3 casos representativos avaliados** (VP, VN e FN — uma vez que a Regressão Logística otimizada zerou os FP), com **pontuação média de 100/100**.

---

## 6. Monitoramento, Testes e Arquitetura em Nuvem (IaC)

- **Monitoramento e Logging (`src/monitoring/logger.py`):** gravação de eventos estruturados em JSONL (`logs/events.jsonl`) para experimentos do AG, latência de inferência do modelo e latência/tokens das chamadas à OpenAI, com visualização em tempo real na aba *Monitoramento & Logs* do Streamlit.
- **Testes Automatizados (`tests/`):** 10 testes com `pytest` cobrindo integridade de dados, ausência de vazamento entre splits, operadores genéticos, fitness clínico, cliente OpenAI mockado, fallback e logging estruturado (**10/10 aprovados**).
- **Nuvem gratuita + IaC (`render.yaml` + `Dockerfile`):**
  - Imagem Docker reproduzível que executa o pipeline de otimização no build e serve o Streamlit na porta dinâmica `${PORT:-8501}`.
  - Provisionamento como código via **Render Blueprint (`render.yaml`)** no plano gratuito (`plan: free`), com *health check* nativo (`/_stcore/health`) e segredo `OPENAI_API_KEY` gerenciado fora do código.

---

## 7. Desafios Enfrentados e Soluções Implementadas

1. **Risco de *Data Leakage* na otimização:** resolvido separando estritamente a avaliação do fitness (apenas `x_val/y_val`) da avaliação final (`x_test/y_test`), preservando o mesmo split da Fase 1.
2. **Tempo de convergência do solver `saga` na Regressão Logística:** mitigado com cache de fitness por cromossomo dentro do `GeneticOptimizer`, evitando reavaliação de indivíduos idênticos preservados por elitismo.
3. **Trade-off entre Recall e Precision no KNN:** equilibrado via função fitness clínica ponderada (`0.50*Recall + 0.35*F1 + 0.15*Accuracy`) e otimização conjunta do `threshold`, reduzindo Falsos Negativos em 60% sem degradar a acurácia geral.
4. **Testabilidade e custo da API OpenAI:** resolvido com injeção de dependência do cliente (`_FakeOpenAIClient` nos testes) e modo fallback local seguro quando a chave não está presente.
