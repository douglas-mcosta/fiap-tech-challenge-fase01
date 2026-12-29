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

O algoritmo genético (AG) foi implementado do zero em `src/genetico/`, sem bibliotecas prontas de otimização.

### 2.1 Codificação (Representação de Genes)
Cada indivíduo representa um conjunto completo de hiperparâmetros mais o limiar de decisão:

- **Regressão Logística:**
  - `C`: real em escala logarítmica, de 0,001 a 100
  - `penalty`: `l1` ou `l2`
  - `class_weight`: nenhum ou `balanced`
  - `limiar`: real, de 0,20 a 0,80
- **KNN:**
  - `n_neighbors`: inteiro, de 1 a 31
  - `weights`: `uniform` ou `distance`
  - `p` (distância de Minkowski): inteiro, de 1 a 3
  - `limiar`: real, de 0,20 a 0,80

A configuração original da Fase 1 entra na população inicial. Assim, na validação cruzada, o resultado nunca é pior que o original.

### 2.2 Operadores Genéticos
- **Seleção:** torneio de 3 indivíduos.
- **Cruzamento:** uniforme, gene a gene, com probabilidade de 0,9.
- **Mutação:** por gene, com passo gaussiano nos genes numéricos e troca de opção nos categóricos, sempre dentro dos limites.
- **Elitismo:** os 2 melhores passam para a geração seguinte.
- **Parada:** 130 gerações ou 5 seguidas sem melhora.

### 2.3 Função Fitness
Falsos negativos em tumores malignos são o maior risco clínico. Por isso, metade da fitness é o recall. O F1 evita que o algoritmo classifique tudo como maligno:

$$\text{Fitness} = 0{,}50 \cdot \text{Recall} + 0{,}50 \cdot \text{F1}$$

A fitness é a média de uma **validação cruzada estratificada de 5 partes, repetida 3 vezes**, nos 455 registros de desenvolvimento (treino e validação da Fase 1). Uma única divisão de 114 registros deixaria a escolha muito sujeita ao acaso. Os 114 registros de teste nunca entram na busca.

---

## 3. Resultados dos 3 Experimentos do Algoritmo Genético

### Quantas gerações usar

Primeiro, um teste longo usou até 1.000 gerações, com parada só após 100 sem melhora. Em 30 execuções, a última melhora ocorreu na geração 129. Por isso, o limite foi fixado em 130. Com a parada após 5 gerações sem melhora, as execuções finais usaram de 5 a 23 gerações e 78% menos avaliações, chegando praticamente ao mesmo melhor resultado.

![Fim da melhora no teste longo](../experimentos/genetico/prints/1_teste_longo/grafico_fim_da_melhora.png)

### Experimentos

Cada experimento foi executado com **5 sementes** por modelo. A tabela traz as médias na validação cruzada:

| Modelo | Experimento | População | Mutação | Fitness (média ± desvio) | Recall | F1 | Tempo (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Regressão Logística | A: referência | 20 | 10% | 0,9719 ± 0,0016 | 97,73% | 96,66% | 4,5 |
| Regressão Logística | B: população maior | 50 | 10% | **0,9733 ± 0,0007** | 97,53% | 97,12% | 12,8 |
| Regressão Logística | C: mutação maior | 20 | 30% | 0,9719 ± 0,0018 | 97,37% | 97,00% | 9,3 |
| KNN | A: referência | 20 | 10% | 0,9550 ± 0,0013 | 96,12% | 94,89% | 6,8 |
| KNN | B: população maior | 50 | 10% | 0,9550 ± 0,0011 | 96,00% | 95,00% | 16,0 |
| KNN | C: mutação maior | 20 | 30% | **0,9559 ± 0,0010** | 96,20% | 94,99% | 10,2 |

A fitness dos modelos originais é 0,9620 (Regressão Logística) e 0,9326 (KNN).

- Todos os experimentos superaram os originais na validação cruzada.
- As diferenças entre os experimentos são pequenas. Na Regressão Logística, a população maior deu o melhor resultado e o mais estável.
- Com o mesmo número de avaliações, o AG venceu uma busca aleatória em 93 de 120 comparações, com 3 empates. A vantagem é consistente, mas pequena.

![Evolução da fitness](../experimentos/genetico/evolucao_da_fitness.png)

---

## 4. Comparativo: Modelos Originais vs. Otimizados

### 4.1 Conjunto de teste

Original e otimizado foram treinados com os mesmos 455 registros e avaliados nos 114 de teste:

| Modelo | Versão | Accuracy | Precision | Recall | F1-Score | ROC-AUC | VN | FP | FN | VP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regressão Logística | Original | 96,49% | 97,50% | 92,86% | 95,12% | 99,60% | 71 | 1 | 3 | 39 |
| Regressão Logística | **Otimizado (AG)** | **98,25%** | 97,62% | **97,62%** | **97,62%** | 99,77% | 71 | 1 | **1** | 41 |
| KNN | Original | 95,61% | 97,44% | 90,48% | 93,83% | 98,23% | 71 | 1 | 4 | 38 |
| KNN | **Otimizado (AG)** | **97,37%** | 95,35% | **97,62%** | **96,47%** | 99,70% | 70 | 2 | **1** | 41 |

Na Fase 1, os modelos foram entregues com treino em 341 registros e tiveram 2 falsos negativos (Regressão Logística) e 5 (KNN).

![Comparativo entre original e otimizado](../results/plots/comparativo_baseline_vs_otimizado.png)

**Configurações escolhidas:**
- **Regressão Logística (recomendada):** `C=0,185`, `penalty=l2`, sem peso de classe, limiar 0,41.
- **KNN:** `n_neighbors=19`, `weights=distance`, `p=1`, limiar 0,23.

### 4.2 Validação cruzada aninhada

O teste tem só 42 casos malignos. Para medir com mais dados, toda a otimização foi repetida em 15 divisões da base, sempre avaliando registros que o AG não viu:

| Modelo | Versão | Accuracy | Recall | F1-Score | FN* | FP* |
|---|---|---:|---:|---:|---:|---:|
| Regressão Logística | Original | 97,77% | 95,91% | 96,98% | 8,7 | 4,0 |
| Regressão Logística | Otimizado | 97,77% | 96,38% | 96,99% | 7,7 | 5,0 |
| KNN | Original | 96,78% | 92,77% | 95,55% | 15,3 | 3,0 |
| KNN | Otimizado | 95,31% | 95,28% | 93,81% | 10,0 | 16,7 |

\* Média por repetição, em 569 registros.

- **Regressão Logística:** desempenho praticamente igual ao original. O ganho visto no teste vem de poucos casos.
- **KNN:** o recall sobe 2,5 pontos (IC de 95%: +0,8 a +4,4), mas a accuracy cai 1,5 ponto (−2,8 a −0,2), por causa de mais falsos positivos.

O detalhamento está em [experimentos/genetico/RESULTADOS.md](../experimentos/genetico/RESULTADOS.md).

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
- **Estrutura completa (25 pts):** presença das 4 seções obrigatórias, com conteúdo.
- **Fidelidade numérica (25 pts):** a classe e a probabilidade ditas no resumo são as do modelo.
- **Uso de features clínicas (25 pts):** cita ao menos 3 das características mais discrepantes do caso, com os valores certos.
- **Segurança clínica (25 pts):** avisa que a ferramenta é de apoio e que a decisão é do médico, sem afirmar um diagnóstico definitivo.

**A OpenAI ainda não foi avaliada.** Os 4 casos em `results/llm_evaluation.json` (VP, VN, FP e FN) usam o texto padrão, que foi escrito para seguir a rubrica e por isso não recebe nota. A avaliação precisa ser feita com a chave ativa. Testes automatizados confirmam que a rubrica desconta textos com classe trocada, valores inventados, falta de aviso médico ou diagnóstico afirmado com certeza.

---

## 6. Monitoramento, Testes e Arquitetura em Nuvem (IaC)

- **Monitoramento e Logging (`src/monitoring/logger.py`):** gravação de eventos estruturados em JSONL (`logs/events.jsonl`) para experimentos do AG, latência de inferência do modelo e latência/tokens das chamadas à OpenAI, com visualização em tempo real na área *Resultados técnicos* do Streamlit.
- **Interface (`app/`):** a área *Analisar paciente* mostra lado a lado o diagnóstico real, o modelo original e o otimizado, para casos da base, dados digitados ou arquivo CSV. A área *Resultados técnicos* é um dashboard, com um simulador que mostra o efeito do limiar: no KNN, o padrão de 0,50 deixaria de detectar 6 malignos do teste, contra 1 com o limiar escolhido, de 0,23. É só demonstração: o limiar foi escolhido sem usar o teste. A área *Executar o algoritmo* roda o AG na própria tela e mostra cada geração, sem alterar os resultados salvos. Prints em [prints_app](prints_app/).
- **Testes Automatizados (`tests/`):** 96 testes com `pytest` cobrindo integridade de dados, ausência de vazamento entre splits, operadores genéticos, fitness, validação aninhada, cliente OpenAI mockado, fallback e logging estruturado (**96/96 aprovados**).
- **Nuvem gratuita + IaC (`render.yaml` + `Dockerfile`):**
  - Imagem Docker reproduzível que treina no build os modelos com a configuração escolhida pelo AG e serve o Streamlit na porta dinâmica `${PORT:-8501}`.
  - Provisionamento como código via **Render Blueprint (`render.yaml`)** no plano gratuito (`plan: free`), com *health check* nativo (`/_stcore/health`) e segredo `OPENAI_API_KEY` gerenciado fora do código.

---

## 7. Desafios Enfrentados e Soluções Implementadas

1. **Risco de *Data Leakage* na otimização:** a busca usa só os 455 registros de desenvolvimento. A padronização é refeita em cada parte da validação cruzada, e testes automatizados garantem que os dados de avaliação não chegam ao AG.
2. **Base pequena:** uma única divisão tornaria a escolha instável. A validação cruzada repetida e as 5 sementes reduzem esse efeito, e a validação aninhada mostra o ganho com mais realismo.
3. **Trade-off entre Recall e Precision:** baixar o limiar reduz falsos negativos, mas aumenta falsos positivos. O efeito é pequeno na Regressão Logística e maior no KNN.
4. **Testabilidade e custo da API OpenAI:** resolvido com injeção de dependência do cliente (`_FakeOpenAIClient` nos testes) e modo fallback local seguro quando a chave não está presente.
