# Design: Fase 2, otimização dos modelos de diagnóstico

> **Atualização de 29/12/2026:** o algoritmo genético agora tem [spec própria](../algoritmo-genetico/requirements.md), que vale no lugar das seções sobre ele aqui. Este documento segue como referência para as demais partes do grupo.

Status: **rascunho, aguardando aprovação**. Atende aos [requisitos](requirements.md), citados como R1.1, R1.2 etc.

## 1. Visão geral

```text
 OTIMIZAÇÃO (na máquina do grupo)          BUILD DO DOCKER            APP

 455 registros de desenvolvimento
            │
            ▼
   algoritmo genético ──► experimentos/ ──► train.py ──► models/ ──► app Streamlit
   (3 experimentos,        hiperparâmetros   treina e                     │
    5 sementes)            e histórico       avalia                       ▼
                                               ▲                  contribuições
 114 registros de teste ───────────────────────┘                          │
 (só na avaliação final)                                                  ▼
                                                        LLM por API ou explicação padrão
```

O AG roda fora do build e grava os resultados em `experimentos/`, que fica no Git. O build só treina os modelos com os hiperparâmetros já escolhidos (R8.3).

## 2. Componentes

```text
src/
├── dados.py             # carga e divisão; hoje dentro de train.py
├── avaliacao.py         # métricas e intervalos de confiança
├── genetico/
│   ├── espaco.py        # genes e limites de cada modelo
│   ├── operadores.py    # seleção, cruzamento e mutação
│   ├── fitness.py       # validação cruzada
│   └── algoritmo.py     # gerações, elitismo e cache
├── otimizar.py          # comando que roda os experimentos
├── train.py             # treina original e otimizado, compara e salva
├── contribuicoes.py     # o que pesou em cada predição
├── llm/
│   ├── formato.py       # entrada e saída (Pydantic)
│   ├── prompt.py        # prompt com número de versão
│   ├── cliente.py       # única parte que conhece o provedor
│   ├── explicar.py      # chama, valida e usa a explicação padrão se falhar
│   └── avaliar.py       # avaliação dos 20 casos
└── registro.py          # logs em JSON
experimentos/            # configurações, históricos e resultados
tests/
fase2_otimizacao.ipynb   # demonstração
docs/arquitetura.md
.github/workflows/testes.yml
```

O notebook da Fase 1 e a pasta da CNN não mudam.

## 3. Algoritmo genético (R1)

### Genes

Cada indivíduo é um conjunto de genes tipados, com limites definidos em `espaco.py`.

| Modelo | Gene | Tipo e limites |
|---|---|---|
| Regressão Logística | `C` | real, 0,001 a 100, escala log |
| | `penalty` | `l1` ou `l2` |
| | `class_weight` | nenhum ou `balanced` |
| | `limiar` | real, 0,20 a 0,80 |
| KNN | `n_neighbors` | inteiro, 1 a 31 |
| | `weights` | `uniform` ou `distance` |
| | `p` | inteiro, 1 a 3 |
| | `limiar` | real, 0,20 a 0,80 |

O `limiar` é a probabilidade a partir da qual o caso é classificado como maligno. Na Fase 1 ele é fixo em 0,5.

A Regressão Logística otimizada usa o solver `liblinear`, que aceita `l1` e `l2`. O modelo original mantém a configuração da Fase 1.

### Operadores

| Etapa | Escolha |
|---|---|
| População inicial | Sorteada dentro dos limites, com a configuração original incluída |
| Seleção | Torneio de 3 |
| Cruzamento | Uniforme, com probabilidade de 0,9 por par |
| Mutação | Por gene: gaussiana nos numéricos (log em `C`), sorteio nos categóricos; valores são ajustados aos limites |
| Elitismo | 2 melhores passam sem alteração |
| Parada | 15 gerações ou 5 seguidas sem melhora |

Incluir a configuração original garante que o AG nunca termine com fitness de validação menor que a dela, exceto pela troca de solver na Regressão Logística.

### Fitness (R1.4)

`fitness = 0,5 × recall + 0,5 × F1`, com a média de 15 avaliações: validação cruzada estratificada de 5 partes, repetida 3 vezes. A padronização é ajustada dentro de cada parte, sem vazamento, e as partes são as mesmas para todos os indivíduos.

| Referência | Fitness aproximada |
|---|---:|
| Regressão Logística original | 0,962 |
| KNN original | 0,933 |
| Prever sempre "maligno" | 0,772 |

### Reprodutibilidade e paralelismo (R1.5, R4.5)

Todos os sorteios ocorrem no processo principal, com um gerador por semente. Só a avaliação dos indivíduos é distribuída entre os núcleos, então o resultado não depende da ordem de execução. Indivíduos repetidos vêm do cache.

## 4. Experimentos (R2)

| Experimento | População | Taxa de mutação | O que testa |
|---|---:|---:|---|
| A | 20 | 0,10 | Referência |
| B | 50 | 0,10 | Efeito da população maior |
| C | 20 | 0,30 | Efeito da mutação maior |

Cada experimento roda com 5 sementes para cada modelo.

**Custo estimado:** no máximo cerca de 6.750 avaliações por modelo. Pelos tempos medidos na máquina local, isso dá por volta de 6 minutos para a Regressão Logística e 35 para o KNN, sem contar cache nem paralelismo.

```bash
python src/otimizar.py
```

**Saídas em `experimentos/`:** `config.json`, `historico.csv` (uma linha por geração), `resumo.csv` (média e desvio) e `melhores.json` (a melhor configuração de cada modelo).

## 5. Comparação final (R3)

1. `dados.py` faz a mesma divisão da Fase 1. A função usada pelo AG devolve só os 455 registros de desenvolvimento.
2. Para cada modelo, vence a configuração com maior fitness entre todos os experimentos e sementes.
3. `train.py` treina original e otimizado com os mesmos 455 registros e avalia ambos nos 114 de teste.
4. A tabela também traz os números entregues na Fase 1, que usaram só 341 registros de treino, identificados como referência.
5. O intervalo de confiança de 95% usa bootstrap com 2.000 reamostragens, para cada modelo e para a diferença entre original e otimizado.

**Modelo usado no app:** o otimizado com maior fitness de validação. Essa regra fica definida antes de olhar o teste e não muda conforme o resultado.

## 6. Explicações (R5)

### Fluxo

1. O modelo calcula a probabilidade, e o limiar define a classe.
2. `contribuicoes.py` calcula as 5 características que mais pesaram:
   - **Regressão Logística:** coeficiente × valor padronizado.
   - **KNN:** mudança na probabilidade ao trocar a característica pela mediana.
3. O código define o nível de confiança pela distância entre probabilidade e limiar: baixa (até 0,10), moderada (até 0,30) ou alta.
4. A LLM recebe esses dados e escreve a explicação.
5. O código valida a resposta. Se algo falhar, usa a explicação padrão.
6. O app mostra classe e probabilidade do modelo, o texto e o aviso fixo sobre a decisão do médico.

### Formato

**Entrada:** classe, probabilidade, limiar, nível de confiança, 5 contribuições (nome, valor, direção), métricas do modelo e `observacoes_clinicas`. Este último campo fica vazio agora e prepara o Módulo 3 (R5.6).

**Saída:** `classe_citada`, `resumo`, `fatores`, `confianca`, `limitacoes` e `pontos_a_verificar`. O `classe_citada` serve só para checagem: o app sempre mostra a classe do modelo (R5.2).

### Validação em tempo de execução

A explicação padrão substitui a resposta quando:

- `classe_citada` é diferente da classe do modelo;
- o texto cita um número que não existe na entrada, considerando arredondamento;
- a resposta não segue o formato, foi recusada ou foi cortada;
- não há chave, a conexão falha ou o tempo se esgota.

### Provedor

- **Proposta:** API da Claude, com o SDK oficial `anthropic` e saída estruturada.
- **Modelo:** `claude-opus-5-6`, configurável pela variável `LLM_MODELO`.
- **Custo:** cerca de US$ 0,03 por explicação, estimando 1.500 tokens de entrada e 1.000 de saída (US$ 4 e US$ 20 por milhão). O `claude-haiku-5-5` custa 40 vezes menos e pode ser suficiente.
- **Chave:** só pela variável `ANTHROPIC_API_KEY`, nunca no Git, na imagem ou nos logs.
- **Limites:** 30 segundos por tentativa e uma nova tentativa.
- **Sem chave:** o avaliador ainda consegue ver respostas reais, porque os casos avaliados ficam salvos em `experimentos/llm/`.

**Privacidade:** os dados enviados saem da máquina, e o modelo proposto exige retenção por 30 dias. O dataset é público e sem identificação; `id` nunca é enviado. O app avisa para não informar dados de pacientes reais.

## 7. Avaliação das explicações (R6)

- **Casos:** 20 do conjunto de teste, escolhidos por regra: todos os erros do modelo, os mais próximos do limiar e acertos sorteados com semente fixa. A avaliação ocorre depois da comparação final e não altera o modelo.
- **Ajuste do prompt:** feito só com exemplos de desenvolvimento.
- **Automática:** as mesmas checagens da seção 6, com o percentual de aprovação antes da troca pela explicação padrão.
- **Humana:** pelo menos 2 integrantes dão notas de 1 a 5 para fidelidade, clareza e utilidade, em uma planilha CSV.

## 8. Logs (R4)

Cada evento é uma linha JSON, no terminal e em `logs/`, que fica fora do Git.

| Evento | Campos |
|---|---|
| `geracao` | experimento, modelo, semente, geração, melhor fitness, fitness média, diversidade, tempo |
| `predicao` | versão do modelo, classe, probabilidade, tempo |
| `llm` | modelo, versão do prompt, duração, resultado, motivo da falha |

Os valores das características não são registrados (R4.4).

## 9. App, Docker e entrega (R7 a R9)

- **App:** botão "Explicar resultado" nas abas "Amostra do teste" e "Entrada manual". As quatro abas continuam, usando o limiar do modelo no lugar de 0,5. A aba de métricas passa a mostrar original e otimizado.
- **Ambiente:** `venv` com Python 3.11 e as versões do `requirements.txt`, as mesmas do Docker. Entram `anthropic`, `pydantic` e `pytest`.
- **Docker:** a imagem passa a copiar `experimentos/` e o novo notebook.
- **Fase 1:** criar a tag Git `fase-1` e dar a tag `fase-1` às imagens já publicadas, sem reconstruí-las, **antes** de qualquer push na `master`. A Fase 2 publica `fase-2` e `latest`.

## 10. Testes (R8.2)

| Teste | Requisito |
|---|---|
| Cruzamento e mutação respeitam tipos e limites em muitas sementes | R1.3 |
| Prever sempre "maligno" tem fitness menor que os modelos originais | R1.4 |
| Mesma semente gera o mesmo melhor indivíduo, com 1 ou mais núcleos | R1.5 |
| A melhor fitness nunca piora | R1.6 |
| Nenhum registro de teste entra no AG | R3.1 |
| O modelo original reproduz os números da Fase 1 | R3.2 |
| Logs não contêm chave nem características | R4.4 |
| Classe trocada, número inventado, erro e falta de chave levam à explicação padrão | R5.2, R5.5 |
| O aviso aparece em toda explicação | R5.3 |
| O app abre e classifica sem chave | R7.2 |

A LLM é simulada nos testes, que rodam sem internet. Um teste curto do AG usa população e gerações pequenas.

## 11. Decisões e alternativas

| Decisão | Alternativa | Motivo |
|---|---|---|
| AG próprio | Biblioteca DEAP | O enunciado pede para implementar os operadores |
| Limiar como gene | Limiar fixo em 0,5 | Controla diretamente a troca entre falso negativo e falso positivo |
| Recall e F1 na fitness | Só F1 | Na análise, otimizar só F1 reduziu o recall |
| Contribuições calculadas no código | SHAP | Mais simples e sem nova dependência; para a Regressão Logística, o cálculo é direto |
| LLM por API | Modelo local com Ollama | O avaliador não precisa baixar um modelo grande |
| Resultados do AG no Git | AG durante o build | Build rápido e resultado igual para todos |

## 12. Limitações a declarar no relatório

- A fitness do vencedor é otimista, porque os mesmos dados escolheram e mediram a configuração.
- O teste tem só 42 casos malignos e já foi visto na Fase 1.
- Características muito correlacionadas, como raio, perímetro e área, dividem o peso entre si nas contribuições.
- No KNN, a probabilidade muda em degraus, então algumas contribuições podem ser zero.
- O nível de confiança é uma regra nossa, não uma probabilidade clínica calibrada.
