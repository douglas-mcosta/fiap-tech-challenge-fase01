# Algoritmo genético: método e resultados

Resumo para o relatório técnico e o vídeo. Todos os números vêm dos arquivos desta pasta.

## Conclusão

O algoritmo genético (AG) encontrou configurações melhores que as originais para os dois modelos. No teste, os falsos negativos caíram de 3 para 1 na Regressão Logística e de 4 para 1 no KNN.

Uma avaliação mais rigorosa, a [validação cruzada aninhada](#validação-cruzada-aninhada), mostra que **o ganho real é menor do que o teste sugere**:

- **Regressão Logística:** otimizado e original têm desempenho praticamente igual.
- **KNN:** o otimizado deixa passar menos casos malignos, mas gera bem mais alarmes falsos.

Como método de busca, o AG foi melhor que uma [busca aleatória](#comparação-com-busca-aleatória) de mesmo custo, por uma margem pequena.

**Modelo recomendado:** Regressão Logística otimizada, por ter a maior fitness na validação cruzada. A escolha foi feita antes das validações complementares e não mudou com elas. A versão original é uma alternativa equivalente.

## Método

- **Indivíduo:** um conjunto de hiperparâmetros e o limiar de decisão, isto é, a probabilidade a partir da qual o caso é classificado como maligno.
- **Fitness:** `0,5 × recall + 0,5 × F1`. O recall evita falsos negativos, e o F1 impede a solução trivial de classificar tudo como maligno.
- **Avaliação:** validação cruzada de 5 partes repetida 3 vezes, só com os 455 registros de desenvolvimento.
- **Operadores:** torneio de 3, cruzamento uniforme, mutação por gene e elitismo de 2 indivíduos.
- **Parada:** 130 gerações ou 5 seguidas sem melhora. A escolha está explicada abaixo.
- **População inicial:** inclui a configuração original, e o restante é sorteado.

| Modelo | Genes |
|---|---|
| Regressão Logística | `C` (0,001 a 100), `penalty` (l1, l2), `class_weight` (nenhum, balanced), limiar (0,20 a 0,80) |
| KNN | `n_neighbors` (1 a 31), `weights` (uniform, distance), `p` (1 a 3), limiar (0,20 a 0,80) |

## Quantas gerações usar

Para não escolher o limite de gerações no chute, fizemos primeiro um **teste longo**: até 1.000 gerações, com parada só após 100 seguidas sem melhora. Foram as mesmas 30 execuções (3 experimentos, 5 sementes, 2 modelos).

![Fim da melhora no teste longo](prints/1_teste_longo/grafico_fim_da_melhora.png)

| Até a geração | Execuções que já não melhoraram mais |
|---:|---:|
| 20 | 17 de 30 |
| 50 | 24 de 30 |
| 100 | 28 de 30 |
| **130** | **30 de 30** |

A última melhora ocorreu na **geração 129**. Por isso, o limite foi ajustado para **130 gerações**, e a regra de parada voltou a ser de **5 gerações sem melhora**.

| | Teste longo | Configuração final |
|---|---:|---:|
| Limite de gerações | 1.000 | 130 |
| Parada sem melhora | 100 | 5 |
| Gerações executadas | 100 a 229 | 5 a 23 |
| Total de avaliações | 19.741 | 4.398 |
| Melhor fitness, Regressão Logística | 0,97412 | 0,97407 |
| Melhor fitness, KNN | 0,95676 | 0,95676 |
| Fitness média, Regressão Logística | 0,97362 | 0,97236 |
| Fitness média, KNN | 0,95608 | 0,95533 |

- **A configuração final faz 78% menos avaliações** e chega praticamente ao mesmo melhor modelo.
- **Quem define o fim é a parada de 5**, não o limite de 130, que fica como margem de segurança.
- **Há um custo:** a parada de 5 interrompeu 19 das 30 execuções antes de uma melhora que viria depois. A perda média foi pequena, de cerca de 0,001 de fitness. Rodar 5 sementes e ficar com a melhor compensa isso.

## Experimentos

Média e desvio padrão da melhor fitness em 5 sementes:

| Experimento | População | Mutação | Regressão Logística | KNN |
|---|---:|---:|---:|---:|
| Modelo original | | | 0,9620 | 0,9326 |
| A: referência | 20 | 0,10 | 0,9719 ± 0,0016 | 0,9550 ± 0,0013 |
| B: população maior | 50 | 0,10 | **0,9733 ± 0,0007** | 0,9550 ± 0,0011 |
| C: mutação maior | 20 | 0,30 | 0,9719 ± 0,0018 | **0,9559 ± 0,0010** |

![Evolução da fitness](evolucao_da_fitness.png)

- **Todas as 30 execuções superaram o modelo original** na validação cruzada.
- **As diferenças entre A, B e C são pequenas**, próximas do desvio entre sementes. Não dá para afirmar que uma configuração é melhor em geral.
- **Todas pararam por falta de melhora**, entre as gerações 5 e 23.
- **B custou mais:** cerca de 229 avaliações por execução na Regressão Logística, contra 80 em A.
- **Boa parte do ganho já aparece na população inicial:** de 51% a 77% na Regressão Logística e de 79% a 86% no KNN. O espaço de busca é pequeno e tem muitas configurações boas; as gerações seguintes fazem o ajuste fino.

## Melhores configurações

| Modelo | Original | Otimizado |
|---|---|---|
| Regressão Logística | `C`=1, l2, sem peso de classe, limiar 0,50 | `C`=0,185, l2, sem peso de classe, limiar 0,41 |
| KNN | 5 vizinhos, `uniform`, `p`=2, limiar 0,50 | 19 vizinhos, `distance`, `p`=1, limiar 0,23 |

Nos dois casos o limiar caiu: o modelo passa a sinalizar como maligno com uma probabilidade menor. É coerente com uma fitness que valoriza o recall.

Na validação cruzada:

| Modelo | Recall original | Recall otimizado | F1 original | F1 otimizado |
|---|---:|---:|---:|---:|
| Regressão Logística | 0,9569 | 0,9745 | 0,9672 | 0,9736 |
| KNN | 0,9157 | 0,9627 | 0,9494 | 0,9508 |

## Comparação no conjunto de teste

São os mesmos 114 registros da Fase 1. Original e otimizado foram treinados com os mesmos 455 registros.

| Modelo | Versão | Accuracy | Recall | F1 | Falsos negativos | Falsos positivos |
|---|---|---:|---:|---:|---:|---:|
| Regressão Logística | Original | 96,49% | 92,86% | 95,12% | 3 | 1 |
| Regressão Logística | **Otimizado** | **98,25%** | **97,62%** | **97,62%** | **1** | **1** |
| KNN | Original | 95,61% | 90,48% | 93,83% | 4 | 1 |
| KNN | **Otimizado** | **97,37%** | **97,62%** | **96,47%** | **1** | **2** |

Diferença entre otimizado e original, com intervalo de confiança de 95%:

| Modelo | Recall | F1 |
|---|---|---|
| Regressão Logística | +4,8 pontos (0,0 a +11,9) | +2,5 pontos (0,0 a +6,5) |
| KNN | +7,1 pontos (0,0 a +16,7) | +2,6 pontos (−2,1 a +7,9) |

- **Na prática, poucos casos mudaram:** 2 previsões na Regressão Logística e 4 no KNN.
- **O KNN trocou erros:** 3 falsos negativos a menos e 1 falso positivo a mais.
- **Atenção ao comparar com o relatório da Fase 1:** lá, a Regressão Logística teve 2 falsos negativos e o KNN teve 5, porque foram treinados com 341 registros. A comparação justa é a da tabela acima.

## Validação cruzada aninhada

O teste tem só 42 casos malignos. Para medir com mais dados, repetimos **toda a otimização** 15 vezes (5 partes, 3 repetições). Em cada vez, o AG só viu a parte de treino, e o vencedor foi avaliado na parte que ficou de fora. Assim, os 569 registros da base, com 212 casos malignos, são avaliados em cada repetição.

| Modelo | Versão | Accuracy | Recall | F1 | Falsos negativos* | Falsos positivos* |
|---|---|---:|---:|---:|---:|---:|
| Regressão Logística | Original | 97,77% | 95,91% | 96,98% | 8,7 | 4,0 |
| Regressão Logística | Otimizado | 97,77% | 96,38% | 96,99% | 7,7 | 5,0 |
| KNN | Original | 96,78% | 92,77% | 95,55% | 15,3 | 3,0 |
| KNN | Otimizado | 95,31% | 95,28% | 93,81% | 10,0 | 16,7 |

\* Média por repetição, em 569 registros.

![Diferença entre otimizado e original na validação aninhada](prints/3_validacoes_complementares/grafico_validacao_aninhada.png)

| Diferença (IC de 95%) | Accuracy | Recall | F1 |
|---|---|---|---|
| Regressão Logística | 0,0 ponto (−0,7 a +0,6) | +0,5 ponto (−0,9 a +1,9) | 0,0 ponto (−0,9 a +0,9) |
| KNN | −1,5 ponto (−2,8 a −0,2) | +2,5 pontos (+0,8 a +4,4) | −1,7 ponto (−3,4 a 0,0) |

- **Na Regressão Logística, não há ganho demonstrável.** O modelo original já estava perto do melhor que esse espaço de busca oferece.
- **No KNN, há uma troca clara:** cerca de 5 falsos negativos a menos e 14 falsos positivos a mais por repetição. Pode valer a pena em uma triagem, mas não é uma melhora em tudo.
- **O teste de 114 registros foi favorável aos otimizados.** Com poucos casos, 2 ou 3 previsões mudam bastante o resultado.

## Comparação com busca aleatória

Para cada execução do AG, uma busca aleatória avaliou o mesmo número de configurações. Foram 20 sementes por experimento.

![AG e busca aleatória com o mesmo número de avaliações](prints/3_validacoes_complementares/grafico_busca_aleatoria.png)

| Modelo | Experimento | Fitness do AG | Fitness da busca aleatória | Diferença (IC de 95%) | AG venceu |
|---|---|---:|---:|---|---:|
| Regressão Logística | A | 0,9715 | 0,9691 | 0,0024 (0,0013 a 0,0035) | 16 de 20 |
| Regressão Logística | B | 0,9731 | 0,9712 | 0,0019 (0,0012 a 0,0027) | 15 de 20 |
| Regressão Logística | C | 0,9722 | 0,9699 | 0,0024 (0,0014 a 0,0034) | 15 de 20 |
| KNN | A | 0,9539 | 0,9532 | 0,0007 (−0,0001 a 0,0015) | 13 de 20 |
| KNN | B | 0,9555 | 0,9535 | 0,0021 (0,0014 a 0,0028) | 18 de 20 |
| KNN | C | 0,9547 | 0,9528 | 0,0019 (0,0012 a 0,0027) | 16 de 20 |

- **O AG venceu 93 de 120 disputas**, com 3 empates. Só no KNN com o experimento A a diferença pode ser acaso.
- **A vantagem é pequena** e vale para a fitness na validação cruzada. Não prova um diagnóstico melhor.
- **A busca aleatória também pode chegar ao topo:** na Regressão Logística, a melhor delas igualou a maior fitness do AG nessas 20 sementes (0,9741).

## Limitações

- A fitness dos vencedores é otimista, porque os mesmos dados escolheram e mediram as configurações. A validação aninhada corrige isso para o procedimento, não para o modelo específico recomendado.
- O teste é pequeno e já tinha sido visto na Fase 1.
- O limite de gerações foi ajustado depois de rodadas anteriores já avaliadas no teste. A escolha dos hiperparâmetros e do limite usou só a validação cruzada, e as métricas no teste foram as mesmas em todas as rodadas.
- A Regressão Logística otimizada usa o solver `liblinear`, e a original usa `lbfgs`.
- O AG foi comparado só com a busca aleatória, não com métodos como a otimização bayesiana.
- Os intervalos da validação aninhada consideram a variação entre registros, mas não toda a variação de treinar em outra base.
- Durante a busca, algumas configurações da Regressão Logística não convergiram totalmente em 1.000 iterações. Nenhum dos vencedores da validação aninhada teve esse problema.
- O modelo é uma ferramenta de apoio. A decisão final é do médico.

## Visualização

Regressão Logística, na execução vencedora (experimento B, semente 1):

![Tela do Pygame com a Regressão Logística](prints/2_configuracao_final/regressao_logistica_vencedora_3_fim_geracao_9.png)

KNN, na execução vencedora (experimento C, semente 2):

![Tela do Pygame com o KNN](prints/2_configuracao_final/knn_vencedora_3_fim_geracao_12.png)

## Como usar o modelo otimizado

```python
from genetico.entrega import criar_modelo_otimizado  # com src/ no caminho do Python

modelo, limiar = criar_modelo_otimizado()
modelo.fit(x, y)
maligno = modelo.predict_proba(x_novo)[:, 1] >= limiar
```

Não use `modelo.predict()`: ele aplica sempre o limiar 0,5 e ignora o otimizado.

## Como reproduzir

Com Python 3.11, na raiz do repositório:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

python src/otimizar.py      # experimentos: cerca de 1 minuto em um Mac com 10 núcleos
python src/comparar.py      # comparação no teste
python src/gerar_prints.py  # prints e gráficos do relatório
python src/comparar_busca.py    # cerca de 20 minutos com 3 núcleos
python src/validar_aninhado.py  # cerca de 25 minutos com 5 núcleos
python src/visualizar.py --modelo knn --experimento C --semente 2   # janela ao vivo
python -m pytest            # testes
```

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `prints/` | Prints e gráficos, com [sugestões de legenda](prints/LEIA-ME.md) |
| `teste_longo/` | Configuração e resultados do teste com até 1.000 gerações |
| `config.json` | Configuração dos experimentos |
| `historico.csv` | Uma linha por geração |
| `execucoes.csv` | Uma linha por execução, com o melhor indivíduo |
| `resumo.csv` | Média e desvio por experimento |
| `melhores.json` | Configurações escolhidas |
| `comparacao.csv` e `comparacao.json` | Resultados no teste |
| `validacao_aninhada*` | Métricas, previsões e configurações escolhidas em cada divisão |
| `busca_aleatoria.*` | Execuções e resumo da comparação com busca aleatória |
