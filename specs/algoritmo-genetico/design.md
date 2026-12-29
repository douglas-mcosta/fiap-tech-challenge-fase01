# Design: algoritmo genético

Status: **aprovado em 29/12/2026**. Atende aos [requisitos](requirements.md).

## 1. Fluxo

```text
data.csv ──► mesma divisão da Fase 1
                │
                ├── 455 de desenvolvimento ──► otimizar.py ──► melhores.json
                │                              (AG)                 │
                │                                                   ▼
                └── 114 de teste ───────────────────────────► comparar.py ──► tabelas
                                                              (uma vez, no final)
```

## 2. Arquivos

```text
src/
├── genetico/
│   ├── dados.py         # divisão da Fase 1; reaproveita carregar_dados() de train.py
│   ├── espaco.py        # genes, limites e criação do modelo
│   ├── operadores.py    # seleção, cruzamento e mutação
│   ├── fitness.py       # validação cruzada
│   ├── algoritmo.py     # gerações, elitismo e cache
│   ├── busca_aleatoria.py  # referência para o AG
│   ├── predicao.py      # limiar e métricas para o app e a LLM
│   ├── entrega.py       # função usada pelo restante do grupo
│   └── tela.py          # desenho da janela; único arquivo que importa o Pygame
├── otimizar.py          # roda os 3 experimentos
├── comparar.py          # original × otimizado no teste
├── visualizar.py        # AG ao vivo com Pygame
├── gerar_artefatos.py   # modelos otimizados para o app e a LLM
├── gerar_prints.py      # prints e gráficos do relatório
├── comparar_busca.py    # AG × busca aleatória
└── validar_aninhado.py  # validação cruzada aninhada
experimentos/genetico/   # resultados
tests/genetico/
requirements-dev.txt     # pytest e pygame
pytest.ini
```

São todos arquivos novos (R4.3), o que também evita conflitos com o trabalho dos colegas.

## 3. Genes (R1.1)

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

- **Limiar:** probabilidade a partir da qual o caso é classificado como maligno. Na Fase 1 é fixo em 0,5.
- **Solver:** a Regressão Logística otimizada usa `liblinear`, que aceita `l1` e `l2`. A original mantém a configuração da Fase 1.

## 4. Operadores (R1.2, R1.3, R1.6)

| Etapa | Escolha |
|---|---|
| População inicial | Sorteada dentro dos limites, com a configuração original incluída |
| Seleção | Torneio de 3 |
| Cruzamento | Uniforme, com probabilidade de 0,9 por par |
| Mutação | Por gene: gaussiana nos numéricos (log em `C`), sorteio nos categóricos; valores são ajustados aos limites |
| Elitismo | 2 melhores passam sem alteração |
| Parada | 130 gerações ou 5 seguidas sem melhora |

## 5. Fitness (R1.4)

`fitness = 0,5 × recall + 0,5 × F1`

É a média de 15 avaliações: validação cruzada estratificada de 5 partes, repetida 3 vezes, com as mesmas partes para todos os indivíduos. A padronização é ajustada dentro de cada parte, sem vazamento.

O recall evita falsos negativos, o erro mais grave aqui. O F1 impede a solução trivial de chamar tudo de maligno. Referências medidas:

| Referência | Fitness |
|---|---:|
| Regressão Logística original | 0,962 |
| KNN original | 0,933 |
| Prever sempre "maligno" | 0,772 |

## 6. Reprodutibilidade (R1.5)

Todos os sorteios ocorrem no processo principal, com um gerador por semente. Os núcleos extras só dividem execuções inteiras ou avaliações de indivíduos, então a ordem não muda o resultado. Indivíduos repetidos vêm do cache.

## 7. Experimentos (R2)

| Experimento | População | Taxa de mutação | O que testa |
|---|---:|---:|---|
| A | 20 | 0,10 | Referência |
| B | 50 | 0,10 | Efeito da população maior |
| C | 20 | 0,30 | Efeito da mutação maior |

**Limite de gerações:** definido por um teste longo (até 1.000 gerações, parada após 100 sem melhora), em que a última melhora ocorreu na geração 129. A evidência fica em `experimentos/genetico/teste_longo/` e em `prints/`.

**Tempo:** cerca de 1 minuto para as 30 execuções, em um Mac com 10 núcleos. Cada núcleo cuida de uma execução por vez.

```bash
python src/otimizar.py
```

A configuração fica em `experimentos/genetico/config.json`. **Saídas na mesma pasta:** `historico.csv` (uma linha por geração), `execucoes.csv` (uma linha por execução), `resumo.csv` (média e desvio), `melhores.json` e o gráfico de evolução da fitness.

## 8. Comparação final (R3)

```bash
python src/comparar.py
```

1. Para cada modelo, vence a maior fitness entre todos os experimentos e sementes. Em empate, vale a primeira na ordem A, B, C e depois na ordem das sementes.
2. Original e otimizado são treinados com os mesmos 455 registros e avaliados nos 114 de teste.
3. O intervalo de confiança de 95% usa bootstrap com 2.000 reamostragens, para cada modelo e para a diferença entre eles.
4. A tabela traz também os números entregues na Fase 1, treinados com 341 registros, só como referência.

O modelo recomendado ao grupo é o otimizado com maior fitness de validação. A regra é definida antes de olhar o teste.

## 9. Entrega ao grupo (R4)

```python
from genetico.entrega import criar_modelo_otimizado

modelo, limiar = criar_modelo_otimizado()   # ou "regressao_logistica" / "knn"
modelo.fit(x, y)
maligno = modelo.predict_proba(x_novo)[:, 1] >= limiar
```

A função lê `melhores.json` e devolve um pipeline ainda não treinado, com as mesmas etapas da Fase 1 (`padronizacao` e `modelo`).

**Atenção para quem integrar:** `modelo.predict()` usa sempre 0,5 e ignora o limiar otimizado. É preciso usar `predict_proba`, como no exemplo. O app atual também tem o 0,5 fixo.

O resumo para o relatório fica em `experimentos/genetico/RESULTADOS.md`.

## 10. Visualização com Pygame (R5)

```bash
python src/visualizar.py --modelo knn --experimento A --semente 1
```

```text
┌──────────────────────────────┬───────────────────────────┐
│ Evolução da fitness          │ População atual           │
│ melhor, média e linha do     │ cada ponto é um indivíduo;│
│ modelo original              │ a cor indica a fitness    │
├──────────────────────────────┴───────────────────────────┤
│ Geração · gerações sem melhora · melhor indivíduo ·      │
│ recall · F1 · diversidade                                │
├──────────────────────────────────────────────────────────┤
│ Espaço: pausa · ↑↓: velocidade · S: salvar · Esc: sair   │
└──────────────────────────────────────────────────────────┘
```

- **População:** o eixo vertical é o limiar. O horizontal é `C` (escala log) na Regressão Logística e `n_neighbors` no KNN. Ao longo das gerações, os pontos tendem a se agrupar nas melhores regiões.
- **Separação:** `algoritmo.py` entrega o estado a cada geração e não conhece a janela. `otimizar.py` grava esse estado em arquivo; `visualizar.py` o desenha (R5.3, R5.4).
- **Janela responsiva:** o AG roda em segundo plano, e a janela só lê os estados prontos (R5.2). A pausa e a velocidade afetam a exibição, não o cálculo.
- **Uso:** demonstra uma execução por vez, na máquina local. Os 3 experimentos completos continuam em `otimizar.py`, sem janela. No Docker não há tela, então ela não faz parte da imagem.

## 11. Testes (R4.4)

| Teste | Requisito |
|---|---|
| Cruzamento e mutação respeitam tipos e limites em muitas sementes | R1.3 |
| Prever sempre "maligno" perde para os modelos originais | R1.4 |
| A mesma semente dá o mesmo resultado, com 1 ou mais núcleos | R1.5 |
| A melhor fitness nunca piora | R1.6 |
| Nenhum registro de teste chega ao AG | R3.1 |
| A divisão reproduz os números da Fase 1 | R3.2 |
| A função de entrega devolve modelo treinável e limiar válido | R4.1 |
| Com a janela em modo sem tela, o melhor indivíduo é o mesmo | R5.3 |
| Importar o AG não importa o Pygame | R5.4 |

Os testes do AG usam população e gerações pequenas, para serem rápidos.

## 12. Validações complementares (R6)

**Aninhada (`src/validar_aninhado.py`):** 5 partes externas, repetidas 3 vezes, sobre os 569 registros. Em cada parte de treino roda o procedimento completo (3 experimentos × 5 sementes, vence a maior fitness). O vencedor e o original são treinados nela e avaliados na parte que ficou de fora. O intervalo de 95% reamostra registros e usa a média das 3 repetições.

**Busca aleatória (`src/comparar_busca.py`):** para cada execução do AG, sorteia o mesmo número de indivíduos distintos, no mesmo espaço e com a mesma fitness. Também inclui a configuração original, como o AG. Usa só os 455 registros de desenvolvimento.

## 13. Limitações a declarar

- A fitness do vencedor é otimista, porque os mesmos dados escolheram e mediram a configuração.
- O teste tem só 42 casos malignos e já foi visto na Fase 1.
- O solver da Regressão Logística otimizada difere do original. Na configuração padrão, a fitness foi igual nos dois (0,962).
