# Prints para o relatório

Os prints são gerados por `python src/gerar_prints.py`, que repete as execuções salvas e grava a tela da visualização. Rodar o comando de novo recria as pastas 1 e 2; a pasta 3 vem de `comparar_busca.py` e `validar_aninhado.py`; `avulsos/` recebe as imagens salvas com a tecla S.

## 1_teste_longo

Até 1.000 gerações, com parada após 100 sem melhora. É a evidência usada para definir o limite de gerações.

| Arquivo | Sugestão de legenda |
|---|---|
| `grafico_fim_da_melhora.png` | Em 30 execuções, a última melhora ocorreu na geração 129. |
| `grafico_evolucao.png` | Evolução da melhor fitness no teste longo: o ganho se concentra nas primeiras gerações. |
| `regressao_logistica_vencedora_*` | Regressão Logística (experimento B, semente 3): melhor indivíduo na geração 6, sem melhora até a 106. |
| `regressao_logistica_melhora_mais_tardia_*` | Regressão Logística (experimento C, semente 2): o caso mais tardio, com a última melhora na geração 129 e parada na 229. |
| `knn_vencedora_*` | KNN (experimento A, semente 2): melhor indivíduo na geração 24, sem melhora até a 124. |
| `knn_melhora_mais_tardia_*` | KNN (experimento C, semente 4): última melhora na geração 102 e parada na 202. |

## 2_configuracao_final

Até 130 gerações, com parada após 5 sem melhora. São os resultados oficiais.

| Arquivo | Sugestão de legenda |
|---|---|
| `grafico_evolucao.png` | Evolução da melhor fitness na configuração final. |
| `regressao_logistica_vencedora_*` | Regressão Logística (experimento B, semente 1), modelo recomendado: melhor indivíduo na geração 4 e parada na 9. |
| `knn_vencedora_*` | KNN (experimento C, semente 2): melhor indivíduo na geração 7 e parada na 12. |

Cada execução tem três prints: `1_inicio` (população sorteada, espalhada), `2_ultima_melhora` (quando surge o melhor indivíduo) e `3_fim` (parada, com a população concentrada).

## 3_validacoes_complementares

| Arquivo | Sugestão de legenda |
|---|---|
| `grafico_validacao_aninhada.png` | Diferença entre otimizado e original, com intervalo de 95%: sem ganho demonstrável na Regressão Logística; no KNN, mais recall e menos accuracy. |
| `grafico_busca_aleatoria.png` | Com o mesmo número de avaliações, o AG supera a busca aleatória na maioria das execuções, por margem pequena. |
