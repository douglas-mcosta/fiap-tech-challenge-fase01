# Tarefas: algoritmo genético

Seguem o [design](design.md). Uma tarefa só é marcada depois de verificada.

## Preparação

- [x] **T1.** Criar uma branch e um ambiente `venv` com Python 3.11, `requirements.txt` e `requirements-dev.txt`. *Pronto quando:* `src/train.py` reproduz os números da Fase 1 nesse ambiente.
- [x] **T2.** `dados.py` com a divisão da Fase 1. *Pronto quando:* passam os testes de R3.1 e R3.2.

## Algoritmo

- [x] **T3.** `espaco.py`: genes, limites, sorteio e criação do modelo. *Pronto quando:* a configuração original gera um modelo válido para cada tipo.
- [x] **T4.** `operadores.py`. *Pronto quando:* passa o teste de R1.3.
- [x] **T5.** `fitness.py`. *Pronto quando:* passa o teste de R1.4 e os originais dão cerca de 0,962 e 0,933.
- [x] **T6.** `algoritmo.py`: gerações, elitismo, parada, cache e registro. *Pronto quando:* passam os testes de R1.5 e R1.6.

## Experimentos

- [x] **T7.** `otimizar.py`, com uma opção de execução rápida para testes. *Pronto quando:* a execução rápida gera todos os arquivos.
- [x] **T8.** Rodar A, B e C completos. *Pronto quando:* há 30 execuções registradas (3 experimentos × 5 sementes × 2 modelos).

## Comparação e entrega

- [x] **T9.** `entrega.py`. *Pronto quando:* passa o teste de R4.1.
- [x] **T10.** `comparar.py` e execução única no teste. *Pronto quando:* a tabela atende a R3.3.
- [x] **T11.** `tela.py` e `visualizar.py`. *Pronto quando:* passam os testes de R5.3 e R5.4, e a janela foi conferida com os dois modelos.
- [x] **T12.** `RESULTADOS.md` com método, tabelas, gráficos, discussão e limitações. *Pronto quando:* todo número vem dos arquivos gerados.
- [x] **T13.** Verificação final. *Pronto quando:* todos os testes passam, cada critério de `requirements.md` foi conferido e nenhum arquivo da Fase 1 mudou.

## Validações complementares

- [x] **T14.** `busca_aleatoria.py` e `comparar_busca.py`. *Pronto quando:* um teste confirma que as duas buscas usam o mesmo orçamento (R6.3).
- [x] **T15.** `validar_aninhado.py`. *Pronto quando:* um teste confirma que a parte avaliada não chega ao AG (R6.1).
- [x] **T16.** Resultados no `RESULTADOS.md`, com a conclusão revisada (R6.2).
