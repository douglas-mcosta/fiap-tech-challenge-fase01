# Design: dashboard de resultados

## 1. Tela

```text
Analisar paciente | Resultados técnicos                              Modelo: [KNN v]
-------------------------------------------------------------------------------------
[ Visão geral | Algoritmo genético | Explicações | Uso do app ]

  RECALL          MALIGNOS NÃO DETECTADOS   ALARMES FALSOS      ACURÁCIA
  97,6%           1                         2                   97,4%
  era 90,5%       eram 4 (melhorou)         era 1 (piorou)      era 95,6%

  ! Teste pequeno: 42 malignos. Na validação aninhada, com 569 registros, o recall
    vai de 92,8% para 95,3%, e a acurácia cai de 96,8% para 95,3%.

  ACERTOS E ERROS NOS 114 PACIENTES
  Original                               Otimizado
  [38 malignos det. | 4 não det.  ]      [41 malignos det. | 1 não det.  ]
  [ 1 alarme falso  | 71 benignos ]      [ 2 alarmes falsos| 70 benignos ]

  E SE O LIMIAR FOSSE OUTRO?             0,05 ----o--------------- 0,95   [Voltar a 0,23]
  Malignos não detectados: 1             (gráfico: duas curvas e as marcas
  Alarmes falsos: 2                       de 0,23, 0,50 e do valor simulado)
  ! Demonstração. O limiar não foi escolhido com estes pacientes.

  > Ver todos os números
```

Os números do desenho são reais, do KNN.

## 2. O que o simulador vai mostrar

Contagens do modelo otimizado nos 114 pacientes de teste:

| Limiar | Regressão Logística: não detectados / alarmes falsos | KNN: não detectados / alarmes falsos |
|---:|---:|---:|
| 0,20 | 1 / 5 | 0 / 2 |
| **Escolhido (0,41 e 0,23)** | **1 / 1** | **1 / 2** |
| 0,50 | 2 / 0 | 6 / 1 |
| 0,80 | 7 / 0 | 11 / 0 |

Duas observações para a apresentação:

- No KNN, o limiar faz muita diferença: em 0,50, 6 malignos passariam despercebidos.
- No KNN, 0,20 parece melhor que o 0,23 escolhido. Trocar por causa disso seria escolher olhando para o teste. É o motivo do aviso de R3.5, e um bom exemplo de vazamento de dados.

## 3. Arquivos

```text
src/diagnostico/
└── painel.py            # cálculos, sem Streamlit
app/
├── resultados.py        # abas e tabelas (já existe)
└── graficos.py          # gráficos em Altair
tests/
├── conftest.py          # desvia o log dos testes para uma pasta temporária
└── app/
    ├── test_painel.py
    └── test_telas.py    # ganha os casos do dashboard
```

| Função em `painel.py` | O que devolve |
|---|---|
| `indicadores(comparacao)` | Valor atual, anterior e se melhorou, piorou ou ficou igual |
| `contar_erros(probabilidades, reais, limiar)` | Malignos não detectados e alarmes falsos |
| `curva_do_limiar(probabilidades, reais)` | As duas contagens para cada limiar de 0,05 a 0,95 |
| `evolucao(historico, modelo)` | Média, mínimo e máximo por experimento e geração |
| `resumir_uso(eventos)` | Indicadores e contagens do log |

**De onde vem cada dado:** `results/comparison.json` (indicadores e matrizes), modelo otimizado salvo (simulador), `historico.csv` e `melhores.json` (evolução), `validacao_aninhada.json` (aviso) e `logs/events.jsonl` (uso).

## 4. Decisões

| Decisão | Motivo |
|---|---|
| Aprimorar a área atual, sem criar uma terceira | Evita repetir os mesmos resultados em dois lugares |
| Indicadores com o original de 455 registros | Mesma quantidade de dados nos dois lados. Em **Analisar paciente**, o original é o da Fase 1, com 341; por isso, no KNN, ele deixa passar 5 malignos lá e 4 aqui. A tela explica a diferença |
| Simular só o modelo otimizado | O original salvo é o de 341 registros; misturar os dois confundiria a comparação |
| Contagens, e não porcentagens, no simulador | "1 paciente não detectado" é mais claro que 2,4 pontos de recall |
| Altair | Já vem com o Streamlit; não acrescenta dependência |
| Faixa entre mínimo e máximo na evolução | São só 5 sementes; mostrar os extremos é mais direto que o desvio-padrão |
| Eixo da fitness sem começar em zero, com aviso | As diferenças são pequenas e sumiriam |

## 5. Erros

| Situação | O que o app faz |
|---|---|
| Falta um arquivo de `experimentos/genetico/` | Esconde só aquele bloco e diz qual comando gera o arquivo |
| Log ausente, vazio ou com linha inválida | Mostra a mensagem de R5.4 e continua |

## 6. Testes

- **Simulador:** igual a `comparison.json` no limiar escolhido, para os dois modelos. Aumentar o limiar nunca reduz os não detectados nem aumenta os alarmes falsos.
- **Indicadores:** melhora, piora e empate, incluindo métricas em que menor é melhor.
- **Evolução:** quem parou antes mantém o último valor, e o fim da curva bate com `execucoes.csv`.
- **Uso:** log vazio, inválido e com os três tipos de explicação.
- **Telas:** `AppTest` com os dois modelos; mover o simulador não muda **Analisar paciente** nem o log.
- **Visual:** notebook e celular, temas claro e escuro.
