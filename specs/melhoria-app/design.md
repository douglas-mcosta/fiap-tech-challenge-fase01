# Design: melhoria do app

## 1. Tela principal

```text
Analisar paciente | Resultados técnicos          Modelo: [Regressão Logística v]
---------------------------------------------------------------------------------
Paciente:  (•) Caso da base   ( ) Digitar dados   ( ) Enviar CSV
Situação:  [Maligno que só o otimizado detectou v]   Paciente: [112 v]

O otimizado identificou um caso maligno que o original não detectou.

+--------------------+  +------------------------+  +------------------------+
| DIAGNÓSTICO REAL   |  | ORIGINAL (Fase 1)      |  | OTIMIZADO (AG)         |
| Maligno            |  | Benigno     x errou    |  | Maligno     ✓ acertou  |
|                    |  | 46,5% de maligno       |  | 47,4% de maligno       |
|                    |  | [#########|----------] |  | [########|#----------] |
|                    |  | limiar 50%             |  | limiar 41%             |
+--------------------+  +------------------------+  +------------------------+

O que mais chamou a atenção neste paciente    (gráfico: paciente x médias)

[Explicar resultado]     Fonte: OpenAI ou texto padrão
```

O exemplo é real: paciente 112 do teste, com a Regressão Logística.

## 2. Arquivos

```text
app/
├── app.py               # configuração, menu e aviso clínico
├── analisar.py          # tela "Analisar paciente"
└── resultados.py        # tela "Resultados técnicos"
src/diagnostico/
├── caso.py              # previsão dos dois modelos e frase de resumo
├── entrada.py           # validação do formulário e do CSV
└── rotulos.py           # nomes em português das 30 características
tests/app/
├── test_caso.py
├── test_entrada.py
└── test_telas.py
```

As regras ficam em `src/diagnostico/`, sem depender do Streamlit. As telas só desenham, o que facilita os testes.

## 3. Funções principais

| Função | Entrada e saída |
|---|---|
| `avaliar(caracteristicas, modelo, real=None)` | Devolve um `Caso`: real, original e otimizado, cada um com classe, probabilidade, limiar e acerto |
| `resumir(caso)` | Frase de R1.5 |
| `casos_de_exemplo(modelo)` | Situação → pacientes do teste (R2.2) |
| `validar(tabela)` | Dados na ordem esperada pelo modelo, erros e avisos |

O mesmo `Caso` atende às três formas de entrada. Assim, os três resultados aparecem sempre da mesma maneira.

## 4. Situações previstas

Conferi nos modelos atuais quantos pacientes de teste existem em cada situação:

| Situação | Regressão Logística | KNN |
|---|---:|---:|
| Maligno que só o otimizado detectou | 1 | 4 |
| Maligno que os dois erraram | 1 | 1 |
| Alarme falso dos dois | 1 | 1 |
| Alarme falso só do otimizado | 0 | 1 |

O alarme falso só do otimizado deve aparecer no app: ele mostra o custo do limiar mais baixo.

## 5. Decisões

| Decisão | Motivo |
|---|---|
| Real sempre visível, sem botão para revelar | Pedido do grupo: manter os três resultados |
| Barra com marca do limiar, no lugar da seta | A seta sugere melhora ou piora, o que não existe aqui |
| Aviso, e não bloqueio, fora da faixa do treino | Um valor raro é possível, mas a previsão fica menos confiável |
| Chave só no campo de senha ou no `.env` | Evita gravar ou exibir o segredo |
| Gráfico com cada característica em escala própria | As unidades são muito diferentes, como área e concavidade |

## 6. Erros

| Situação | O que o app faz |
|---|---|
| Modelos ausentes | Gera com `gerar_artefatos.py` e mostra que está preparando |
| CSV ilegível, vazio ou sem colunas | Mensagem com o motivo; a tela continua funcionando |
| Falha ou demora da OpenAI | Mostra o texto padrão e avisa |

## 7. Testes

- **Regras:** acerto, erro e real não informado; validação de colunas, texto, vazio, negativo e fora da faixa.
- **Previsões:** iguais às dos modelos salvos nos 114 pacientes, para os dois modelos (R6.3).
- **Telas:** `AppTest` do Streamlit, com cliente falso no lugar da OpenAI.
- **Segredo:** a chave usada no teste não aparece no log nem na tela.
- **Visual:** conferência no navegador em larguras de notebook e celular.
