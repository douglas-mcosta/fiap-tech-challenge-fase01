# Requisitos: melhoria do app

**Situação:** aprovada em 29/12/2026.

## 1. Objetivo

Transformar o app de um painel técnico em uma demonstração clara do apoio ao diagnóstico. Quem abrir deve entender, em poucos segundos, o que cada modelo previu e por quê.

**Mantido por decisão do grupo:** os três resultados lado a lado, sempre visíveis: **diagnóstico real, original e otimizado**.

## 2. Problemas de hoje

| Problema | Consequência |
|---|---|
| Só mostra pacientes da base, por um número de 0 a 113 | Não dá para avaliar um paciente novo, nem achar um caso interessante |
| A probabilidade de maligno aparece com seta verde para cima | Parece uma melhora, mesmo em caso maligno |
| O limiar aparece solto, sem explicação | Não se entende por que 47% pode ser "maligno" |
| Quatro abas com o mesmo peso | O uso clínico se mistura com a avaliação técnica |
| Nomes em inglês, z-score e JSON na tela | Difícil para quem não é da área |
| Cada interação com a tela grava uma previsão no log | O monitoramento conta previsões que ninguém pediu |

## 3. Critérios de aceite

### R1. Três resultados lado a lado

- [ ] **R1.1** Diagnóstico real, original (Fase 1) e otimizado aparecem juntos, nesta ordem, para qualquer paciente.
- [ ] **R1.2** Cada modelo mostra a classe, a probabilidade de maligno e o limiar, com uma barra que marca o limiar.
- [ ] **R1.3** Não há seta de variação. A classe é indicada por texto e cor, nunca só pela cor.
- [ ] **R1.4** Quando o diagnóstico real é conhecido, cada modelo indica se acertou. Quando não é, aparece "Não informado", sem acerto ou erro.
- [ ] **R1.5** Uma frase resume o caso, por exemplo: "O otimizado identificou um caso maligno que o original não detectou".

### R2. Escolha do paciente

- [ ] **R2.1** Há três formas: caso da base, dados digitados e arquivo CSV.
- [ ] **R2.2** A base oferece casos prontos, agrupados por situação:
  - maligno que só o otimizado detectou;
  - maligno que os dois erraram;
  - alarme falso;
  - acerto dos dois, um benigno e um maligno.
- [ ] **R2.3** Os casos prontos são calculados a partir dos modelos salvos, sem números fixos no código. Situação sem casos não aparece.
- [ ] **R2.4** Também é possível escolher qualquer um dos 114 pacientes de teste.

### R3. Paciente novo

- [ ] **R3.1** O formulário traz as 30 características com nomes em português, em três grupos: média, erro padrão e pior valor.
- [ ] **R3.2** Os campos começam com as medianas da base, com aviso de que são valores de exemplo.
- [ ] **R3.3** Valor negativo impede a análise. Valor fora da faixa vista no treino gera um aviso, mas não impede.
- [ ] **R3.4** O CSV usa o formato de `database/data.csv`. Colunas ausentes ou valores inválidos geram uma mensagem que diz quais são.
- [ ] **R3.5** O CSV mostra os três resultados em cada linha e permite baixar a tabela. Se houver a coluna `diagnosis`, ela é o diagnóstico real; se não, aparece "Não informado".
- [ ] **R3.6** Uma linha do CSV pode ser aberta na tela de resultados, como qualquer outro paciente.

### R4. Explicação

- [ ] **R4.1** A tela diz se o texto veio da OpenAI ou é o texto padrão local.
- [ ] **R4.2** Ao trocar de paciente ou de modelo, a explicação anterior some.
- [ ] **R4.3** As cinco características mais discrepantes aparecem em um gráfico, com o valor do paciente e as médias de benignos e malignos.
- [ ] **R4.4** O campo de notas avisa que o texto é enviado à OpenAI e pede para não incluir dados que identifiquem o paciente.
- [ ] **R4.5** A chave da OpenAI nunca é gravada em arquivo, nem aparece no log ou na tela. O campo começa vazio, mesmo quando a chave vem do `.env`.
- [ ] **R4.6** A rubrica aceita a probabilidade com uma ou duas casas decimais. Hoje, 14,36% é marcado como erro.

### R5. Organização

- [ ] **R5.1** O app tem duas áreas: **Analisar paciente** (inicial) e **Resultados técnicos**.
- [ ] **R5.2** Resultados técnicos reúne o algoritmo genético, a qualidade das explicações e o monitoramento.
- [ ] **R5.3** A ressalva sobre o tamanho do teste e a validação aninhada continua junto do comparativo.
- [ ] **R5.4** Uma previsão só entra no log quando o paciente ou o modelo muda.
- [ ] **R5.5** Todo o texto da interface está em português, e o aviso de apoio à decisão fica visível.

### R6. Qualidade

- [ ] **R6.1** Testes automatizados abrem o app e cobrem as três formas de escolher o paciente, sem chamar a OpenAI.
- [ ] **R6.2** O app funciona com as versões de `requirements.txt` e em telas de notebook e celular.
- [ ] **R6.3** As previsões são idênticas às atuais para os 114 pacientes de teste. Nenhum modelo é alterado.

## 4. Fora do escopo

- Mudar o algoritmo genético, os modelos ou os limiares.
- Trocar o Streamlit ou o fornecedor da LLM.
- Login, banco de dados ou histórico de pacientes.
- Publicação em nuvem.

## 5. Premissas

- "Original" é o modelo entregue na Fase 1, treinado com 341 registros. O app informa isso, porque o otimizado usa 455.
- O diagnóstico real fica sempre à vista, por ser uma demonstração acadêmica.
