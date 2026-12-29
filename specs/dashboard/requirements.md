# Requisitos: dashboard de resultados

**Situação:** implementada em 29/12/2026.

## 1. Objetivo

Transformar a área **Resultados técnicos** do app em um dashboard. Quem assiste à apresentação deve entender três coisas sem ler tabelas: o que a otimização melhorou, o que ela custou e quanto se pode confiar nisso.

É um extra: o enunciado da Fase 2 não pede um dashboard. A área **Analisar paciente** não muda.

## 2. Problemas de hoje

| Problema | Consequência |
|---|---|
| Os resultados estão em tabelas de até 9 colunas | O principal, menos falsos negativos, não se destaca |
| Os gráficos são imagens paradas | Não dá para ver o valor de um ponto nem filtrar |
| O limiar aparece só como número | Não se entende por que 0,41 ou 0,23, e não 0,50 |
| Os testes automatizados gravam no mesmo log do app | O monitoramento conta chamadas que ninguém fez |

## 3. Critérios de aceite

### R1. Visão geral

- [x] **R1.1** No topo, quatro indicadores do modelo escolhido no menu: recall, falsos negativos, falsos positivos e acurácia. Cada um mostra o valor do otimizado e o do original.
- [x] **R1.2** A cor da variação indica melhora ou piora, e não aumento ou queda. Menos falsos negativos é melhora; mais falsos positivos é piora. Um texto diz o mesmo, sem depender da cor.
- [x] **R1.3** Os indicadores comparam as versões treinadas com os mesmos 455 registros. A versão entregue na Fase 1, com 341, continua na tabela completa.
- [x] **R1.4** Logo abaixo, um aviso com o resultado da validação cruzada aninhada para o modelo escolhido, em números. Ele fica visível sem abrir nada.
- [x] **R1.5** A tabela completa de hoje continua disponível em "Ver todos os números".

### R2. Acertos e erros

- [x] **R2.1** Duas matrizes de confusão lado a lado, original e otimizado, com os 114 pacientes de teste.
- [x] **R2.2** Cada célula traz o número e o nome em linguagem simples: "Malignos detectados", "Malignos não detectados", "Benignos corretos" e "Alarmes falsos".

### R3. Simulador de limiar

- [x] **R3.1** Um controle de 0,05 a 0,95, em passos de 0,01, muda o limiar do modelo **otimizado**. Começa no limiar escolhido pelo algoritmo.
- [x] **R3.2** Ao mover, mudam na hora os malignos não detectados e os alarmes falsos.
- [x] **R3.3** Um gráfico mostra as duas contagens em toda a faixa, com marcas no limiar escolhido, no padrão de 0,50 e no valor simulado.
- [x] **R3.4** Um botão volta ao limiar escolhido.
- [x] **R3.5** Um aviso fixo diz que é uma demonstração: o limiar foi escolhido com os dados de desenvolvimento, e usar o teste para escolher seria vazamento de dados.
- [x] **R3.6** O simulador não altera a previsão em **Analisar paciente**, nem os arquivos, nem o log.

### R4. Evolução do algoritmo genético

- [x] **R4.1** Gráfico interativo da melhor fitness por geração, com os experimentos A, B e C e a linha do modelo original.
- [x] **R4.2** Mostra a média das 5 sementes e a faixa entre a menor e a maior. Quem parou antes mantém o último valor.
- [x] **R4.3** Ao passar o mouse, aparecem o experimento, a geração e os valores.
- [x] **R4.4** A tabela dos experimentos, a melhor configuração, a validação aninhada e a busca aleatória continuam disponíveis.

### R5. Uso do app

- [x] **R5.1** Indicadores: previsões feitas, tempo típico de resposta (mediana), explicações geradas e falhas da OpenAI.
- [x] **R5.2** Gráfico das previsões por classe, separado por modelo.
- [x] **R5.3** As explicações distinguem OpenAI, texto padrão por falta de chave e texto padrão por falha.
- [x] **R5.4** Sem eventos, aparece uma mensagem no lugar dos gráficos. Linha inválida no log é ignorada.
- [x] **R5.5** Os testes automatizados não gravam no log do app.

### R6. Qualidade

- [x] **R6.1** Os números vêm dos arquivos salvos e dos modelos, sem valores fixos no código. No limiar escolhido, o simulador dá o mesmo resultado de `results/comparison.json`.
- [x] **R6.2** Todo gráfico tem título, unidade e os números em tabela. Nenhuma informação depende só da cor.
- [x] **R6.3** Funciona em notebook e celular, nos temas claro e escuro, com as versões de `requirements.txt`.
- [x] **R6.4** Textos escritos pelo projeto em português, com vírgula nos decimais.
- [x] **R6.5** Testes automatizados cobrem os cálculos e abrem as telas, sem chamar a OpenAI.

## 4. Fora do escopo

- Rodar o algoritmo genético pelo app.
- Mudar modelos, limiares ou resultados salvos.
- Simular o limiar do modelo original.
- Banco de dados, login ou ferramenta externa de dashboard.

## 5. Premissas

- O menu lateral continua definindo o modelo, para todo o app.
- O log é local. No Docker e no Render, ele recomeça a cada nova publicação.
