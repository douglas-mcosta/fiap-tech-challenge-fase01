# Requisitos: algoritmo genético

Status: **aprovado em 29/12/2026**. Data: 29/12/2026.

Cobre só o item **"1. Otimização via Algoritmos Genéticos"** do Projeto 1, no [enunciado da Fase 2](<../../requisitos/IADT - Fase 2 - Tech challenge.md>).

## 1. Objetivo

Otimizar com algoritmo genético (AG) os hiperparâmetros da Regressão Logística e do KNN da Fase 1, comparar com os modelos originais e entregar o resultado pronto para o restante do grupo usar.

## 2. Critérios de aceite

### R1. Algoritmo

- [x] **R1.1** O AG otimiza a Regressão Logística e o KNN, cada um com sua codificação de genes documentada.
- [x] **R1.2** Seleção, cruzamento e mutação são implementados no projeto, sem biblioteca pronta de AG.
- [x] **R1.3** Todo indivíduo gerado respeita os tipos e limites dos genes.
- [x] **R1.4** A fitness usa recall e F1 da classe maligna. Prever sempre "maligno" recebe fitness menor que os modelos originais.
- [x] **R1.5** A mesma configuração e semente, com as mesmas versões de bibliotecas, encontra o mesmo melhor indivíduo.
- [x] **R1.6** A melhor fitness nunca piora de uma geração para a outra.

### R2. Experimentos

- [x] **R2.1** Há 3 experimentos, com tamanhos de população e taxas de mutação diferentes.
- [x] **R2.2** Cada experimento roda com 5 sementes e reporta média e desvio padrão, para o resultado não depender de um único sorteio.
- [x] **R2.3** Cada geração registra melhor fitness, fitness média, diversidade e tempo.
- [x] **R2.4** Um comando documentado reproduz os experimentos, e os resultados ficam no Git.

### R3. Comparação com os originais

- [x] **R3.1** O AG usa só os 455 registros de desenvolvimento. Um teste garante que os 114 de teste não entram.
- [x] **R3.2** Original e otimizado são treinados com os mesmos dados e avaliados no mesmo teste da Fase 1.
- [x] **R3.3** A comparação traz accuracy, recall, F1, falsos negativos, falsos positivos e intervalo de confiança.
- [x] **R3.4** O resultado é reportado como sair. **Superar o original no teste não é critério de aceite.**

### R4. Entrega ao grupo

- [x] **R4.1** Uma função devolve o modelo otimizado e seu limiar de decisão, sem que o colega precise conhecer o AG.
- [x] **R4.2** Há um resumo com método, tabelas e gráficos, pronto para o relatório e o vídeo.
- [x] **R4.3** Os arquivos da Fase 1 não são alterados, exceto o `.gitignore`, que passa a ignorar `.venv/`.
- [x] **R4.4** Testes automatizados cobrem R1.3 a R1.6, R3.1, R4.1 e R5.3.

### R5. Visualização com Pygame

Não é exigida pelo enunciado; foi pedida para acompanhar a evolução e enriquecer o vídeo.

- [x] **R5.1** Uma janela mostra o AG ao vivo: evolução da fitness, população atual e melhor indivíduo.
- [x] **R5.2** O usuário pode pausar, mudar a velocidade, salvar uma imagem e fechar. A janela responde mesmo durante os cálculos.
- [x] **R5.3** A visualização não altera o resultado: a mesma semente dá o mesmo melhor indivíduo com ou sem janela.
- [x] **R5.4** O AG, os experimentos e a função de entrega funcionam sem o Pygame instalado.

### R6. Validações complementares

Acrescentadas em 29/12/2026 para reduzir as limitações do estudo. **O modelo recomendado não muda com o resultado delas**, que é reportado como sair.

- [x] **R6.1** Validação cruzada aninhada na base completa: o procedimento inteiro do AG roda só na parte de treino de cada divisão, e um teste garante que a parte avaliada não chega ao AG.
- [x] **R6.2** Original e otimizado são comparados nos mesmos registros, com intervalo de confiança da diferença.
- [x] **R6.3** Busca aleatória com o mesmo número de avaliações de cada execução do AG, com 20 sementes por experimento.

## 3. Fora do escopo

Ficam com o restante do grupo:

- LLM, explicações e sua avaliação;
- app, Docker e GitHub Actions;
- logs de predições, escalabilidade e arquitetura geral;
- relatório final e vídeo, além do resumo de R4.2.

Também ficam de fora modelos novos, a CNN de pneumonia e a nuvem.

## 4. Premissa

A CNN era o extra da Fase 1, então otimizar os dois modelos de tumores atende ao enunciado. Vale confirmar com a FIAP.

## 5. Riscos

| Risco | Como tratar |
|---|---|
| Ganho pequeno: a Regressão Logística já tem F1 de 0,967 em validação cruzada | R3.4 e discussão no resumo |
| Teste pequeno: um caso maligno vale 2,4 pontos de recall | R3.3, com intervalo de confiança |
| O teste já foi visto na Fase 1 | Declarar como limitação e não usá-lo para escolher nada |
