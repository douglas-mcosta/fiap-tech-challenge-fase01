# Requisitos: Fase 2, otimização dos modelos de diagnóstico

> **Atualização de 29/12/2026:** o algoritmo genético agora tem [spec própria](../algoritmo-genetico/requirements.md), que vale no lugar das seções sobre ele aqui. Este documento segue como referência para as demais partes do grupo.

Status: **escopo definido em 28/12/2026: só o obrigatório, bem feito, sem nuvem e sem extras.**

Fontes: [enunciado da Fase 2](<../../requisitos/IADT - Fase 2 - Tech challenge.md>) e [análise do repositório](../../analise_fase2.md).

## 1. Objetivo

Otimizar com algoritmo genético (AG) os hiperparâmetros dos modelos de tumores mamários da Fase 1 e explicar cada predição em linguagem natural com uma LLM, para apoiar profissionais de saúde. A decisão final é sempre do médico.

## 2. Usuários e casos de uso

| ID | Quem | Quer | Para |
|---|---|---|---|
| U1 | Profissional de saúde | Ler uma explicação clara da predição | Entender o que pesou no resultado e o quanto confiar nele |
| U2 | Integrante do grupo | Rodar e repetir experimentos do AG | Comparar configurações e justificar a escolha |
| U3 | Avaliador da FIAP | Executar o projeto e ver os resultados | Conferir os requisitos do enunciado |

## 3. Requisitos e critérios de aceite

Origem: **E** = exigido pelo enunciado; **G** = proposto por nós. Só ficaram os itens G necessários para o obrigatório ser confiável, demonstrável e não danificar a entrega da Fase 1.

### R1. Algoritmo genético (E)

- [ ] **R1.1** O AG otimiza a Regressão Logística e o KNN da Fase 1, cada um com sua codificação de genes documentada.
- [ ] **R1.2** Seleção, cruzamento e mutação são implementados no projeto, sem biblioteca pronta de AG.
- [ ] **R1.3** Todo indivíduo gerado por cruzamento ou mutação respeita os limites e tipos dos genes.
- [ ] **R1.4** A fitness usa métricas do modelo e valoriza o recall da classe maligna. Um classificador que prevê sempre "maligno" recebe fitness menor que os modelos originais.
- [ ] **R1.5** Dados os mesmos dados, configuração, semente e versões de bibliotecas, duas execuções encontram o mesmo melhor indivíduo.
- [ ] **R1.6** Com elitismo, a melhor fitness nunca piora de uma geração para a outra.

### R2. Experimentos (E)

- [ ] **R2.1** Há pelo menos 3 experimentos, com tamanhos de população e taxas de mutação diferentes.
- [ ] **R2.2** Cada experimento roda com pelo menos 5 sementes e reporta média e desvio padrão. (G)
- [ ] **R2.3** Configurações e resultados ficam versionados no repositório, e um comando documentado os reproduz.

### R3. Comparação com os modelos originais (E)

- [ ] **R3.1** O AG e a escolha da configuração usam só os 455 registros de desenvolvimento. Um teste automatizado garante que os 114 registros de teste não entram.
- [ ] **R3.2** Original e otimizado são treinados com os mesmos dados e avaliados no mesmo conjunto de teste da Fase 1.
- [ ] **R3.3** A comparação mostra accuracy, recall, F1, falsos negativos, falsos positivos e intervalo de confiança.
- [ ] **R3.4** O resultado é reportado como sair, mesmo que o otimizado empate ou perca. **Superar o original no teste não é critério de aceite.**

### R4. Monitoramento e logging (E)

- [ ] **R4.1** Cada geração registra experimento, semente, melhor fitness, fitness média, diversidade e tempo.
- [ ] **R4.2** Cada predição no app registra data, versão do modelo, classe, probabilidade e tempo de resposta.
- [ ] **R4.3** Cada chamada à LLM registra modelo, versão do prompt, duração e sucesso ou falha.
- [ ] **R4.4** Os logs são estruturados e não contêm chaves nem os valores das características do paciente.
- [ ] **R4.5** A avaliação do AG pode usar vários núcleos, e o relatório descreve como a solução escalaria.

### R5. Explicações com LLM (E)

- [ ] **R5.1** Para uma predição, o sistema gera um texto em português com resumo, fatores que mais pesaram, nível de confiança, limitações e pontos que o médico deve verificar, sem sugerir tratamento.
- [ ] **R5.2** A classe e a probabilidade vêm sempre do modelo de classificação. A LLM não as altera.
- [ ] **R5.3** Toda explicação exibida traz o aviso de que a decisão é do médico, inserido pelo código e não pela LLM.
- [ ] **R5.4** O prompt proíbe inventar valores, sugerir tratamento e tratar associação como causa.
- [ ] **R5.5** Sem chave, sem conexão ou com erro da LLM, o app mostra a predição e uma explicação padrão, sem quebrar.
- [ ] **R5.6** A entrada da LLM é um formato documentado, que aceite dados textuais no Módulo 3.

### R6. Qualidade das explicações (E)

- [ ] **R6.1** Pelo menos 20 casos são avaliados, incluindo acertos, erros e casos próximos do limiar.
- [ ] **R6.2** Uma checagem automática verifica se a classe está correta e se os números citados existem na entrada.
- [ ] **R6.3** O grupo dá notas de 1 a 5 para fidelidade, clareza e utilidade.

### R7. Aplicação (G)

- [ ] **R7.1** O usuário consegue pedir, no app de tumores, a explicação de uma predição.
- [ ] **R7.2** As quatro abas atuais continuam funcionando.

### R8. Código, testes e entrega (E)

- [ ] **R8.1** Um ambiente virtual novo, criado pelas instruções do README, executa o projeto. As versões são as mesmas do Docker.
- [ ] **R8.2** Testes automatizados cobrem operadores, fitness, separação dos dados e o caminho sem LLM. Eles rodam sem internet nem chave, também no GitHub Actions.
- [ ] **R8.3** A imagem Docker não executa o AG durante o build; usa os hiperparâmetros já salvos.
- [ ] **R8.4** Há documentação com diagrama de arquitetura e um notebook de demonstração.
- [ ] **R8.5** O relatório técnico cobre AG e resultados, LLM e prompts, comparativo, desafios e soluções.
- [ ] **R8.6** O vídeo tem até 15 minutos e mostra o sistema em execução, os componentes, os resultados do AG e a LLM.

### R9. Preservar a Fase 1 (G)

- [ ] **R9.1** O estado entregue fica marcado com a tag Git `fase-1`.
- [ ] **R9.2** As imagens Docker da Fase 1 continuam disponíveis em uma tag própria depois da publicação da Fase 2.

## 4. Fora do escopo

- Projeto 2 (otimização de rotas).
- Implantação em nuvem e IaC, que são opcionais.
- Random Forest ou outros modelos novos, e otimização da CNN de pneumonia.
- Busca aleatória como comparação e testes entre versões de prompt.
- Tela do app com a evolução do AG: os resultados ficam no notebook e no relatório.
- Uso clínico real ou com dados reais de pacientes.
- API própria: o acesso é pelo app, então a "documentação da API (se aplicável)" não se aplica.
- LLM fazendo diagnóstico, sugerindo tratamento ou respondendo perguntas livres.
- Treinar ou ajustar (fine-tuning) uma LLM.
- Trocar o dataset ou o conjunto de teste da Fase 1.

## 5. Premissas

Assumi estes pontos porque ainda não foram confirmados:

1. O grupo escolheu o **Projeto 1**.
2. A Fase 2 continua **neste repositório**.
3. A CNN de pneumonia, que era o extra da Fase 1, **não precisa ser otimizada** para cumprir o enunciado.
4. O item "escalabilidade automática" é atendido por logging, documentação e R4.5, já que a nuvem é opcional.
5. A LLM será usada **por API**, com explicação padrão quando não houver chave.

## 6. Perguntas em aberto

| # | Pergunta | Afeta | Até quando |
|---|---|---|---|
| 1 | O grupo confirma a premissa 5 (LLM por API)? | R5 | Na aprovação do design |
| 2 | Qual é o prazo de entrega? | Ordem das tarefas | Antes das tarefas |
| 3 | A FIAP concorda com as premissas 3 e 4? | R1 e R4 | Antes de fechar o relatório |

## 7. Riscos

| Risco | Como tratar |
|---|---|
| Ganho pequeno ou nulo, pois a Regressão Logística já tem F1 de 0,967 em validação cruzada | R3.4 e discussão no relatório |
| Teste pequeno: um caso maligno vale 2,4 pontos de recall | R3.3, com intervalo de confiança |
| O teste já foi visto na Fase 1 | Declarar como limitação e não usá-lo para escolher nada |
| LLM gerar texto incorreto | R5.2 a R5.4 e R6 |
