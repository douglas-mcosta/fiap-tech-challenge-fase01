# Análise da Fase 2: o que temos e o que falta fazer

Data: 28/12/2026. Base: [enunciado da Fase 2](<requisitos/IADT - Fase 2 - Tech challenge.md>) e o código atual do repositório.

## 1. Resumo

- **Seguir pelo Projeto 1 (otimização de modelos de diagnóstico).** Ele parte dos modelos da Fase 1, que já estão prontos. O Projeto 2 (rotas) começaria do zero.
- **Faltam quatro blocos:** algoritmo genético (AG), integração com LLM, logging/monitoramento e testes automatizados. Nenhum deles existe hoje no repositório.
- **O ganho possível no modelo de tumores é pequeno.** A Regressão Logística já tem F1 de 0,967 em validação cruzada, e uma busca aleatória de teste chegou a 0,968. O KNN tem mais espaço: de 0,949 para 0,959.
- **Por isso, a qualidade do experimento pesa mais que o ganho final:** fitness bem justificada, comparação justa e discussão honesta dos resultados.
- **Antes de mexer no código, é preciso preservar a entrega da Fase 1.** Hoje, qualquer push na `master` substitui as imagens Docker `latest` que foram entregues.

## 2. O que já temos

| Item | Situação | Onde |
|---|---|---|
| Regressão Logística e KNN (tumores) | Pronto | `src/train.py`, `tech-challenge.ipynb` |
| CNN de pneumonia (extra da Fase 1) | Pronto, com muitos falsos positivos | `desafio-visao-computacional/` |
| Divisão 60/20/20 estratificada, semente 42 | Pronto | `src/train.py` |
| Interfaces Streamlit | Prontas, uma por modelo | `app/app.py`, `desafio-visao-computacional/app/app.py` |
| Docker e publicação automática | Pronto | `Dockerfile`, `.github/workflows/docker-publish.yml` |
| Interpretação do modelo | Parcial: só coeficientes, sem SHAP | `tech-challenge.ipynb`, seção 11 |
| Ajuste de hiperparâmetros | Quase nenhum: só K em {3, 5, 7, 9, 11} | `tech-challenge.ipynb`, seção 7 |

### Resultados da Fase 1 (linha de base)

Conjunto de teste, classe positiva = maligno ou pneumonia:

| Modelo | Accuracy | Recall | F1 | Falsos negativos | Falsos positivos |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 97,37% | 95,24% | 96,39% | 2 | 1 |
| KNN (K=5) | 94,74% | 88,10% | 92,50% | 5 | 1 |
| CNN de pneumonia | 74,52% | 99,49% | 82,99% | 2 | 157 |

Os números da CNN são os do modelo publicado (`models/metricas.json`). O notebook traz outra execução, com 74,7% de accuracy e 3 falsos negativos. O relatório deve usar uma só referência; a sugestão é o modelo publicado.

## 3. Requisitos do Projeto 1 e lacunas

| Requisito | Situação | O que fazer |
|---|---|---|
| Codificação dos genes | Falta | Definir um cromossomo por modelo |
| Seleção, cruzamento e mutação | Falta | Implementar em Python |
| Função fitness com métricas do modelo | Falta | Validação cruzada com recall e F1 |
| Comparar otimizado com original | Falta | Tabela, matriz de confusão e intervalo de confiança |
| Pelo menos 3 experimentos com o AG | Falta | Variar população e mutação |
| Monitoramento e logging | Falta | Registrar cada geração e cada predição |
| Documentar arquitetura e decisões | Parcial | Diagrama e registro das decisões |
| Integração com LLM | Falta | Explicar o diagnóstico em linguagem natural |
| Prompt engineering | Falta | Prompts versionados e com regras de segurança |
| Avaliar as interpretações | Falta | Checagem automática e avaliação humana |
| Projeto Python com ambiente virtual | Parcial | Alinhar versões do ambiente local e do Docker |
| Testes automatizados | Falta | `pytest`, também no GitHub Actions |
| Nuvem e IaC | Opcional | Só se sobrar tempo (pontuação extra) |

**Ponto ambíguo:** o item 2 do enunciado se chama "Configurar recursos de escalabilidade automática", mas só lista logging e documentação, e a nuvem é opcional. A sugestão é entregar esses dois itens, avaliar os indivíduos do AG em paralelo e descrever no relatório como a solução escalaria. Vale confirmar com a FIAP.

## 4. Quanto dá para melhorar

Para medir o espaço de melhoria, rodei uma busca aleatória só com os dados de desenvolvimento (455 registros, sem o teste), com validação cruzada de 5 partes repetida 3 vezes. A configuração escolhida é a de maior F1.

| Modelo | Candidatos | F1 padrão | F1 ajustado | Recall padrão | Recall ajustado |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 60 | 0,967 | 0,968 | 0,957 | 0,951 |
| KNN | 60 | 0,949 | 0,959 | 0,916 | 0,935 |
| Random Forest (modelo novo) | 40 | 0,942 | 0,946 | 0,926 | 0,933 |

O que isso mostra:

1. **Otimizar só F1 pode piorar o recall.** Aconteceu com a Regressão Logística. Como falso negativo é o erro mais grave aqui, a fitness precisa valorizar o recall.
2. **O teste é pequeno para provar ganhos.** São 42 casos malignos: um único acerto a mais muda o recall em 2,4 pontos percentuais. O AG pode melhorar na validação cruzada e empatar ou perder no teste.
3. **A quantidade de dados de treino também muda o resultado.** A Regressão Logística original, treinada com 80% dos dados em vez de 60%, passou de 2 para 3 falsos negativos no teste. O modelo original e o otimizado precisam ser treinados com os mesmos dados.

Os valores ajustados são otimistas, porque a mesma validação cruzada escolheu e mediu a configuração. Eles servem para estimar o espaço de melhoria, não como resultado final.

## 5. Proposta para o algoritmo genético

Implementação própria com NumPy. O enunciado pede para "implementar" o AG, e um código próprio deixa claro o domínio dos operadores.

### Genes por modelo

| Modelo | Genes |
|---|---|
| Regressão Logística | `C` (escala log, 0,001 a 100), `penalty` (l1, l2), `class_weight` (nenhum, balanced), limiar de decisão |
| KNN | `n_neighbors` (1 a 31), `weights` (uniform, distance), `p` (1 a 3), limiar de decisão |
| Random Forest (opcional) | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight`, limiar de decisão |

- **Limiar de decisão:** hoje é fixo em 0,5 nos apps. Reduzi-lo troca falsos negativos por falsos positivos, um equilíbrio relevante para o hospital.
- **Random Forest:** não fazia parte da Fase 1. Serve para mostrar o AG em um espaço de busca maior, mas não substitui a comparação com os modelos originais.

### Operadores

- **Seleção:** torneio de 3 indivíduos.
- **Cruzamento:** uniforme, gene a gene, porque os genes são de tipos diferentes.
- **Mutação:** gaussiana para genes numéricos (em escala log para `C`) e sorteio para os categóricos.
- **Elitismo:** os 2 melhores passam direto para a próxima geração.
- **Parada:** número máximo de gerações ou várias gerações sem melhora.
- **Cache:** não reavaliar indivíduos repetidos.

### Fitness

Proposta inicial: `0,5 × recall + 0,5 × F1`, com a média da validação cruzada estratificada e repetida. O recall evita falsos negativos, e o F1 impede a solução trivial de classificar tudo como maligno. Os pesos devem ser fixados e justificados antes de olhar o teste.

### Experimentos

| Experimento | População | Gerações | Taxa de mutação | Pergunta |
|---|---:|---:|---:|---|
| A: base | 20 | 15 | 0,10 | Qual é a referência? |
| B: população maior | 50 | 15 | 0,10 | Mais diversidade ajuda? |
| C: mutação alta | 20 | 15 | 0,30 | Mais exploração evita ótimos locais? |

Rodar cada um com pelo menos 5 sementes e reportar média e desvio. Comparar também com uma busca aleatória com o mesmo número de avaliações: sem isso, não dá para afirmar que o AG foi melhor que sortear configurações.

**Custo:** baixo. Na máquina local, uma validação cruzada de 5 partes levou cerca de 0,02 s na Regressão Logística, 0,06 s no KNN e 0,30 s no Random Forest, com hiperparâmetros padrão.

### Protocolo de avaliação

1. Manter o mesmo conjunto de teste da Fase 1 (114 registros, semente 42).
2. Rodar o AG só nos 455 registros de desenvolvimento.
3. Treinar o original e o otimizado com os mesmos dados.
4. Usar o teste uma única vez, no final, com intervalo de confiança.
5. Registrar como limitação que esse teste já foi visto na Fase 1.

## 6. E a CNN de pneumonia?

É o modelo com o pior problema: classificou como pneumonia **157 dos 234** raios-X normais do teste. Mesmo assim, a sugestão é deixá-la como **extra**:

- **O problema talvez não seja de hiperparâmetros.** No notebook, a accuracy fica perto de 97% na validação e cai para cerca de 75% no teste. Isso sugere diferença entre os dados de treino e de teste. O AG otimizaria a validação, que já é alta.
- **A validação pode estar otimista:** imagens do mesmo paciente podem cair no treino e na validação. O ideal é separar por paciente antes de otimizar.
- **É cara:** o README estima de 10 a 30 minutos por treino em CPU. Um AG com 8 indivíduos e 5 gerações faria até 40 treinos, ou seja, de 7 a 20 horas. Com GPU no Colab o custo cai bastante.

Se houver tempo, a ordem é: separar por paciente, ajustar o limiar de decisão e só então aplicar um AG pequeno em taxa de aprendizado, dropout e número de filtros.

## 7. Proposta para a LLM

**Fluxo:** o modelo classifica, o código calcula as contribuições das características e a LLM só transforma esses dados em texto. A LLM **não faz o diagnóstico**.

- **Entrada:** classe prevista, probabilidade, limiar, principais contribuições e métricas do modelo. Para as contribuições, usar coeficiente × valor padronizado na Regressão Logística e SHAP nos demais modelos.
- **Saída estruturada:** resumo, fatores que mais pesaram, nível de confiança, limitações e aviso de que a decisão é do médico.
- **Regras do prompt:** usar só os dados recebidos, não inventar valores, não sugerir tratamento e não tratar associação como causa.
- **Provedor:** isolar a chamada em um módulo próprio, para poder trocar entre API e modelo local. Chaves só em variável de ambiente.
- **Falhas:** se a LLM não responder, o app continua mostrando a predição e um texto padrão.

**Avaliação da qualidade:**

1. Checagem automática em 20 a 30 casos: os números citados existem na entrada? A classe está correta? O aviso aparece?
2. Notas de 1 a 5 dadas pelo grupo para fidelidade, clareza e utilidade, incluindo casos em que o modelo erra.
3. Comparação de pelo menos duas versões do prompt nos mesmos casos.

## 8. Estrutura sugerida

```text
src/
├── dados.py               # carga e divisão (sai de train.py)
├── train.py               # treina o original e o otimizado
├── avaliacao.py           # métricas e intervalos de confiança
├── genetico/
│   ├── espaco.py          # genes e limites de cada modelo
│   ├── operadores.py      # seleção, cruzamento e mutação
│   ├── fitness.py
│   └── algoritmo.py       # laço de gerações, elitismo e cache
├── llm/
│   ├── cliente.py
│   ├── prompts.py
│   └── avaliacao.py
└── registro.py            # logging estruturado
experimentos/              # configurações e resultados (JSON/CSV)
tests/
fase2_otimizacao.ipynb     # demonstração
docs/arquitetura.md
```

No app de tumores, entram duas abas: **Otimização** (evolução da fitness e comparação original × otimizado) e **Explicação** (texto da LLM junto com as contribuições).

## 9. Cuidados com o que já existe

1. **Imagens Docker da Fase 1:** o workflow publica `latest` a cada push na `master`. Antes de começar, criar a tag Git `fase-1`, publicar as imagens com essa mesma tag e desenvolver em uma branch.
2. **O build treina o modelo.** O AG não deve rodar no build: salvar os melhores hiperparâmetros em `experimentos/` e fazer o `train.py` só lê-los.
3. **`models/` está no `.gitignore`.** Resultados que precisam ser entregues devem ficar em outra pasta.
4. **Versões diferentes:** o ambiente local usa Python 3.9 e scikit-learn 1.6.1; o Docker usa Python 3.11 e scikit-learn 1.5.2. Alinhar antes de gerar os resultados finais.
5. **README desatualizado:** ainda diz que a divisão dos dados e o treino são próximas etapas.

## 10. Plano de trabalho

| Etapa | Entrega | Prioridade |
|---|---|---|
| 0. Preparação | Tag `fase-1`, branch, versões alinhadas, `dados.py` e primeiros testes | Obrigatória |
| 1. Algoritmo genético | Operadores, fitness, logging por geração e testes | Obrigatória |
| 2. Experimentos | A, B e C com várias sementes, busca aleatória e gráficos | Obrigatória |
| 3. Comparação final | Original × otimizado no teste | Obrigatória |
| 4. LLM | Cliente, prompts, explicações e avaliação | Obrigatória |
| 5. App e Docker | Novas abas e imagem atualizada | Recomendada |
| 6. Documentação | README, arquitetura, relatório técnico e notebook | Obrigatória |
| 7. Vídeo | Até 15 minutos, mostrando AG e LLM em execução | Obrigatória |
| 8. Extras | CNN com AG; nuvem com IaC | Opcional |

As etapas 1 e 4 podem ser feitas em paralelo por pessoas diferentes: a LLM pode começar com o modelo atual.

## 11. Decisões do grupo

1. **Projeto 1 ou 2?** Sugestão: Projeto 1.
2. **Mesmo repositório ou um novo?** Sugestão: o mesmo, com a tag `fase-1`.
3. **Qual LLM?** Uma API é mais simples de demonstrar, mas tem custo e exige chave. Um modelo local, com Ollama, roda sem chave, mas pesa mais para quem for avaliar.
4. **Incluir Random Forest?** Sugestão: sim, como complemento.
5. **CNN ou nuvem como extra?** Sugestão: decidir só depois da etapa 4.
6. **Qual é o prazo?** O enunciado não informa a data, e ela define se há espaço para extras.
