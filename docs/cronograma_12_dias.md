# Cronograma de Trabalho (12 Dias) e To-Do — Tech Challenge Fase 2

**Projeto:** Projeto 1 — Otimização de Modelos de Diagnóstico (Algoritmos Genéticos + LLM OpenAI + Deploy Gratuito em Nuvem)  
**Branch de trabalho:** `davi/fase-02`  
**Grupo (5 integrantes):**
- **Davi de Aquino Barbosa** (RM375716)
- **Douglas Martins de Medeiros Costa** (RM377136)
- **Everton de Souza** (RM377988)
- **Elton dos Santos** (RM376425)
- **Luiz Ricardo Marquesete de Barros** (RM376994)

---

## Sugestão de Divisão de Frentes (5 Integrantes)

> Os papéis abaixo são uma sugestão equilibrada — o grupo pode ajustar os nomes conforme a disponibilidade de cada integrante.

| Frente | Responsável Sugerido | Escopo Principal |
|---|---|---|
| **Frente A — Coordenação, Baseline & Integração Git** | Davi de Aquino Barbosa | Setup da branch, baseline Fase 1, revisão de PRs, consolidação final e vídeo |
| **Frente B — Algoritmos Genéticos & Experimentos** | Douglas Martins de Medeiros Costa | Codificação genética, operadores, função fitness, 3+ experimentos e gráficos |
| **Frente C — LLM (OpenAI) & Prompt Engineering** | Everton de Souza | Integração OpenAI (`gpt-4o-mini`), engenharia de prompts clínicos e rubrica de avaliação |
| **Frente D — Interface, Testes, Logging & Nuvem (IaC)** | Elton dos Santos | App Streamlit, logging JSONL, suíte `pytest`, Docker e deploy gratuito no Render (`render.yaml`) |
| **Frente E — Relatório Técnico (ABNT) & Roteiro/Vídeo** | Luiz Ricardo Marquesete de Barros | Redação/revisão do relatório Word (`.docx`/`.pdf`), diagramas de arquitetura e roteiro do vídeo |

---

## Cronograma Dia a Dia (12 Dias)

### Fase 1 do Cronograma — Fundação e Baseline (Dias 1 e 2)

#### Dia 1 — Alinhamento, Setup e Reprodução do Baseline
- [x] Definir escolha oficial do **Projeto 1** e decisões técnicas (OpenAI, Regressão Logística + KNN, Streamlit, Render Free Tier). *(Grupo — Davi)*
- [x] Criar branch limpa `davi/fase-02`, importar `data/data.csv` da Fase 1 e configurar `.venv`, `requirements.txt` e `.env.example`. *(Davi)*
- [x] Reproduzir fielmente o split 60/20/20 (`random_state=42`) e os modelos baseline da Fase 1 em `src/baseline/`. *(Davi / Douglas)*
- [ ] Alinhar com os 5 integrantes a divisão das frentes e validar a chave `OPENAI_API_KEY` do grupo para testes reais. *(Grupo)*

#### Dia 2 — Arquitetura, Logging e Desenho do Espaço de Busca
- [x] Definir arquitetura do sistema e diagrama de fluxo (dados → AG → modelos otimizados → LLM → Streamlit → Cloud). *(Elton / Luiz)*
- [x] Implementar módulo de logging estruturado em JSONL (`src/monitoring/logger.py`) para experimentos, inferências e chamadas LLM. *(Elton)*
- [x] Definir espaço de busca dos genes (`C`, `penalty`, `solver`, `class_weight`, `tol`, `threshold` para Regressão Logística; `n_neighbors`, `weights`, `metric`, `p`, `leaf_size`, `threshold` para KNN). *(Douglas)*

---

### Fase 2 do Cronograma — Algoritmo Genético e Experimentos (Dias 3 a 5)

#### Dia 3 — Motor do Algoritmo Genético
- [x] Implementar codificação de cromossomos (`src/genetic/search_space.py`). *(Douglas)*
- [x] Implementar operadores genéticos: seleção (Torneio e Roleta), crossover uniforme, mutação controlada e elitismo (`src/genetic/engine.py`). *(Douglas)*
- [x] Implementar função fitness clínica ponderada (`0.50*Recall + 0.35*F1 + 0.15*Accuracy`) avaliada apenas na validação. *(Douglas)*

#### Dia 4 — Execução dos 3 Experimentos e Análise Comparativa
- [x] Executar os 3 experimentos (`exp1_conservador`, `exp2_balanceado`, `exp3_exploratorio`) para Regressão Logística e KNN (`src/genetic/experiments.py`). *(Douglas)*
- [x] Gerar gráficos de convergência e comparativo Original vs. Otimizado (`results/plots/`). *(Douglas)*
- [ ] Revisar em grupo os resultados dos 3 experimentos e validar se vale testar uma 4ª configuração (ex.: mutação adaptativa ou seleção de features). *(Douglas / Davi)*

#### Dia 5 — Testes Automatizados do Baseline e do AG
- [x] Implementar testes unitários para carregamento de dados, ausência de vazamento, operadores genéticos e convergência (`tests/test_baseline.py`, `tests/test_genetic.py`). *(Elton / Douglas)*
- [ ] Validar reprodutibilidade executando `pytest` em mais de uma máquina do grupo. *(Grupo)*

---

### Fase 3 do Cronograma — Integração OpenAI e Qualidade Clínica (Dias 6 e 7)

#### Dia 6 — Prompt Engineering e Integração OpenAI
- [x] Implementar extração das Top 5 características celulares discrepantes (z-score) e templates de prompt clínico (`src/llm/prompts.py`). *(Everton)*
- [x] Integrar cliente OpenAI (`gpt-4o-mini`) com suporte a notas clínicas (preparação Módulo 3), logging de tokens/latência e fallback seguro (`src/llm/interpreter.py`). *(Everton)*
- [ ] Executar testes reais com a chave `OPENAI_API_KEY` do grupo em casos VP, VN, FP e FN e ajustar o prompt se necessário. *(Everton)*

#### Dia 7 — Avaliação da Qualidade das Interpretações + Testes LLM
- [x] Implementar rubrica objetiva de avaliação (0 a 100 pts: estrutura, fidelidade numérica, menção a features e segurança clínica) em `src/llm/evaluator.py`. *(Everton)*
- [x] Implementar testes automatizados com cliente OpenAI mockado e validação de logging (`tests/test_llm_and_monitoring.py`). *(Elton / Everton)*
- [ ] Rodar `python -m src.llm.evaluator` com a chave OpenAI real ativa para registrar em `results/llm_evaluation.json` respostas reais do `gpt-4o-mini` para o relatório. *(Everton)*

---

### Fase 4 do Cronograma — Interface, Docker e Deploy em Nuvem (Dias 8 e 9)

#### Dia 8 — Interface Streamlit e Containerização Docker
- [x] Construir interface simples em Streamlit (`app/app.py`) com 4 abas: Diagnóstico & LLM, Experimentos AG, Qualidade LLM e Monitoramento & Logs. *(Elton)*
- [x] Criar `Dockerfile` e `docker-compose.yml` com build reproduzível. *(Elton)*
- [ ] Testar a aplicação localmente via `streamlit run app/app.py` e via `docker compose up --build`, capturando prints das telas para o relatório. *(Elton / Davi)*

#### Dia 9 — Deploy Gratuito em Nuvem (Render + IaC)
- [x] Criar arquivo de Infraestrutura como Código (`render.yaml` — Render Blueprint Free Tier). *(Elton)*
- [ ] Fazer push da branch `davi/fase-02` (ou merge para branch de entrega) no GitHub. *(Davi)*
- [ ] Provisionar o serviço gratuitamente no Render via Blueprint (`render.yaml`), configurar `OPENAI_API_KEY` nas variáveis de ambiente e validar a URL pública no ar. *(Elton / Davi)*

---

### Fase 5 do Cronograma — Relatório Técnico, Vídeo e Entrega Final (Dias 10 a 12)

#### Dia 10 — Consolidação do Relatório Técnico (Word ABNT)
- [x] Estruturar versão inicial do relatório entregável em Word (`docs/Relatorio_Tecnico_Tech_Challenge_Fase2_v1.docx`) no padrão ABNT da Fase 1. *(Luiz / Davi)*
- [ ] Inserir resultados reais da avaliação com OpenAI ativa, prints da interface Streamlit e link da aplicação publicada no Render. *(Luiz / Everton / Elton)*
- [ ] Revisar ortografia, formatação ABNT, sumário atualizado no Word e exportar versão final em `.pdf`. *(Luiz)*

#### Dia 11 — Roteiro e Gravação do Vídeo de Demonstração (até 15 min)
- [ ] Escrever roteiro objetivo de até 15 minutos cobrindo os 4 itens obrigatórios do edital:
  1. Sistema em execução (local/nuvem no Render);
  2. Explicação dos componentes e arquitetura;
  3. Resultados dos 3 experimentos do Algoritmo Genético (Original vs. Otimizado);
  4. Demonstração ao vivo da integração com a OpenAI (explicação clínica + avaliação). *(Luiz / Davi)*
- [ ] Gravar, editar e subir o vídeo no YouTube ou Vimeo (público ou não listado). *(Grupo)*

#### Dia 12 — Checklist Final e Submissão na Plataforma FIAP
- [ ] Atualizar links finais no `README.md` e no Quadro 1 do relatório técnico (repositório Git, URL do Render e link do vídeo). *(Davi / Luiz)*
- [ ] Executar verificação final: `pytest` (100% verde), link do vídeo acessível em aba anônima, repositório público/acessível, relatório `.pdf` e `.docx` revisados. *(Grupo)*
- [ ] Realizar a entrega oficial na plataforma da FIAP antes do prazo. *(Davi)*
