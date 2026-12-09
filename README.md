# CLARIS: Case-based Latent Analytics for Reliable Inference Synthesis

[![Branch](https://img.shields.io/badge/branch-Behavorial-purple.svg)](https://github.com/VitcSS/CLARIS/tree/Behavorial)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Architecture](https://img.shields.io/badge/Architecture-Neurosymbolic%20XAI%20%26%20MLOps-green.svg)](#visao-geral-e-pilares-metodologicos)

O **CLARIS** é um framework neurosimbólico agnóstico projetado para fornecer **explicabilidade local auditável orientada a contratos**, **recurso contrafactual estável** e **vigilância geométrica contínua em MLOps** (*Concept Drift*, predição seletiva de zonas de erro e diagnóstico estrutural de causas raiz) para modelos de Machine Learning de caixa-preta em domínios regulados.

---

## Visão Geral e Pilares Metodológicos

A branch **`Behavorial`** consolida o núcleo compartilhado da biblioteca (`claris/`) e organiza os pipelines experimentais, notebooks e artefatos de publicação em duas frentes independentes:

1. **Paper 1 — Contratos XAI, Recurso Contrafactual e Grounding (`paper1_xai_contracts`):**
   * Projeta inferências no espaço latente de atribuições SHAP ($\mathcal{S}_{\text{conf}}$) indexado via grafos **FAISS HNSW** em tempo sub-milissegundo ($< 0.28\text{ ms}$).
   * Recupera grupos homogêneos de **Âncoras** e centróides ponderados pela margem de decisão de **Contrafactuais** ($N=5$), extraindo deltas determinísticos vinculados a contratos tipados **Pydantic** (`AnalyticsContract`).
   * Blinda a síntese em linguagem natural (`LLMAdapter`) com ancoragem literal de tokens, temperatura próxima de zero e auditoria pós-geração contra alucinações numéricas e mutações adversariais.

2. **Paper 2 — Vigilância Geométrica em MLOps e Diagnóstico de Zonas de Falha (`paper2_mlops_error_zones`):**
   * Indexa o conjunto de validação completo ($\mathcal{D}_{\text{val}}$) anotado com desfechos reais (`TP`, `TN`, `FP`, `FN`) e atributos de subgrupo sobre vetores SHAP escalonados (`SafeShapScaler`).
   * **Monitoramento Dual-Metric de Drift:** Desacopla dispersão de entrada (*Covariate Shift* via distância Euclidiana $\bar{d}_E$) de rupturas na lógica de decisão (*Concept Drift* via queda na similaridade de cosseno $\overline{\cos\theta}$), detectando inversões puras de $P(Y \mid X)$ invisíveis a testes estatísticos brutos (`KS-Test` e `MMD`).
   * **Predição Seletiva e Auditoria Causal (`ErrorZoneAuditor`):** Calcula o score híbrido topológico $S_{\text{risk}}$ para mitigar erros sob cobertura controlada e diagnostica hierarquicamente a causa raiz de bolsões de falha (`DATA_SPARSITY`, `SUBGROUP_BIAS` ou `LABEL_OVERLAP_NOISE`).

---

## Estrutura do Repositório (Branch `Behavorial`)

```text
CLARIS/
├── claris/                                # Núcleo compartilhado do framework
│   ├── __init__.py
│   ├── xai/
│   │   └── explainer.py                   # ModelExplainer (extração SHAP agnóstica)
│   ├── cbr/
│   │   ├── vector_db.py                   # Índice vetorial FAISS HNSW (busca k-NN)
│   │   └── populate_db.py                 # Indexação de S_conf com metadados (TP/TN/FP/FN)
│   ├── analytics/
│   │   ├── contracts.py                   # Esquemas Pydantic (AnalyticsContract, ErrorZoneReport)
│   │   ├── extractor.py                   # DeltaExtractor (âncoras, contrafactuais e deltas)
│   │   └── error_zones.py                 # ErrorZoneAuditor (diagnóstico causal hierárquico)
│   ├── nlg/
│   │   ├── templates.py                   # System Prompts e dossiês de domínio
│   │   └── llm_adapter.py                 # Adaptador multi-provedor (Ollama, Gemini, OpenAI)
│   └── mlops/
│       └── drift_monitor.py               # DriftMonitor (Euclidiana vs. Cosseno)
│
├── benchmarks/                            # Pipelines automatizados de reprodutibilidade
│   ├── common/
│   │   ├── data_loaders.py                # Ingestão e splits estratificados/temporais (7 bases)
│   │   ├── model_factory.py               # Treino e calibração padronizada
│   │   └── plot_styles.py                 # Estilização científica e exportação 300 DPI
│   ├── paper1_xai_contracts/
│   │   ├── run_paper1.py                  # Latência, pureza, contrafactuais e auditoria LLM
│   │   └── export_paper1.py               # Exportação de tabelas .tex do Artigo 1
│   └── paper2_mlops_error_zones/
│       ├── run_paper2.py                  # Drift vs. MMD/KS, Risk-Coverage, ablação e causas raiz
│       └── export_paper2.py               # Exportação de tabelas .tex do Artigo 2
│
├── experiments/                           # Notebooks exploratórios divididos por artigo
│   ├── paper1_xai_contracts/              # 01_heloc, 02_heart, 03_adult, 04_german
│   └── paper2_mlops_error_zones/          # 01_drift_benchmarks, 02_error_zones, 03_root_cause
│
├── artifacts/                             # Saídas geradas (figuras, tabelas .tex e JSONs)
│   ├── paper1_xai_contracts/
│   │   ├── figures/
│   │   ├── tables/
│   │   └── raw_metrics/
│   └── paper2_mlops_error_zones/
│       ├── figures/
│       ├── tables/
│       └── raw_metrics/
│
├── tests/                                 # Suíte de testes unitários (pytest)
│   ├── test_hallucination.py
│   ├── test_error_zones.py
│   └── test_drift_monitor.py
│
├── Makefile                               # Atalhos de execução (make paper1, make paper2, make all)
├── requirements.txt
├── setup.py
└── README.md
```

---

## Instalação e Configuração

### 1. Clonar a Branch `Behavorial` e Preparar o Ambiente

```bash
git clone -b Behavorial https://github.com/VitcSS/CLARIS.git
cd CLARIS

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 2. Configurar Provedor de LLM (Local via Ollama ou API)

O `LLMAdapter` suporta inferência local gratuita via **Ollama** (recomendado para execução reprodutível offline) ou APIs em nuvem via **LiteLLM**:

* **Opção A — Execução Local (Ollama / Apple Silicon / Linux):**
  ```bash
  ollama pull qwen2.5:3b
  export OLLAMA_KEEP_ALIVE="30m"
  ```
* **Opção B — API Externa (Gemini / OpenAI):**
  ```bash
  export GEMINI_API_KEY="sua-chave-aqui"
  ```

---

## Execução dos Pipelines (`Makefile`)

Todos os experimentos, métricas brutas (`raw_metrics/*.json`), tabelas LaTeX (`tables/*.tex`) e figuras vetoriais (`figures/`) podem ser reproduzidos com comandos únicos:

```bash
# Executar pipeline completo do Paper 1 (XAI Contracts, Latência, Pureza & Auditoria LLM)
make paper1

# Executar pipeline completo do Paper 2 (Concept Drift, Risk-Coverage & Diagnóstico Causal)
make paper2

# Executar todos os benchmarks e testes unitários
make all
```

---

## Resumo dos Resultados Experimentais

### Paper 1 — Contratos XAI, Pureza Topológica e Latência Local
Avaliado nos benchmarks **HELOC**, **Heart Disease**, **Adult Census** e **German Credit**:

| Benchmark | Latência Local Total | Pureza Bruta ($X$) | Pureza SHAP ($\mathcal{S}_{\text{conf}}$) | Ganho de Pureza | Validade Contrafactual ($N=5$) | Determinismo Schema |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HELOC** | `0.221 ms` | `67.75%` | **`75.51%`** | **+7.76 p.p.** | `100.0%` | `100.0%` |
| **Heart Disease** | `0.272 ms` | `77.00%` | **`80.25%`** | **+3.25 p.p.** | `100.0%` | `100.0%` |
| **Adult Census** | `0.268 ms` | `69.25%` | **`80.63%`** | **+11.38 p.p.** | `100.0%` | `100.0%` |
| **German Credit** | `0.214 ms` | `65.38%` | **`71.80%`** | **+6.42 p.p.** | `100.0%` | `100.0%` |

### Paper 2 — Vigilância MLOps, Concept Drift e Diagnóstico Causal
Avaliado em **HELOC**, **Adult Census**, **Electricity (Elec2)**, **Bank Marketing** e **Covertype**:
* **Detecção de *Pure Concept Drift* ($P(Y \mid X)$ invertido com $P(X)$ estacionário):** Enquanto baselines brutos permanecem invariantes (ex.: $\text{MMD}^2 = 0.0053$ no HELOC e $0.0087$ no Adult), a similaridade de cosseno do CLARIS detecta quedas estruturais severas ($\Delta \overline{\cos\theta} = -0.3658$ no HELOC, $-0.3411$ no Covertype e $-0.3177$ no Electricity).
* **Predição Seletiva (`Risk@80%`):** Supera `Raw Space k-NN` em AUROC em todos os 5 benchmarks e reduz o erro residual sob cobertura de 80% abaixo de `Max Softmax` e `Predictive Entropy` no **Electricity** (`30.94%` vs. `35.00%`) e no **Covertype** (`15.00%` vs. `15.31%`).
* **Diagnóstico Causal Unificado (`ErrorZoneAuditor`):** Atinge **82.35% de acurácia diagnóstica** sob calibração global única (P75), separando `DATA_SPARSITY` (95.8% de recall), `SUBGROUP_BIAS` (100% de precisão) e `LABEL_OVERLAP_NOISE`.

---

## Testes Automatizados

Execute a suíte de validação unitária e de integridade com `pytest`:

```bash
pytest tests/
```

---

## Licença e Autoria

Desenvolvido por **Vivian Corrêa Silva** — Departamento de Ciência da Computação (DCC), Universidade Federal de Minas Gerais (UFMG). Distribuído sob a licença MIT.