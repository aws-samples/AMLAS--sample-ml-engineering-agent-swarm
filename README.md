# Agentic ML Engineering

[![Python 3.11+](https://img.shields.io/badge/python-3.11--3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT-0](https://img.shields.io/badge/license-MIT--0-green.svg)](LICENSE)
[![Architecture](https://img.shields.io/badge/architecture-ports_%26_adapters-informational.svg)](#️-architecture--the-two-planes--the-seam)
[![CI](https://github.com/aws-samples/AMLAS--sample-ml-engineering-agent-swarm/actions/workflows/public-release.yml/badge.svg)](https://github.com/aws-samples/AMLAS--sample-ml-engineering-agent-swarm/actions/workflows/public-release.yml)
[![AWS](https://img.shields.io/badge/platform-AWS-FF9900.svg)](#️-backend-selection--live-aws-setup)
[![Strands Agents](https://img.shields.io/badge/agents-Strands_Agents-6F42C1.svg)](https://github.com/strands-agents/sdk-python)

**Agentic automation from hypothesis to spec driven ML engineering.**

You run this sample application locally or deploy it into your own AWS account. It uses AWS services under your configuration and permissions.

**A terminal-native, conversational agent for the AWS ML lifecycle.** You describe intent in plain language (*"clean and impute this dataset, train a baseline, and tell me if it beats RMSE 12"*); a control-plane chat agent turns that into transparent, streamed tool calls that kick off opinionated agentic flows spanning the full ML lifecycle — research → business framing → data collection → data-quality/ETL → feature engineering → train → HPO/AutoML → evaluate (deterministic Arbiter) → deploy → monitor → closed-loop retrain. Heavy managed compute runs in your AWS account (SageMaker, Glue, Bedrock) behind pluggable **ports** and spins down when done; the surface owns the conversation, the flows, the accept/reject decision, the steering dial, the medallion opinion, and the end-to-end traceability.

> **Disclaimer.** This is sample/reference software. The managed-AWS backends provision real
> AWS resources (SageMaker jobs, endpoints, Glue jobs, S3, Bedrock calls) that **incur cost**.
> **Offline mode is intentionally limited**: it requires no AWS credentials or spend and provides
> an opinionated local subset focused on **(1)** dataset exploration and data-quality profiling,
> **(2)** missingness diagnosis and imputation, **(3)** synthetic-data generation and validation,
> **(4)** local training/tuning with deterministic Arbiter evaluation, and **(5)** local experiment
> tracking and model serving. Managed data collection, SageMaker/Glue/Bedrock backends, production
> deployment, and AWS monitoring require live AWS mode. Review the
> [cost & approval guardrails](#️-backend-selection--live-aws-setup) before enabling it.
>
> **This is sample code, for informational and educational purposes only — not for production
> usage. You should work with your security and legal teams to meet your organizational security,
> regulatory, and compliance requirements before deployment.** You are responsible for
> securing your own AWS account, credentials, IAM scoping, network egress, and budget caps. Review
> the [Security](#-security) section
> before enabling any live (billable) leg.

---

## Table of Contents

- [Agentic ML Engineering](#agentic-ml-engineering)
  - [Table of Contents](#table-of-contents)
  - [🎯 What this is](#-what-this-is)
  - [🏗️ Architecture — the two planes + the seam](#️-architecture--the-two-planes--the-seam)
  - [🧩 Feature \& capability catalog](#-feature--capability-catalog)
    - [The 25 backend ports](#the-25-backend-ports)
    - [The 21 opinionated flows](#the-21-opinionated-flows)
    - [The 7 Leads + the swarm](#the-7-leads--the-swarm)
    - [Data-quality / imputation / synthetic-data engine](#data-quality--imputation--synthetic-data-engine)
  - [🚀 Quickstart](#-quickstart)
  - [⚙️ Configuration](#️-configuration)
    - [`.agenticml.yaml` — project memory](#agenticmlyaml--project-memory)
    - [`.env` layers — credentials \& selectors](#env-layers--credentials--selectors)
    - [The SSM `/amlas` config model](#the-ssm-amlas-config-model)
  - [📖 Usage / user guide](#-usage--user-guide)
    - [1. Interactive chat / TUI](#1-interactive-chat--tui)
    - [2. CLI (`amlas`)](#2-cli-amlas)
    - [3. Headless mode + Plan Mode + session resume (`capability`)](#3-headless-mode--plan-mode--session-resume-capability)
    - [4. Python API](#4-python-api)
    - [Spec file format](#spec-file-format)
    - [With the guardrail on](#with-the-guardrail-on)
    - [Held runs and evaluation timeouts](#held-runs-and-evaluation-timeouts)
  - [☁️ Backend selection \& live-AWS setup](#️-backend-selection--live-aws-setup)
  - [🚀 Deploy the AWS infrastructure (one-click)](#-deploy-the-aws-infrastructure-one-click)
    - [Installation prerequisites and host preparation](#installation-prerequisites-and-host-preparation)
    - [Setup configuration](#setup-configuration)
    - [Optional research access](#optional-research-access)
    - [What gets deployed](#what-gets-deployed)
    - [Verify the deploy](#verify-the-deploy)
    - [Developer verification](#developer-verification)
    - [Teardown](#teardown)
    - [Profiles (headless vs SSO)](#profiles-headless-vs-sso)
  - [📁 Project layout](#-project-layout)
  - [🔐 Security](#-security)
  - [📄 License \& attribution](#-license--attribution)

---

## 🎯 What this is

This repository is a **user-deployed sample application providing a modular agentic abstraction surface over AWS SageMaker, Glue, Data Wrangler, Bedrock, and related ML services**, spanning the full 13-stage ML lifecycle (stages 0–12). The defining design decision: **the surface owns the *conversation*, the *opinion*, and the *decision*; your AWS services provide the *compute*, the *storage*, and the *algorithms*** — orchestrated behind pluggable backend ports so the *same flow* can target SageMaker today, a third party tomorrow, or Bedrock next week **without changing the flow**.

**Key properties**

- **Chat is the primary surface** — a terminal-native conversational REPL. The TUI, CLI, headless print-mode, and Python API are secondary renderers of the *same* capabilities (one capability, all surfaces).
- **Safe-by-default** — expensive/irreversible AWS actions (launch a training job, deploy an endpoint, delete a resource) are gated behind an explicit approval/permission model with a read-only **Plan Mode** preview + cost/impact estimate; cheap reads auto-approve.
- **Backend-portable** — a Bedrock-style ports-and-adapters seam: **25 Protocol ports**, each with a SageMaker (default) and a local (offline) adapter, plus a proven **Bedrock** alternative for Training & Deployment. Selected via `*_BACKEND` env selectors, resolved by `BackendRegistry.resolve(...)`.
- **Deterministic hand on the decision** — the no-LLM Arbiter makes the reproducible accept/reject call; it is **never delegated** to an LLM or managed service for predictive tasks.

**Verified headline counts** (every count below is asserted against source code, not a plan target):

| Construct | Count | Source of truth |
|---|---:|---|
| Backend ports (`ALL_PORTS`) | **25** | [`backends/ports.py`](src/amlas/backends/ports.py#L572) |
| Registered flows (`FLOWS`) | **21** | [`flows/__init__.py`](src/amlas/flows/__init__.py#L46) |
| Lead agents | **7** | [`leads/`](src/amlas/leads) |
| Control-plane modules | **11** | [`control_plane/`](src/amlas/control_plane) |
| CLI command groups | **10** | [`cli/main.py`](src/amlas/cli/main.py#L37) |
| Surfaces | **4** (Chat · TUI · CLI · Python-API) | [`surfaces`](#-usage--user-guide) |
| Lifecycle stages | **13** (0–12) | [`flows/`](src/amlas/flows) |

---

## 🏗️ Architecture — the two planes + the seam

![Agentic ML Engineering AWS reference architecture: client, agent control plane, ML and data plane, configuration, security, and observability.](architecture.svg)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  SURFACES  (thin renderers of ONE capability set)                              │
│  Chat REPL (primary) · TUI (9 panes) · CLI (amlas) · headless · Python API     │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                 │  natural language / params
┌───────────────────────────────▼──────────────────────────────────────────────┐
│  CONTROL PLANE  (NL → tool calls; "this plane IS the product")                 │
│  chat engine · approval/permission gates · Plan Mode · project memory          │
│  (.agenticml.yaml) · custom slash commands · hooks-as-guardrails · MCP bridge  │
│  · capability funnel (invoke_capability) · headless/session-resume · cost gov  │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                 │  dispatch a flow_id (gated if spend/irreversible)
┌───────────────────────────────▼──────────────────────────────────────────────┐
│  ORCHESTRATION PLANE  (the 21 opinionated flows)                               │
│  7 Leads composing the subagent swarm · the DETERMINISTIC ARBITER (never       │
│  delegated) · the retreat loop · the closed-loop retrain                       │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                 │  flows call PORTS, never boto3 directly
┌───────────────────────────────▼──────────────────────────────────────────────┐
│  THE SEAM  —  25 ports + BackendRegistry.resolve(port, steering, scale, budget)│
│  precedence: hard-pin  >  explicit *_BACKEND env  >  auto (offline→local)      │
└───────────────────────────────┬──────────────────────────────────────────────┘
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
┌───────────────┐      ┌──────────────────┐      ┌────────────────────────┐
│ AWS (default) │      │ LOCAL (offline)  │      │ BEDROCK / 3rd-party     │
│ SageMaker/Glue│      │ sklearn/pandas/  │      │ alt adapters (proven    │
│ /Bedrock/CW   │      │ DuckDB/SHAP/...   │      │ portability)            │
└───────────────┘      └──────────────────┘      └────────────────────────┘
```

- **Control plane** — turns NL into intent and routes it to a single tool call or an orchestration-plane flow; hosts the conversation, slash commands, approval gates, Plan Mode, project memory, and the [`capability`](src/amlas/control_plane/capability.py) funnel. **This plane is the product.**
- **Orchestration plane** — executes the opinionated multi-step flows: the 7 Leads composing the subagent swarm, the deterministic Arbiter, and the retreat loop. Flows call **ports**, not boto3.
- **The seam** — [`BackendRegistry`](src/amlas/backends/registry.py#L153) binds each port to a concrete adapter at runtime with strict, traced precedence: **(1)** a hard steering pin wins; **(2)** an explicit `*_BACKEND` env selector is honored (bind-or-fail); **(3)** otherwise `auto` chooses — with `AMLAS_OFFLINE`/`AMLAS_BACKENDS_OFFLINE` it resolves to the **local** adapter, while normal operation leans to the AWS adapter. Every resolution records `port → adapter → reason` for the traceability ledger.

The **closed loop**: [`monitor_flow`](src/amlas/flows/__init__.py#L202) detects drift → emits a retrain-trigger decision → the Monitoring Lead routes it into [`improve_retrain_flow`](src/amlas/flows/__init__.py#L216), which **re-enters the unified exploration retreat loop** (not a parallel path) with the Arbiter as the non-delegated gate, then re-gates readiness and redeploys — or retires the model.

---

## 🧩 Feature & capability catalog

### The 25 backend ports

The ports are domain-typed `typing.Protocol` interfaces ([`backends/ports.py`](src/amlas/backends/ports.py#L1)); an adapter "is a" port by implementing its methods (structural typing, no inheritance). They are also the **MCP-style pluggable seam**. Each row below is verified against [`ALL_PORTS`](src/amlas/backends/ports.py#L572) and the adapters' `register_adapter(...)` calls.

**Group 1 — ML-compute (4)**

| Port | `*_BACKEND` selector | Adapters (default ✦ / local ◦ / alt) |
|---|---|---|
| `TrainingBackend` | `TRAINING_BACKEND` | `sagemaker` ✦ · `local` ◦ · `bedrock` (BedrockFineTune) |
| `TuningBackend` | `TUNING_BACKEND` | `sagemaker` ✦ (AMT) · `optuna` ◦ |
| `AutoMLBackend` | `AUTOML_BACKEND` | `autopilot` ✦ · `local` ◦ (sweep) |
| `ModelHubBackend` | `MODELHUB_BACKEND` | `jumpstart` ✦ · `local` ◦ · `bedrock` |

**Group 2 — data / feature (7)**

| Port | `*_BACKEND` selector | Adapters (default ✦ / local ◦ / alt) |
|---|---|---|
| `ETLBackend` | `ETL_BACKEND` | `processing` ✦ · `inprocess` ◦ (pandas) · `glue` |
| `DataQualityBackend` | `DQ_BACKEND` | `databrew` ✦ · `inprocess` ◦ (6-dim) · `glue_dq` |
| `FeatureStoreBackend` | `FEATURE_STORE_BACKEND` | `sagemaker` ✦ · `goldtable` ◦ |
| `LakeBackend` | `LAKE_BACKEND` | `s3medallion` ✦ · `localfs` ◦ |
| `QueryBackend` | `QUERY_BACKEND` | `athena` ✦ · `duckdb` ◦ |
| `LabelingBackend` | `LABELING_BACKEND` | `groundtruth` ✦ · `stub` ◦ |
| `RetrievalBackend` | `RETRIEVAL_BACKEND` | `bedrock_kb` ✦ · `local` ◦ (TF-IDF) · `opensearch` |

**Group 3 — deploy / serve / eval (3)**

| Port | `*_BACKEND` selector | Adapters (default ✦ / local ◦ / alt) |
|---|---|---|
| `DeploymentBackend` | `DEPLOYMENT_BACKEND` | `sagemaker` ✦ · `local` ◦ (LocalServe) · `bedrock` (hosted) |
| `ExplainabilityBackend` | `EXPLAINABILITY_BACKEND` | `clarify` ✦ · `inprocess_shap` ◦ |
| `EvaluationBackend` | `EVALUATION_BACKEND` | `arbiter` ✦ / `local` ◦ — **both are the DeterministicArbiter** (never delegated) |

**Group 4 — MLOps / governance / orchestration + Guardrail (7)**

| Port | `*_BACKEND` selector | Adapters (default ✦ / local ◦ / alt) |
|---|---|---|
| `ModelRegistryBackend` | `MODEL_REGISTRY_BACKEND` | `sagemaker` ✦ · `jsonfile` ◦ |
| `MonitoringBackend` | `MONITORING_BACKEND` | `sagemaker` ✦ (Model Monitor) · `otel` ◦ |
| `ExperimentTrackingBackend` | `EXPERIMENT_TRACKING_BACKEND` | `local` ✦◦ (leaderboard) |
| `PipelineBackend` | `PIPELINE_BACKEND` | `sagemaker` ✦ (Pipelines) · `local` ◦ |
| `OrchestrationBackend` | `ORCHESTRATION_BACKEND` | `local_driver` ✦◦ (retreat loop) · `sagemaker_pipeline` (graduation) |
| `GovernanceBackend` | `GOVERNANCE_BACKEND` | `sagemaker` ✦ · `local` ◦ |
| `GuardrailBackend` | `GUARDRAIL_BACKEND` | `bedrock` ✦ (Guardrails) · `inprocess` ◦ |

**Group 5 — agent-runtime (4, mostly pre-existing seams)**

| Port | `*_BACKEND` selector | Notes |
|---|---|---|
| `ModelBackend` | `MODEL_BACKEND` | the Strands LLM-provider seam (Bedrock/OpenAI/custom); no `@tool` surface |
| `MemoryBackend` | `MEMORY_BACKEND` | `local` ✦◦ (carry-over) · `agentcore` (managed Memory) |
| `SandboxBackend` | `SANDBOX_BACKEND` | AgentCore Code Interpreter (stateful) |
| `RuntimeBackend` | `RUNTIME_BACKEND` | AgentCore Runtime invoke (in-process locally) |

> A 26th selector, `COST_ADVISOR_BACKEND` (the `CostAdvisorBackend` cost-governance **facet**), is resolved through the same registry but is intentionally **not** in `ALL_PORTS` — it is a control-plane facet ([`cost_governance.py`](src/amlas/control_plane/cost_governance.py)), not one of the 25 formal ports.

### The 21 opinionated flows

A flow is an *invariant, opinionated, multi-step ML sequence* the control plane dispatches; the module that swaps is the adapter beneath the port. Each flow is a [`Flow`](src/amlas/flows/__init__.py#L22) descriptor carrying spend/irreversibility metadata that Plan Mode + the approval gate read. List them at runtime with `list_flows()` / the `/flows` chat command / `./bin/amlas capability list`. Every `flow_id` below is verified against the [`register_flow(...)`](src/amlas/flows/__init__.py#L67) calls.

| `flow_id` | Lifecycle stage | Port | Gate | One-line purpose |
|---|---|---|---|---|
| `exploration_loop` | loop driver | Orchestration | spend | End-to-end R→D1→D2→Arbiter retreat loop (the unified driver) |
| `ml_pipeline` | loop driver | Orchestration | spend | Deterministic no-LLM pipeline (research→plan→train→evaluate→decide) |
| `plan_approve_execute` | cross-cutting | GuardrailHooks | — | Preview plan → approval gate → execute (the safe-by-default wrapper) |
| `project_init_flow` | cross-cutting | ControlPlane | — | `/init`: scan repo+data → draft `.agenticml.yaml` project memory |
| `custom_command_flow` | cross-cutting | ControlPlane | — | Author/load a markdown custom command → expand to its flow/tool sequence |
| `devops_git_flow` | cross-cutting | VCS | spend·irrev | `commit_artifact` → `open_pr`: commit ML artifacts then push + open a PR (approval-gated) |
| `data_quality_flow` | 4–5 Pre-process | DataQuality | — | Profile → recommend DQ rules → evaluate → gate/report |
| `imputation_flow` | 4–5 Pre-process | DataQuality | spend | Diagnose missingness → recommend → apply (swappable module) → validate |
| `feature_engineering_flow` | 6 Features | FeatureStore | — | Propose → build/select → CAAFE validate → ingest → PIT dataset (no-leakage) |
| `baseline_train_flow` | 8 Train | Training | spend | Train baseline → Arbiter grade (non-delegated) → log → register (approval-gated) |
| `hpo_flow` | 8 Tune | Tuning | spend | Search space → run HPO (Optuna/AMT) → eval best → log → compare (approval-gated) |
| `evaluation_flow` | 8 Eval | Evaluation | — | Offline metrics + Arbiter verdict + model-comparison table |
| `readiness_flow` | 9 Readiness | Deployment | — | 10 production-readiness gates → risk register → go/no-go review |
| `deploy_flow` | 10 Deploy | Deployment | spend·irrev | Package → strategy → deploy_endpoint(mode) → smoke invoke → release → wire monitoring; rollback on fail (approval-gated) |
| `monitor_flow` | 11 Monitor | Monitoring | — | Setup/schedule → metrics → analyze_drift(4 families) → alerts → report → evaluate_retrain_trigger (the closed-loop decision) |
| `improve_retrain_flow` | 12 Improve | Orchestration | spend·irrev | Failures → carry learnings to Memory → retrain by RE-ENTERING the retreat loop → readiness re-gate → redeploy / retire (approval-gated) |
| `research_intel_flow` | 0 Research | Retrieval | — | Index corpus → scan research → triage reproducibility → digest → backlog |
| `research_scan_flow` | 0 Research | Retrieval | — | Scheduled sibling of `research_intel_flow`: scan per query → aggregate deduped digest → record/deliver (cadence-driven, read-only) |
| `business_framing_flow` | 1–2 Frame | ControlPlane | — | Capture problem → KPI → ML-necessity → go/no-go → problem-type → metrics → problem_card |
| `solution_survey_flow` | 3 Solution | ModelHub | — | List JumpStart/Bedrock FM → survey managed services → research-gate → ranked shortlist |
| `data_collection_flow` | 4 Collect | Labeling | spend·irrev | Inventory (run_sql) → labeling strategy → create labeling job → poll (approval-gated) |

### The 7 Leads + the swarm

The orchestration plane composes a Strands agent swarm. Each subagent declares a bounded tool allowlist (the Claude-Code subagent analog) and is invoked automatically (description-driven delegation) or explicitly; read-heavy stages fan out as parallel agent-teams. The 7 Lead modules ([`leads/`](src/amlas/leads)):

| Lead | Module | Coordinates |
|---|---|---|
| Research Lead | [`research_lead.py`](src/amlas/leads/research_lead.py) | framing + hypothesis generation (stages 0–3) |
| Data-Engineering Lead | [`data_eng.py`](src/amlas/leads/data_eng.py) | DQ → impute → synthesize; threads the steering dial |
| Feature-Engineering Lead | [`feature_eng.py`](src/amlas/leads/feature_eng.py) | data integrity + feature engineering (stage 6) |
| ML-Execution Lead | [`ml_execution.py`](src/amlas/leads/ml_execution.py) | algorithm selection + training/tuning (stage 8) |
| Deploy/Serving Lead | [`deploy_serving_lead.py`](src/amlas/leads/deploy_serving_lead.py) | readiness + deploy + serve (stages 9–10) |
| MLOps Lead | [`mlops_lead.py`](src/amlas/leads/mlops_lead.py) | pipelines/registry/monitor over SageMaker |
| Monitoring Lead | [`monitoring_lead.py`](src/amlas/leads/monitoring_lead.py) | drift + the closed-loop retrain trigger (stages 11–12) |

The **deterministic Arbiter** ([`arbiter/`](src/amlas/arbiter)) is the one non-delegable decision step. It grades classification (F1-macro + per-class slices), regression (RMSE/MAE), detection (mAP), and segmentation (mIoU) in pure Python, with no LLM.

### Data-quality / imputation / synthetic-data engine

The data-engineering surface (reachable from chat `/dqscan`, `/diagnose`, `/impute`, `/synth`, the `data` CLI group, and the `data_quality_flow` / `imputation_flow`) ships:

- A **25-pattern DQ catalog** (5 families) + a **6-dimension** scorecard (completeness/uniqueness/consistency/validity/accuracy/timeliness).
- **MCAR / MAR / MNAR missingness diagnosis** (Little's chi-square + a mask-AUC classifier).
- A **multi-strategy imputation engine** (mean/median/mode, KNN, IterativeImputer/MICE, RandomForest/MissForest, time-series interpolation + seasonal decomposition, injectable LLM gap-fill for numeric **and** text) with a **mask-and-score** self-evaluation harness.
- A **synthetic-data engine** (SDV GaussianCopula/CTGAN/TVAE + SMOTE-family augmentation) gated by a **3-pillar AND-gate**: **Fidelity** (KS / corr-drift / discriminator AUROC) **AND** **Utility** (TSTR-vs-TRTR) **AND** **Privacy** (distance-to-closest-record / membership-inference / exact-dups) — so a verbatim copy with perfect fidelity is still **rejected on privacy**.
- A domain-steering **dial** ([`SteeringProfile`](src/amlas/data_eng/steering.py)): hard constraints (`forbid_methods`/`pin_methods`/`mechanism_hints`/thresholds) enforced deterministically inside the tools (the agent cannot override a pin/forbid), soft preferences injected into prompts, and acceptance thresholds enforced by the deterministic graders.
- A **medallion** (bronze/silver/gold) lake adapter: read a named tier-scoped slice, write cleaned/inferred data back to silver/gold with a lineage manifest — **bronze/raw writes are rejected**.

---

## 🚀 Quickstart

[`scripts/setup.sh`](scripts/setup.sh) is the single supported setup entry point. It prepares
the project environment, creates or loads `.env`, prompts for missing AWS settings, validates
the selected profile, region, and target account before dependency installation or AWS writes,
bootstraps CDK, deploys the managed infrastructure, and configures the local CLI/TUI.

Before starting, configure AWS credentials for your selected account through a named
profile or the standard credential chain. Setup checks the AWS CLI’s AgentCore API
support and prepares Docker/buildx through its host helper for the default runtime
image build. Read-only preflight does not need Docker. See
[installation prerequisites](#installation-prerequisites-and-host-preparation) for host support.

> **Runtime image build requirements:** The managed-runtime image targets **Linux ARM64**.
> Use a Docker builder that supports that platform and allow space for downloads and build layers.
> Build time and disk use depend on the builder and cache. The Dockerfile selects `agents` plus
> `runtime-cpu`, which retains the data APIs while selecting CPU PyTorch wheels. Ordinary `data`
> installations retain their normal PyTorch source; uv rejects selecting both variants together.

```bash
git clone https://github.com/aws-samples/AMLAS--sample-ml-engineering-agent-swarm.git
cd AMLAS--sample-ml-engineering-agent-swarm
scripts/setup.sh
```

No separate environment, package-manager, or bootstrap command is required. Setup prints each
phase, writes a timestamped log, and can be rerun safely after a recoverable failure. The initial
dependency preparation can take 30 seconds or more; the AWS deployment takes additional time.

After setup completes:

```bash
./bin/amlas-ui
./bin/amlas --help
```

> **Cost and safety:** setup creates real, billable AWS resources. Review the
> [one-click deployment details](#-deploy-the-aws-infrastructure-one-click) before running it.

---

## ⚙️ Configuration

Two layered config sources, both with committed `.example` templates (real values never committed — account-bearing values resolve from env / SSM `/amlas/*` at runtime).

### `.agenticml.yaml` — project memory

The version-controlled project-memory file, loaded every session. Copy [`.agenticml.yaml.example`](.agenticml.yaml.example) to `.agenticml.yaml`. Resolution order (highest first): **env vars (`AMLAS_*`, `AWS_PROFILE`, `AWS_REGION`) → project `.agenticml.yaml` → user `~/.agenticml/config.yaml` → defaults**. Blocks: `aws` (profile/region/runtime ARN/session bucket), `local` (workspace/output/specs/data dirs), `lake` (medallion catalog + silver/gold prefixes), `mlops` (model-package group, feature-store DB, monitor cadence).

### `.env` layers — credentials & selectors

A shared-base root [`.env.example`](.env.example) plus thin per-component overlays loaded *after* it (a shell export always wins):

| Template | Layer | Sets |
|---|---|---|
| [`.env.example`](.env.example) | shared base | `AWS_PROFILE`/`AWS_REGION`, chat model tier, lake/MLOps names, base `*_BACKEND` selectors |
| [`.env.agentcore.example`](.env.agentcore.example) | hosted AWS prod | per-role Bedrock model tiers + **AWS** selectors (`TRAINING_BACKEND=sagemaker`, …) |
| [`.env.swarm.example`](.env.swarm.example) | local-leaning dev | budget/retreat knobs + **LOCAL** selectors (`TRAINING_BACKEND=local`, `LAKE_BACKEND=localfs`, …) |
| [`.env.tui.example`](.env.tui.example) | TUI UX | chat model + TUI theme/trace toggles |

> **Env prefix.** The canonical prefix is `AMLAS_*`. Generic `AGENTICML_*`
> aliases remain available for compatibility.

### The SSM `/amlas` config model

Account/org-bearing values are **never hardcoded**. They resolve through [`config/externalized.py`](src/amlas/config/externalized.py) with fixed precedence:

```
ENV VAR (first non-empty)  →  SSM Parameter Store (selected prefix; default /amlas/*)  →  safe default
```

- **env** for runtime selectors/tunables;
- **SSM** (`/amlas/lake-bucket`, `/amlas/guardrail-id`, `/amlas/session-bucket`, … for the default prefix) for stack-published outputs; `AMLAS_SSM_PREFIX` selects another installation;
- **Secrets Manager** for secret *values* (only the secret *id* flows through this layer);
- **CDK `self.account` / CfnParameter** for synth-time IaC inputs (the account id is regenerated from the CDK token, never hardcoded).

Required keys fail loudly (e.g. `aws_account_id` raises `MissingRequiredConfigError` when unset) — never a silent hardcoded fallback.

**The `*_BACKEND` selector model.** The registry resolves each port by **hard-pin → explicit `*_BACKEND` env → auto**. Offline vs managed in one switch:

```bash
# Offline (local, no AWS) — forces every auto resolution to the local adapter:
export AMLAS_OFFLINE=1            # or AMLAS_BACKENDS_OFFLINE=1

# Managed (real AWS) — flip individual ports to their managed adapter:
export AWS_PROFILE="<YOUR_AWS_PROFILE>" AWS_REGION="<YOUR_AWS_REGION>"
export TRAINING_BACKEND=sagemaker DEPLOYMENT_BACKEND=sagemaker LAKE_BACKEND=s3medallion
```

> `EVALUATION_BACKEND=arbiter` is the deterministic Arbiter and is **never delegated** regardless of layer.

---

## 📖 Usage / user guide

All four surfaces render the **same** capabilities through the [`capability`](src/amlas/control_plane/capability.py) funnel. Chat is primary; the others are renderers.

### 1. Interactive chat / TUI

```bash
./bin/amlas-ui          # full-screen Textual TUI (chat is the default tab)
```

The TUI is a `TabbedContent` with single-key bindings: `c` Chat · `d` Dashboard · `s` Specs · `p` Pipeline · `r` Results · `e` Data · `g` Steering · `m` MLOps · `l` Lake · `q` Quit. Key slash-commands:

| Command | Purpose |
|---|---|
| `/help` | Show available commands |
| `/flows` | List every registered ML capability (the shared flow registry) |
| `/flow <id> [--plan] [-p k=v]` | Run (or Plan-Mode preview) any registered capability via the shared funnel |
| `/dqscan <csv>` | Run the 25-pattern DQ catalog scan (honors the `/steer` dial) |
| `/diagnose <csv>` | Diagnose missingness mechanism (MCAR/MAR/MNAR) per column |
| `/impute <csv> [--method auto] [--llm] [--evaluate]` | Recommend + apply a per-column plan (honors hard steering) |
| `/synth <csv> <N> [--balance --target Y] [--validate]` | Generate / SMOTE-augment rows; optional 3-pillar validate |
| `/steer set … \| /steer show` | Set/show the session steering dial (forbid/pin/notes/thresholds) |
| `/lake read\|write\|catalog …` | Medallion read-slice / write-back / catalog |
| `/mlops pipeline\|register\|monitor\|status` | MLOps actions (`/mlops status` returns the KPI scorecard inline) |

A representative chat session (the MVP lifecycle):

```text
You: Frame this as an ML problem: predict RUL from /data/sensors.csv, target=rul, beat RMSE 12.
You: Clean and impute the missing values and prove it didn't distort the data.
You: Train the baseline and tell me if it beats RMSE 12.
     → baseline_train_flow: train → deterministic Arbiter grade → "RMSE 10.4, ACCEPTED, registered pending approval"
You: Deploy the approved model as a real-time endpoint and invoke it.
     → readiness_flow → deploy_flow  (Plan Mode preview + approval prompt, since deploy is spend·irreversible)
```

### 2. CLI (`amlas`)

Ten command groups (verified in [`cli/main.py`](src/amlas/cli/main.py#L37)): `spec`, `data`, `research`, `run`, `status`, `results`, `config`, `info`, `mlops`, `capability`.

```bash
./bin/amlas --help
./bin/amlas info health                                  # AWS/Bedrock/local readiness
./bin/amlas data quality data/ai4i/ai4i2020.csv --patterns
./bin/amlas data diagnose-missing data/ai4i/ai4i2020.csv
./bin/amlas data impute data/ai4i/ai4i2020.csv --method auto --evaluate
./bin/amlas mlops status --events output/mlops_e2e_results.json
```

### 3. Headless mode + Plan Mode + session resume (`capability`)

The `capability` group is the one-capability CLI surface over the shared funnel:

```bash
# Discover every registered capability (id · gated · runnable · milestone):
./bin/amlas capability list

# Plan-Mode preview (read-only; provisions nothing):
./bin/amlas capability plan deploy_flow

# Run through the funnel (gated flows prompt for approval):
./bin/amlas capability run data_quality_flow -p dataset_uri=data/x.csv

# HEADLESS print-mode: non-interactive, JSON out. A gated flow is DENIED unless
# allowlisted via --allow (capped by --max-budget) or --bypass:
./bin/amlas capability run data_quality_flow -p dataset_uri=data/x.csv --print
./bin/amlas capability run deploy_flow -p model_ref=… --print --allow deploy_flow --max-budget 5.0

# Resume a prior session / resolve an @-mention:
./bin/amlas capability resume my-session
./bin/amlas capability mention @dataset:silver/clean
```

> **Dataset paths:** The examples above use local CSV paths and require the in-process backend (`DQ_BACKEND=inprocess` or offline mode). When `DataQualityBackend` resolves to DataBrew, the initial profile step requires `dataset_uri` to be an `s3://` URI.

### 4. Python API

```python
# Discover + run capabilities through the shared funnel
from amlas.control_plane.capability import invoke_capability, list_capabilities

for cap in list_capabilities():
    print(cap["capability_id"], "GATED" if cap["gated"] else "read")

res = invoke_capability(capability_id="data_quality_flow",
                        params={"dataset_uri": "data/x.csv"}, surface="api")
print(res.to_dict())

# The flow registry directly
from amlas.flows import FLOWS, get_flow, list_flows
print(sorted(FLOWS))                      # all 21 flow ids
flow = get_flow("imputation_flow")        # → Flow(spend_incurring=True, …)

# Resolve a port → adapter through the registry (the seam)
from amlas.backends.registry import REGISTRY
from amlas.backends.ports import TrainingBackend, ALL_PORTS
resolved = REGISTRY.resolve(TrainingBackend)            # offline → LocalSklearnBackend
print(resolved.adapter_name, "—", resolved.reason)      # traced port→adapter→reason
print(len(ALL_PORTS), "ports")                          # 25

# The deterministic programmatic pipeline (no LLM) is still available:
from amlas.pipeline.orchestrator import MLPipeline
result = MLPipeline(output_dir="./output").run(
    spec_dict={"project_id": "ai4i", "task_type": "classification",
               "target": "Machine failure", "primary_metric": "f1_macro",
               "threshold": 0.75, "baseline_score": 0.50},
    data_path="data/ai4i/ai4i2020.csv")
print(result.decision.recommendation)
```

### Spec file format

```yaml
project_id: ai4i
task_type: classification          # classification | regression
target: Machine failure
primary_metric: f1_macro           # f1_macro | accuracy | rmse | mae
golden_dataset: data/ai4i/ai4i2020.csv
threshold: 0.75                    # acceptance threshold
baseline_score: 0.50               # score to beat
```

### With the guardrail on

**When the guardrail is on.** By default, `scripts/setup.sh` deploys `GuardrailStack`, then the managed runtime through `scripts/lib/deploy_agentcore_runtime.sh`. That script always gives the runtime the guardrail's id and version. It passes `AMLAS_GUARDRAIL_ENABLED` only if set in its environment. When `scripts/setup.sh` runs it, that environment holds your shell's exported variables and the keys of `.env`. A non-empty shell value wins over `.env`. The script accepts `true` and `false`. Any other value stops that script before it changes a runtime resource. The runtime reads the variable in `src/amlas/config/guardrails.py`. With the id in place, an unset variable or `true` means the guardrail is on: the runtime binds the guardrail to model calls and makes the input check. With `false`, it does neither. This release is checked with two real runs, each from one prompt to the final report: a short run with the guardrail on and a full run with the guardrail off (`false`).

**What the input check reads.** With the guardrail on, the input check judges each text on its own before the model reads it. It makes one call to the guardrail's input side per text. Of the texts that reach it, the input check holds an empty text, a text over the size limit and a text that cannot be encoded as UTF-8, all without a call. An empty context is not checked. An empty string inside an earlier chat message or a stored message is not a text of its own. The input check reads the prompt and its context, with the context first alone and then joined to the prompt. It reads each earlier chat message, each tool call result and completion data for each job the run waited for. When `resume_prompt_run` restores the run in a new worker, it checks every stored message and, for a completed fine-tuning job, the job's completion result, before loading the conversation. Each call has one attempt, a connect timeout of 5 seconds and a read timeout of 15 seconds. The input check reads content filters and personal-data entities in the answer. An answer with another policy, such as a denied topic, a word filter or a grounding check, or with a regular-expression match, gives no usable verdict.

**Does the guardrail check the model's answer.** Yes, in the model call that writes it, not in the input check. The input check sends only the texts named above to the guardrail's input side: the prompt and its context, each earlier chat message, each stored message in a restore, each tool call result, research pages included, and job completion data. It never sends the model's answer, and no `input_admission` record is for the model's answer. A model's answer that goes back to the model in a later turn or a restore is checked then, as an earlier chat message or a stored message. With the guardrail on, the runtime binds the guardrail to every model call of the run's agent, the calls that write its answer. The model service applies that guardrail to parts of the call and returns its findings as a trace. The model call's guardrail checks the text of the messages and the text the model writes. Neither check reads the system prompt, the tool definitions or the arguments of a tool call that the model writes within the turn. The input check reads tool results; the model call's guardrail does not. In a later chat turn, an earlier message holds its text and a summary of its tool results, not its tool calls. When `resume_prompt_run` restores the run in a new worker, the input check reads each tool call of a stored message, its arguments included. A trace comes back because `AMLAS_GUARDRAIL_TRACE` is `enabled` unless you set it. The turn's response data carries those findings as `guardrail_assessment`. It has one record for each content filter and personal-data entity that a trace of the turn names, with direction `INPUT` for what the model read and `OUTPUT` for what it wrote. A personal-data entity masked in the model's answer shows as one record with direction `OUTPUT`. When no trace of the turn names such a filter or entity and none of its traces is invalid as described next, the report shows `assessment_status` `unavailable`, `action` `UNKNOWN` and an empty `records` list. That is what the trace of a model call that the guardrail did not stop gives. It means that nothing was recorded, not that the model's answer went unchecked. When the `guardrail` object of a trace holds an assessment in a form the runtime cannot read, the report shows `assessment_status` `invalid`, `action` `UNKNOWN`; its `records` keep what the other traces of the turn name. If `AMLAS_GUARDRAIL_TRACE` is `disabled`, no trace comes back and the report has no `guardrail_assessment`. The tests show what the runtime sends and stores with a stub model service. Which parts of a model call the model service checks comes from the service's own description, the AWS page "Include a guardrail with the Converse API", and from the trace shapes it returned in recorded runs.

**Size limits.** Each checked text has a limit of 65,536 bytes in UTF-8. A longer text is held without a guardrail call. A text is also held if its masked form exceeds the limit. If a stored message or earlier chat message is over the limit in compact JSON, it is checked as one text and held even if each part fits. An answer with more than 128 records gives no usable verdict.

**What you see and what you can do.** A text that the input check admits without a mask goes on unchanged. If a masked prompt, research page or read-only tool result passes the other input checks, the run continues with the masked text. A placeholder like `{NAME}` stands in for the value. If a turn's response data carries `input_admission`, that key lists up to the newest 128 input check records. The key is absent when that list is empty and nothing was held. The list starts empty with each new prompt. Older records, including masks, are absent. A blocked text never reaches the model. Outside a restore, a blocked text holds the run, with one exception. The exception applies when the blocked text is the result of a research fetch, the notice that replaces the result passes the input check unchanged, and the run's research profile can go on without that result. Then the result is withheld and the run goes on. Outside a restore, a text with no usable verdict holds the run. Outside a restore, a masked text holds the run if it must stay unchanged, such as a job submission result, job completion data or an earlier message. In a restore, every text must stay unchanged. A blocked text, a masked text and a text with no usable verdict each hold the restore. A held restore does not end the run. A run that the input check holds outside a restore ends with response action `input_admission_held` and a message starting with `Model input was held at the admission boundary.` In the worker that takes over after fine-tuning, this held report is also the end when a check of that worker refuses the same call because of a hold set before it and the run's record still names that worker's invocation. There are two exceptions, both in the worker that takes over after fine-tuning. First, if an input hold is set during the invocation of that worker and the run cannot end with the held report, for example because another worker has started the invocation or the approval, the claim or the run's record changed, the resume request ends with `resume_state` `failed` and no report is stored. See **The worker that takes over after fine-tuning stops with an error.** under [Held runs and evaluation timeouts](#held-runs-and-evaluation-timeouts). Second, if the first worker had already finished the run and stored the agent's final report, and the runtime reads and verifies that report, a hold of a worker that later takes the run over is not stored over it: the request ends with `resume_state` `failed`, and `get_prompt_report` keeps returning the first worker's final report. See **A guardrail stops the worker that takes over after fine-tuning.** in the same subsection. A run held before it requests its fine-tuning job cannot be resumed. If the first worker is held after its fine-tuning job is accepted and before the job's result reaches it, the run can be resumed. [Held runs and evaluation timeouts](#held-runs-and-evaluation-timeouts) says what a `resume_prompt_run` request does in each case. If the run is recorded and its report is stored, a `get_prompt_report` request from the session that owns the run returns the report once the run's worker has finished, with two exceptions. The request answers `unavailable` when the stored report cannot be read and verified. The request can answer `unavailable` while a resume request for the run is being answered. Before the run's worker has finished, the request answers `unavailable`. For a prompt run, change the held text if it is yours and send the prompt to try again. The new run starts from the beginning. After a held restore, a `resume_prompt_run` request more than 30 seconds later tries the restore and checks the stored conversation again. The run continues only if that check passes. A stored message still blocked or masked holds every restore. The fine-tuning job and its results stay stored. [Held runs and evaluation timeouts](#held-runs-and-evaluation-timeouts) gives the keys and values of each answer.

### Held runs and evaluation timeouts

**A guardrail stops a resumed run.** A run that waits for a job is resumed with one model call. When a guardrail stops that call, the run ends with a `run_completed` event of status `response_received`. The response action is `input_admission_held`. The message is `Model input was held at the admission boundary.` The admission status is `held`. These values apply on every `strands-agents` version that `pyproject.toml` allows when the guardrail returns a trace that names a blocked policy. They also apply when the guardrail returns no trace and the `strands-agents` version either matches `uv.lock` or is 1.54.0 or later. With an older version that `pyproject.toml` allows, from 1.48.0 up to but not including 1.54.0, a stop without a trace has the response action `guardrail_intervened` and a message that ends with the provider's text. The report stays readable through the runtime action `get_prompt_report`. Its data carries `guardrail_assessment` when the guardrail returned a trace; the next paragraph says what it names. A resumed run can also end with the held report without a guardrail stop; if you find an `AMLAS_INPUT_HOLD` line in the runtime log, check its `phase` and `reason`. What a `resume_prompt_run` request does for a held run depends on when the run is held. If the run is held before it requests its fine-tuning job, the run has ended. A `resume_prompt_run` request starts nothing. Its last event is a status answer with `run_state` `ended`. If the first worker is held after its fine-tuning job is accepted and before the job's result reaches it, the run can be resumed. A `resume_prompt_run` request restores the run in a new worker. While the job runs, the request ends with the status answer and starts no continuation. Once the job has completed and the restore passes its checks, the new worker continues the run to its final report. The fine-tuning job is not submitted again. If the first worker is held after the job's result has reached it, a `resume_prompt_run` request that reaches the process in which that worker ended answers `completed` and starts nothing. A request that reaches a process with no record of that worker restores the run from the checkpoint saved when the fine-tuning job was submitted and continues it once in a new worker, without submitting the fine-tuning job again. Once the new worker stores its report, `get_prompt_report` returns that report from then on. If the request that starts the fine-tuning job gets no clear answer, the first worker ends with the response action `input_admission_held` and a message that starts with `Model input was held at the admission boundary.` and goes on to name the job. What a `resume_prompt_run` request does for this run depends on the job; see **The request that starts the fine-tuning job gets no clear answer.** below. A run held in the worker that takes over after fine-tuning has ended, and a `resume_prompt_run` request does not continue it. When a run ends before fine-tuning starts and its stored final report can be read and verified, `get_prompt_run_status` keeps the earlier keys and values, among them `status` `enrolled` and `resume_ready` false, and adds three keys. `run_state` is `ended`. `ended_action` repeats the report's response action when that is `input_admission_held` or `guardrail_intervened`, and is `response_received` for any other response action. `message` says that the run has ended and that the final report is kept, and explains how to read the report and how to start again. A status poll adds these keys only after the run's worker has stored the report and finished. Until then a status poll does not add them, and a `get_prompt_report` request answers `unavailable`. Both also hold while a resume request for the same ended run is being answered; ask again afterwards. If the stored report cannot be read and verified, the status answer is `unavailable` with `found` false, and a later request tries again. If the deployment's approved actions include fine-tuning, `resume_prompt_run` sends `resume_state` with `restoring` and then the ended run's status as `prompt_run_status` with `found` true. Earlier releases ended this resume request with `unavailable` and `found` false. If your client used `found` false to mean that there was nothing to resume, check for `run_state` `ended`. Without the fine-tuning approval, the resume request ends with `failed`, as before. These follow-up requests start no work. Two ends read differently. A prompt held before its run is recorded leaves no record and no report: status and report requests for it answer `unavailable`, and a resume request ends with `failed`. If a run's report could not be stored, its status stays `enrolled` without the three keys. Once fine-tuning has started, the status adds these keys in two cases: when the worker that took over after the job has stored its final report, and when the job ended `Failed` or `Stopped` and the runtime stored its end report. The paragraph **Status after fine-tuning** below describes both. To try again, send a prompt. The new run starts from the beginning and repeats the work the ended run had finished.

**A guardrail stops another model call of a run.** A guardrail can also stop the first model call of a prompt run or a call after tools ran. When the agent SDK then replaces the last input, the run is held in the same way: the response action is `input_admission_held`, the message is `Model input was held at the admission boundary.` and the admission status is `held`. The SDK replaces the input when the guardrail's trace marks a policy as detected and blocked, on the input side or on the output side. From `strands-agents` 1.54.0 it also replaces the input when the guardrail returns no trace. With the trace off, those versions hold every guardrail stop, including one that only masked text, and the report cannot name the guardrail. Older allowed versions report a stop without a trace with the response action `guardrail_intervened`, as for a resumed run. When a model call of the turn returned a trace, the held report carries `guardrail_assessment` in its data, with what the guardrail reported in that turn. This was tested for the first model call, for a call after tools ran and for the call that resumes a run after its model acquisition job. The final report of a run that ended with the response of a model call carries the assessment in the same way. The assessment's `records` identify content filters and personal-data entities with the action the guardrail reported for each, such as `BLOCKED` or `ANONYMIZED`. A denied topic, a word filter, a regular expression and a grounding check give no record, so a held report can carry an assessment without records. Read the `records`: the summary `action` reads `UNKNOWN` unless `assessment_status` is `complete`. The assessment does not say why the run was held. The runtime log line of this hold reads `AMLAS_INPUT_HOLD phase=history_qualification reason=history_prefix_refused`. The same line is also written when the earlier messages of the history changed for another reason. When a stop returns a trace in which no policy is both detected and blocked, as when the guardrail only masked text, the SDK does not replace the input and this hold does not happen. Unless another check holds the run, it then ends with the response action `guardrail_intervened` and a message that ends with the provider's text. Such a run has ended as well. Its report stays readable through `get_prompt_report`. If the run ends before it requests its fine-tuning job, a `resume_prompt_run` request starts no work. If the first worker ends this way after the job's result reaches it, a `resume_prompt_run` request works as described for a first worker held at that point in **A guardrail stops a resumed run.** Sending the prompt again starts a new run. A chat turn outside a prompt run is not held by a guardrail stop and has the response action `guardrail_intervened` as well.

**The request that starts the fine-tuning job gets no clear answer.** The run's worker sends that request once. Its answer can be lost, the request can fail to reach the service, or the write of its outcome can fail. The worker then ends with a `run_completed` event of status `response_received`. The response action is `input_admission_held`. The message starts with `Model input was held at the admission boundary.` and goes on with sentences that name the job and say that the run's stored record does not show whether the job was started. The job name is the only identifier in the message. The request is not sent again. The report stays readable through `get_prompt_report`. `get_prompt_run_status` answers `status` `unavailable` with `found` false until a resume has recorded the job, also after the job has ended; `get_prompt_report` is the way to read such a run's report. To look at the job, run `aws sagemaker describe-training-job --training-job-name <job name>`. If the job exists, the runtime makes one automatic attempt to resume the run when the job ends. If that attempt does not get through, a `resume_prompt_run` request for the run continues it. The run continues to its final report only if the job has completed and the runtime can confirm that it is the job this run requested and, if no request has recorded the job, its description holds no setting that the run did not send, as defined below. A new worker then uses the job, and the job is not started a second time. A `resume_prompt_run` request that arrives while the job still runs confirms and records the job in the same way; the run then waits for the job's end like a run whose worker ended while its job ran. Stopping the job ends the run for good. If no such job exists, nothing is running: send the prompt again to start a new run from the beginning. A run of this kind ends when a `resume_prompt_run` request finds that its job ended `Failed` or `Stopped`, or that the job under the run's name has ended and its description can be read in full, holds every value the run recorded and gives at least one of them another value. The recorded values are the job's ARN and the values of the nine fields of the request. When the worker stored its held report, that report stays the run's report and the request answers `completed`. When the worker was lost and stored no report, the runtime stores one report with the response action `original_sft_ended`, and the request answers `completed`. For the run's own job that ended `Failed` or `Stopped`, `data.original_sft` gives `job_name`, `native_status`, `failure_class`, `recipe_id` and `checkpoint` false, and `SelectedInstanceType` and `SelectedInstanceCount` when the job was given a machine from a list of instance types; the message says that fine-tuning did not finish. For a job that the runtime cannot confirm as the job the run requested, `data.original_sft` gives `job_name`, `native_status`, `recipe_id` and `confirmed` false; the message says that the job's description does not match the request the run recorded and that the runtime could not confirm the job, that the run used nothing from the job, that the job was not stopped and that any output stays stored under that job. The runtime does not know whether the mismatch comes from another request under the same name or from a recorded value that the service describes in another way than it was sent. Both messages say that no generation or paired evaluation ran and that no job was submitted again. `get_prompt_report` returns the report, and a later `resume_prompt_run` request answers `completed` and writes nothing. A job that is not there, a job that still runs and that the runtime cannot confirm, a read that fails, a job description that the runtime cannot read in full and a job whose tags alone differ end nothing: the request answers `failed`, and a later request tries again. A description is not read in full when it lacks a value the run recorded or holds a null or an empty text at its top level or beside a recorded value, but the empty `KmsKeyId` that the service itself adds to `OutputDataConfig` does not count. A description is also not read in full when it holds another number of input channels than the request, when it gives a value of a different type from the corresponding value in the request (for example, text in place of a number), or when it gives `EnableSageMakerMetricsTimeSeries` in `AlgorithmSpecification`, `KmsKeyId` in `OutputDataConfig` or `RecordWrapperType` in an input channel a value other than the service's default although the request did not hold that name. `UseReservedCapacity` `false` in `ResourceConfig`, which newer AWS client libraries describe although the request did not hold that name, is the service's default and does not count; any other value of that name stays in the description as a name that only the description holds. For a request with a list of instance types, a description is also not read in full when it names no selected instance and does not show that the job never left its waiting phase, gives only the selected type or only the selected count, names a type outside the list or gives another count than the request. For a job that the runtime cannot confirm, a description not read in full ends nothing, also when another recorded value differs. A name or a list entry that only the description holds ends nothing by itself, because the service adds names that no request held. A later `resume_prompt_run` request in a new process takes the job when the job is running or has completed, the runtime confirms it as the job this run requested, and its description holds no setting that the run did not send: for a job that still runs, the run then waits for the job's end, and for a job that has completed, the request continues the run. A setting that the run did not send is any top-level field of the description other than the nine request fields, the twelve fields that the service writes itself (the job's ARN, its states and their transitions, its times, its run and billable seconds, its model artifacts and the metadata of the response), `EnableManagedSpotTraining` set to false, `ProfilingStatus` set to `Disabled` and an empty `Environment` or `HyperParameters`. Any other top-level field that the service adds to the description counts as a setting the run did not send. If the description of the run's own job holds such a setting and no request has recorded the job, every `resume_prompt_run` request answers `failed` while the job runs and after it has completed: the request stores nothing, the job is not taken, and the run neither continues nor ends. If the first worker stored its held report, that report stays the run's report. The runtime does not stop the job or delete the job's output. If the job is stopped while it runs, the run ends as described above when a later `resume_prompt_run` request confirms the job that ended `Stopped` as the job this run requested. A run whose first worker is lost after its fine-tuning job is accepted and before it has saved the checkpoint for that job ends in two cases: a `resume_prompt_run` request finds that its job ended `Failed` or `Stopped`, or that the description of the ended job under the run's name does not match the recorded request as described above. When such a run ends because its ended job's description does not match the recorded request, `get_prompt_run_status` answers `status` `unavailable` with `found` false from the job's end on, before and after the `resume_prompt_run` request that ends the run, and `get_prompt_report` returns the report. If the request to start the fine-tuning job got no clear answer and the worker was lost before it stored a report, the run can get a report in only two ways. A resume can end the run with the runtime's end report as described above. A resume can also take the job, and the continuation of the run can then store a report. For example, neither way is possible while no job exists under the run's name or while the job under that name differs only in its tags. Neither is possible while the runtime cannot confirm an ended job and that job's description is not read in full. The same applies while the description of the run's own running or completed job holds a setting that the run did not send and no request has recorded the job.

**A guardrail stops the worker that takes over after fine-tuning.** The first worker of a run can end while its fine-tuning job runs. After the job has completed, `resume_prompt_run` restores the run in a new worker. A guardrail stop on one of that worker's model calls is held under the conditions above. The run ends with a `run_completed` event with status `response_received` and response action `input_admission_held`. The same end applies if the stop follows a tool cycle that submitted a job. In this worker, the message is instead `Model input was held at the admission boundary. This hold does not undo earlier actions, and any jobs already submitted may still be running.` followed by the runtime recovery record. The report is read with `get_prompt_report` and the run id. `get_prompt_run_status` answers `status` `available` with `found` true, `progress`, `run_state` `ended`, `ended_action` `input_admission_held` and `message`. `resume_prompt_run` answers `completed` in the process that ended the run and `failed` in a new one. The output of the fine-tuning job stays stored under that job; `get_prompt_run_status` names the job in `progress.native_job_arn` while it runs and after it has ended. No request continues the run from it. A hold is not stored over a final report of the first worker. The first worker can finish the run and store the agent's final report, and a later `resume_prompt_run` can reach a process with no record of that worker and continue the run once more. If the runtime then reads and verifies a final report of the first worker, a hold of the worker that took over stores no report: the request ends with `resume_state` `failed`, and `get_prompt_report` keeps returning the first worker's final report unchanged. The same applies when the stop ends as `guardrail_intervened`. A stored report that cannot be read or verified withholds nothing: the hold is then stored as described above. A first report that holds the first worker's waiting text or the text of its failed model call withholds nothing either: the hold is then stored as described above. The next paragraph says what counts as a final report and what the three requests answer then.

**The worker that takes over after fine-tuning stops with an error.** After the fine-tuning job has completed, `resume_prompt_run` restores the run in a new worker, and that worker continues the run with one invocation of the agent. That invocation can end with an error that is not a hold, for example when a model call still fails after its retries. The run then ends with one report that the runtime writes itself. The resume request ends with a `run_completed` event with status `response_received`, and `get_prompt_report` returns the same report for the run id. The response action is `original_sft_ended`. `data.original_sft` gives `job_name`, `native_status` `Completed`, `recipe_id` and `checkpoint` true. `data.diagnostic` gives `restore_stage` `continuation` and an `exception_class` from a fixed list, such as `ValueError`. The message says that fine-tuning finished and that the job's output stays stored under that job. It gives the stage and the class of the error. For an error inside the invocation, such as a failed model call, the class is always `ValueError` and does not name the cause; for any other error of the continuation it is the category of that error, or `Exception`. The report names the fine-tuning job only: it lists no tool call, no other job and no result of the continuation. It says that earlier actions stand and that jobs already submitted may still be running. It says that the runtime did not run the continuation again and did not submit the fine-tuning job again. Its last sentence before the runtime recovery record says how to start again: send a prompt, and a new run starts from the beginning. The runtime recovery record is the last part of the message. The report never contains the text of the error. The runtime writes this report only while the checks of the held end still pass. When one of them refuses, the request ends with `resume_state` `failed`, as in earlier releases, and nothing is stored; a refusal of a transient kind is tried again first, at most three times in all. An error before the worker started its one invocation leaves the run resumable, as before. The worker that took over still stores no report when the runtime could not confirm that the invocation had started, when its final report could not be stored, or when the session ended or the worker died or was interrupted after the invocation had started. It also stores none when an input hold was set during the invocation and the run could not end with the held report described above, because the run's record no longer names this worker's invocation or another check of the held report refused. When a hold was set before a check of the worker refused the same call, the run's record still names this worker's invocation and the other checks of the held report pass, the run ends with the held report: response action `input_admission_held`, and `get_prompt_run_status` answers `run_state` `ended` with `ended_action` `input_admission_held`. After the `original_sft_ended` end described above, `resume_prompt_run` answers `completed` in the process that ended the run and `failed` in a new one, and `get_prompt_run_status` answers `status` `available` with `found` true, `progress`, `run_state` `ended`, `ended_action` `original_sft_ended` and `message`. The `message` starts with `This run has ended.` and does not call the report a final response. No request continues the run, and no job is submitted again. The runtime writes no such report over a final report that the first worker stored. A first worker that waits for its fine-tuning job can finish the run itself and store the agent's final report, and a later `resume_prompt_run` request that reaches a process with no record of that worker still restores the run from the checkpoint saved when the job was submitted and continues it once more. If the worker that took over then stops with an error that is not a hold, the runtime reads the stored report as `get_prompt_report` does, and when it finds a final report it stores nothing. The request sends `resume_state` `restoring`, `run_started` and `resume_state` `failed` with `restore_stage` `continuation`, and `get_prompt_report` keeps returning the first worker's final report unchanged. `get_prompt_run_status` then answers `status` `available` with `found` true, `progress.status` `Completed`, `progress.state` `continuation_invoking` and `progress.report` `original`, without `run_state`, `ended_action` or `message`, and a later `resume_prompt_run` answers `failed` in the same process and in a new one. A stored report with the response action `input_admission_held`, `guardrail_intervened` or `original_sft_ended` is a hold, a guardrail intervention or an end report of the runtime and no final report: the report described above is then stored as the report of the worker that took over. Three more kinds of report of a first worker are no final report, although their response action is `tool_agent_turn`, because the runtime wrote their text in the place of an answer of the agent. One is the report of a first worker whose own model call failed: its message starts with `⚠️ Tool-agent error: ` and the text of the error, or it is the message that asks the user to sign in to AWS again. Another is a report whose message is the waiting text `Waiting for original native operations to complete.`, alone or as the last paragraph below the lines that list the tools. The third is a report that lists no tool and whose whole message is `The original model continuation is closed.`, `The original model acquisition is still pending.` or `The original native CASE outcome remains UNKNOWN.`, one of three fixed texts. Beside such a report the report described above is stored as well, and so is a hold or a guardrail intervention of the worker that took over, as in earlier releases; `get_prompt_report` then returns the new report. Every other stored report counts as a final report. An answer of the agent that shows no tool line and starts like one of the two messages of a failed model call or is exactly one of the three fixed texts, or whose last paragraph is exactly the waiting text, is read as that text and is not kept. An end of a later continuation (the runtime's end report, a hold or a guardrail intervention) is then stored, and `get_prompt_report` returns it in place of that answer. `get_prompt_run_status` reads only the response action. If the stored report is the text of a failed model call, the waiting text or one of the three fixed texts and the status answer has `run_state` `ended`, it has `ended_action` `response_received` and its `message` refers to a final response. If the runtime can neither read and verify the stored report nor confirm that the run has none, it stores nothing and the request ends with `resume_state` `failed`; a refusal of a transient kind is tried again first, at most three times in all. A hold or a guardrail intervention of the worker that took over is not stored over a final report of the first worker either: when the runtime reads and verifies such a report, the request ends with `resume_state` `failed` in the same way. When the stored report cannot be read or verified, the hold or the intervention is stored as in earlier releases; a transient refusal of the read is tried again first, at most three times in all. `get_prompt_report` then returns it, also in place of a final report of the first worker that is damaged or could not be read in those three tries.

**A guardrail's input check holds the restore after a worker was replaced.** When `resume_prompt_run` restores a run in a new worker, it sends every stored message through the deployed guardrail's input check. For a completed fine-tuning job it also sends the job's completion result. The check happens before the conversation is loaded. The restore never rewrites stored messages or the completion result it adds. The check judges each message in the conversation being restored text by text when it can, and as the whole message in one text otherwise. The restore is held if any of these texts is blocked, masked or given no usable verdict. The request sends `resume_state` with `restoring`. It then sends `resume_state` with `failed`. As in earlier releases, the `diagnostic` gives `snapshot_load` for `restore_stage` and `Exception` for `exception_class`. One `prompt_run_status` event follows. Its `status` is `unavailable` and its `found` is false. It has three more keys. `run_state` is `restore_held`. Read this key: in this event, `found` false does not mean that nothing can be resumed. `message` says what happened in a few sentences. `restore_hold` carries the same facts as data. Its `boundary` is `TOOL_RESULT` for the check of the completion result on its own. It is `HISTORY_TEXT` for the text-by-text check of the conversation being restored, which includes the completion result as the last message when the restore adds one. `message_position` and `message_count` count from 1 over the conversation being restored. These keys and `message` name the message that contains the held text without saying which text of the message was held. The data includes `message_role`, `message_blocks` and `reason`. The `outcome` is `BLOCKED`, `ANONYMIZED` or `UNKNOWN`. The data includes `guardrail_assessment` when the guardrail's answer can be read. The assessment has the shape described above. Its `records` name each content filter with its category, confidence and action. They also name each personal-data entity with its action. The three keys never contain a matched value, a guardrail identifier, a job name or a tool-use id. The only checked text that they can contain is the `message_role` value, `user` or `assistant`: the restore checks the role as a separate text when it checks a message text by text. A message that it checks whole carries the role inside that one text, and the completion result's own check does not include the role. `get_prompt_run_status` keeps its answer and adds the same three keys. That answer has `status` `available` and `progress`, while the job runs and after it has finished, unless the status answers `unavailable` for one of the reasons under **Status after fine-tuning**; the three keys are then added to that answer. Earlier releases answered `status` `unavailable` once the job had finished. The hold does not end the run. The held restore writes no report. The fine-tuning job, its results and every stored report are kept. For 30 seconds after this failure, a `resume_prompt_run` request starts no restore. It sends the `failed` event and the same status event. A later request restores again and checks the stored conversation again. If the check passes, the run continues and the three keys are gone. The runtime process that ran the restore keeps the cause in memory for the session that owns the run. It keeps the cause until the next restore of that run starts in the same process. The answer describes the last restore that this process ran. It does not show what another process did with the run since then. A status request that reaches another process gets the answer without these three keys. So does a status request that arrives before any resume request ran in that process. When the status says that the run has ended (`run_state` `ended`), it returns that answer unchanged and adds none of the three keys, also in a process that keeps the cause of a held restore of that run. For a restore that is held without a verdict of the check for a message, the resume request answers as in earlier releases and the status adds no key. This can happen after the guardrail selection changed. The same holds for a hold on the stored research results, which the restore checks once more after the conversation.

**Status after fine-tuning.** While the fine-tuning job is being submitted, `get_prompt_run_status` answers `status` `unavailable` with `found` false. That interval starts when the run enters the fine-tuning stage and lasts until the job is accepted. If the request that starts the fine-tuning job gets no clear answer, `get_prompt_run_status` keeps answering `status` `unavailable` with `found` false while the job runs, after the job ends, and after the run itself ends with a stored report. Once a `resume_prompt_run` request confirms the job as the run's own and records it, the status answers as the rest of this paragraph describes. If the run ends with the job unrecorded (the job cannot be confirmed as the run's own, or it ended `Failed` or `Stopped` before any `resume_prompt_run` request recorded it), the status does not say `run_state` `ended`; `get_prompt_report` returns the run's report. See **The request that starts the fine-tuning job gets no clear answer.** above. While the job runs, the status answers `status` `available` with `found` true and `progress`. `progress` has `schema_version` 1, `logical_run_id`, `stage` `sft`, `disposition` `awaiting_original`, `native_job_arn`, `status` (`InProgress` or `Stopping`), `pending` true, `lifecycle_verified` false and `quality_success` false. After the job has ended, the status keeps answering `status` `available` with `found` true and `progress`. Earlier releases answered `status` `unavailable` with `found` false from the job's end on. `status` `available` therefore no longer means that the job is running: read `progress.pending`, where present, to learn whether the job runs, and `run_state` to learn whether the run has ended. When the first worker finishes the run itself and no worker took over, `get_prompt_run_status` answers `status` `available` with `found` true, `progress.status` `Completed`, `progress.pending` false, `progress.state` `job_ended` and `progress.report` `original`. The answer has no `run_state`. `get_prompt_report` returns the final report. After fine-tuning has started, the status adds `run_state` `ended` only in the two cases described below, so a missing `run_state` does not show that the run is still running. After the job, `progress` has `schema_version` 2 and no `disposition`. It keeps `logical_run_id`, `stage` `sft`, `native_job_arn`, `lifecycle_verified` false and `quality_success` false. `progress.status` is the job's final status: `Completed`, `Failed` or `Stopped`. `progress.pending` is false; it describes the job. `progress.training_end_time` is the job's end time in UTC as `YYYY-MM-DDTHH:MM:SSZ`, or null when the job's description holds none. `progress.state` says what the run's stored record shows after the job. `job_ended` means that no worker has taken the run over. `continuation_ready` means that a worker restoring the run has claimed it and has recorded no start. A restore that the guardrail's input check held after its claim leaves this state, and a later restore can still take the run. `continuation_invoking` means that the start of the worker that took over is recorded. It does not show that this worker is still working: if the worker is lost, the state stays. `progress.report` says which report pointer of the run holds a stored report that the read verified. `none` means that no report is stored. `original` means the run's first report pointer. The word names the pointer and never the writer: that report can be the first worker's pause text, the first worker's final report, or the end report that the runtime writes when the job ended `Failed` or `Stopped`. The status adds `run_state` `ended`, `ended_action` `original_sft_ended` and `message` to this answer in one case: the job ended `Failed` or `Stopped`, the record shows no worker that took over, and the stored report is that end report of the runtime. `ended_action` repeats that report's response action, and `message` starts with `This run has ended.` A first worker's report alone never adds these keys, also when that worker finished the run itself; read its report with `get_prompt_report`. No worker takes over a run whose job ended `Failed` or `Stopped`. When the first worker has stored a report for such a run, the runtime writes no end report, so the status keeps `progress.state` `job_ended` and `progress.report` `original` and never adds `run_state`; `progress.status` `Failed` or `Stopped` then shows that the run is over. Once the worker that took over has stored its final report, `progress.state` is `final_report_stored` and `progress.report` is `resumed`. The status then answers from the run's record and that report alone and does not read the job: `progress` has no `status`, `pending` or `training_end_time`. The answer adds `run_state` `ended`, `ended_action` and `message`, with the values and sentences of a run that ended before fine-tuning. After fine-tuning, `ended_action` can also be `original_sft_ended`: when the stored final report is the one that the runtime writes after the worker that took over stopped with an error, `ended_action` repeats that report's response action and `message` starts with `This run has ended.` without calling the report a final response. A status poll adds them only after that worker has finished. While a worker of the answering runtime process is still busy with the run, the answer keeps `progress` and adds no `run_state`, and a `get_prompt_report` request answers `unavailable`. The status reports what is stored. It does not show which step after fine-tuning the run has reached, when a worker took over or whether a worker is still running. The status still answers `status` `unavailable` with `found` false when a read takes longer than the 60-second response bound. This happens while the first status read that observes the job in a new runtime process verifies the stored model files; the read goes on and a later request gets its answer. The same answer applies when a stored record or report cannot be verified, when the run's record changes while the read runs, when the record holds an entry of the oldest form for the worker that took over, which carries no start mark, when the fine-tuning settings that the deployment selects differ from the settings the run's job was submitted with, and for a request from another session. When those settings differ, `get_prompt_report` still returns the kept report. A later request tries again. In each of these cases, a `resume_prompt_run` request answers as in earlier releases.

**Text that cannot be encoded.** With an input guardrail configured, text that cannot be encoded as UTF-8, such as a lone surrogate character, is withheld from the guardrail and the model whether it appears in a tool result, earlier turns, or the prompt. The turn ends with `Model input was held at the admission boundary.`

**Timeouts in the paired coding evaluation.** Each arm runs each case once. A case's 10-second limit starts when its remote session is accepted and covers every remote call of the case. A missing verdict at the limit gives `timeout`, including a slow answer or an unanswered remote call. Other remote execution failures give `infrastructure_error`. Nothing is retried. An unanswered call can only lower the pass count. `EVALUATION.json` gives `base_pass_count` and `tuned_pass_count`, and its `base_failure_counts` and `tuned_failure_counts` give each arm's `timeout` and `infrastructure_error` counts. `RECEIPTS.jsonl` gives one outcome per arm and case. A case with one of these two outcomes ended without a verdict and counts as not passed. `EVALUATION.json` also gives `base_pass_count_range`, `tuned_pass_count_range` and `delta_pass_count_range`. An arm's range runs from its pass count to that count plus its cases without a verdict. The range of the difference, tuned minus base, runs from the tuned low end minus the base high end to the tuned high end minus the base low end. When that range holds 0 or both signs, the evaluation does not settle which model is ahead. For an evaluated pair the result of `get_coding_pair` carries `result_statement` and `next_step`. `result_statement` holds fixed sentences with the pass counts, the cases without a verdict, the difference with its range and the time limit. `next_step` asks the agent to put those sentences into its final report unchanged. The final report is the agent's own text, and the fixed sentences are in the tool result. A result whose remote cleanup was not confirmed has the status `cleanup_unresolved` and carries neither field. What an answer writes to standard output while it loads and while its function runs is discarded, and the case gets the verdict of its test. Output that bypasses Python's standard output stream still reaches the reply and gives `infrastructure_error`.

**A full run can outlast one worker session.** A worker session lasts at most 8 hours. A full run can take longer than that. A run outlasts its first worker if that worker is still the worker of the run when its session ends. After the fine-tuning job has ended, the callback Lambda sends `resume_prompt_run` for the run and repeats the request until an answer ends its retries. A request that reaches the first worker while it is at work is answered `original_active` and starts nothing. A request that reaches a new worker after the first worker's session has ended is answered `restoring`. When the fine-tuning job has completed, the new worker restores the run from the checkpoint that was saved when the fine-tuning job was submitted, claims the run and continues it once. It requests the later jobs again. A reload, generation or evaluation job that already exists is used again under its name and is not created a second time, and the fine-tuning job is not submitted again. Work that the first worker did after fine-tuning and that left no job is done again. When the new worker ends the run with the final report, the report's message ends with the runtime recovery record. A `resume_prompt_run` request that arrives while the new worker continues the run is answered `continuing` and starts nothing; after the report is stored, that worker answers `completed`. `get_prompt_report` finds no report until the new worker has stored the final report and returns that report afterwards. From the end of the fine-tuning job until the report is stored, `get_prompt_run_status` does not say whether a worker is at work on the run. Neither answer shows that or when a worker session ended. One case is a known limit: the first worker's session ends while it prepares the reload job, after the create attempt is recorded and before the job exists. The new worker's reload request is then answered `ambiguous` and the reload is not submitted again. The new worker waits a fixed time for the reload to become observable and then ends the run as a held run: the response action is `input_admission_held`. The message begins with `Model input was held at the admission boundary. The run's stored record shows a request to create the reload job <reload> and no such job; the runtime does not send that request again, so the tuned model from the fine-tuning job <fine-tune> was not reloaded, nothing was generated or evaluated, and the output of the fine-tuning job stays stored under that job.`, where `<reload>` and `<fine-tune>` are the names of the two jobs and the only values it shows, and it ends with the runtime recovery record. `get_prompt_run_status` then answers `run_state` `ended`. A second limit begins when a new worker records the start of its continuation in the run's stored record, which it does after it has claimed the run. While a new worker restores the run, it answers further requests that reach it with `restoring`. That answer does not end the callback Lambda's retries. After the worker restores and claims the run, it begins to answer further requests that reach it with `continuing`. It then records the start of its continuation. The `continuing` answer ends the callback Lambda's retries. If the worker is lost before it records that start, the next new worker can take the run over in the same way, even if the lost worker had already claimed the run. If the worker is lost after it has given the `continuing` answer and before it records that start, the callback Lambda sends no further request for the run. A `resume_prompt_run` request from a client then lets the next new worker take the run over. If a new worker is lost after it records that start, the run is not continued. A later `resume_prompt_run` request that reaches another new worker is answered `restoring` and then `failed`. It starts nothing. If a new worker is lost after it records that start, `get_prompt_run_status` keeps answering `available` with `progress.state` `continuation_invoking` and no `run_state`, and `get_prompt_report` answers `unavailable` while no report is stored. Nothing continues the run and the output of the fine-tuning job stays stored under that job, so send the prompt again to start a new run from the beginning.

---

## ☁️ Backend selection & live-AWS setup

The whole point of the seam is that **the same flow runs against local or managed compute with
no code change**. The quickstart's `scripts/setup.sh` path establishes the validated AWS
profile and region, deploys the managed resources, and leaves the CLI/TUI configured for the
next launch. Advanced adapter pins remain available through the documented `.env` selectors;
they do not require a separate installation or activation flow.

The portability is an executable test, not an assertion: `BedrockFineTuneBackend` (Training)
and `BedrockHostedBackend` (Deployment) are genuine third adapters selectable with
`TRAINING_BACKEND=bedrock` / `DEPLOYMENT_BACKEND=bedrock`, returning the **same** domain
`JobHandle`/`EndpointRef` shapes the flow already consumes.

**Cost / approval guardrails against runaway spend.** Spend/irreversible flows route through `plan_approve_execute` (Plan-Mode preview + approval prompt); the `cost_ceiling_hook` (a `PreToolUse` guardrail) **fail-closes** a hard budget breach and warns+confirms a soft ceiling; per-backend least-privilege IAM ([`backend_iam_stack.py`](infra/cdk_stacks/backend_iam_stack.py)) bounds the blast radius even if a gate is bypassed; and headless runs deny gated actions unless explicitly allowlisted. The default infrastructure also includes a NAT gateway and VPC endpoints, which can incur charges while no experiment is running.

A no-credentials checkout never provisions anything by itself.

---

## 🚀 Deploy the AWS infrastructure (one-click)

The managed backends above read their account-scoped inputs (lake bucket, guardrail id,
VPC/subnets, model-package group, …) from SSM `/<deployment-prefix>/*` parameters that a small set of **AWS
CDK** stacks under [`infra/`](infra) publish. Two config-first scripts make standing that
infrastructure up — and tearing it fully back down — a single command each:

- [`scripts/setup.sh`](scripts/setup.sh) — **one-click deploy** and the authoritative setup path.
- [`scripts/teardown.sh`](scripts/teardown.sh) — **one-click teardown** of the exact owned resources recorded by setup.

Both source [`scripts/lib/deploy_common.sh`](scripts/lib/deploy_common.sh) so their config
resolution, AWS environment, and the **account safety gate** cannot drift.

> **Cost & safety.** These stacks create **real, billable** AWS resources (a NAT gateway, KMS
> CMKs, S3, a CloudTrail, VPC endpoints, …). Select the account, permissions and budget
> appropriate for your use. Before any mutation, both scripts run an **account safety gate** that aborts
> unless `aws sts get-caller-identity` **exactly** equals the configured `AMLAS_AWS_ACCOUNT_ID`.

What `setup.sh` does, in order (all teed to `output/deploy/logs/setup-<timestamp>.log`):
load `.env` → resolve profile/account/region (explicit flags override `.env`) → check the AWS CLI
prerequisite and live account identity → prepare dependencies → persist validated local selectors →
check service and model metadata → create or update the Tavily secret → bootstrap CDK when needed →
synthesize and deploy the selected stack set → verify and print the resulting status.
The local CLI/TUI keeps the validated profile and region even if a later deploy phase fails.
Managed runtimes use their IAM role rather than the developer's local named profile.

For automation, select the destination explicitly:

```bash
scripts/setup.sh --yes --profile "<YOUR_AWS_PROFILE>" \
  --account-id "<YOUR_AWS_ACCOUNT_ID>" --region "<YOUR_AWS_REGION>" --preflight-only
```

`--preflight-only` makes read-only identity, service, and model metadata checks. It does not
prove model invocation permission, available capacity, or application execution. It also verifies
local CLI API-shape support for the selected runtime; upgrade the AWS CLI when those fields are
missing, or use `--skip-agent-runtime` when you do not need that feature. Replace the
placeholders with your selected account settings; omit `--preflight-only` when
ready to deploy. Use `--skip-harness` when you do not need HarnessStack.

**Account safety gate behavior** — if the live account is missing or ≠ your configured
`AMLAS_AWS_ACCOUNT_ID`, the run aborts loudly **before dependency installation or AWS writes**:

```text
===== ACCOUNT SAFETY GATE =====
[ERROR] ACCOUNT MISMATCH — refusing to proceed.
[ERROR]   expected account: <EXPECTED_ACCOUNT_ID>
[ERROR]   actual account:   <ACTUAL_ACCOUNT_ID>  (profile=some-other-profile)
[ERROR] Safety gate FAILED — wrong account. No AWS resources were changed.
```

**`setup.sh` flags:** `--profile NAME`, `--account-id ACCOUNT`, `--region REGION`,
`--runtime-name NAME`, `--runtime-role-name NAME`, `--deployment-prefix PREFIX`,
`--ask-tavily-key`,
`--yes`/`--non-interactive`, `--skip-deps`, `--skip-bootstrap`, `--preflight-only`,
`--synth-only`, `--skip-harness`, `--skip-agent-runtime`, `--agent-runtime-only`, and `--help`.
`--synth-only` prepares local config, dependencies, logs, and CDK output; it skips Tavily secret
writes, bootstrap, deployment, image publication, and managed-runtime creation.
The setup flags select different scopes; `--synth-only` and `--preflight-only` cannot be combined.
Run `scripts/setup.sh --help` for restrictions. Runtime deployment pins its discovered platform,
enforces MMDSv2, verifies the requested configuration and runtime version, and waits
for the service-managed DEFAULT endpoint to report that live version before publishing its ARN. Set `AGENTCORE_PLATFORM_VERSION` only when selecting a
supported alternative platform. Failed operations or readiness checks return nonzero.

Use `--runtime-name` and `--runtime-role-name` to select the managed runtime and its execution
role; explicit flags override their environment or `.env` settings. Runtime names start with a
letter and contain only letters, digits, and underscores (up to 48 characters). Role names use
IAM role-name characters (up to 64). The default execution role is `<deployment-prefix>-runtime-exec-<region>`.
An existing selected role is reused only if its trust and inline policy match the requested
deployment. A mismatch fails without changing either policy; select a distinct role name or
have its owner reconcile the role explicitly before retrying. This preserves historical roles
when installing in a second Region.

### Installation prerequisites and host preparation

Start with a repository checkout, outbound HTTPS access, and an authenticated AWS
identity for your selected account. Use an EC2 instance role or your normal
short-lived AWS profile. An EC2 role supplies credentials automatically;
no copied operator credentials or persistent passwords are required. Git and
repository access are prerequisites for obtaining this checkout.

On Amazon Linux 2023 with authorized noninteractive sudo, run:

```bash
./scripts/setup.sh --yes --account-id <YOUR_ACCOUNT_ID> --region <YOUR_REGION>
```

The entrypoint verifies the selected account before host preparation and cloud
writes. It prepares Node.js/npm, Docker/buildx, CMake/compiler tools, Python 3.11,
uv and CDK through the checked-in host helper, using a writable tool/cache
workspace. It preserves a compatible AWS CLI and checks the required runtime API
fields. Docker access uses the existing daemon or a scoped sudo client wrapper.

Use `--profile <YOUR_PROFILE>` when selecting a named AWS profile. Select the
Region deliberately; there is no deployment Region default. For an isolated
installation alongside existing resources, add
`--deployment-prefix <YOUR_LOWERCASE_PREFIX>` (maximum 24 characters). The prefix
selects separate stack, IAM, storage, registry and configuration names. The
legacy default is `amlas`.

The AWS identity must allow the normal CDK bootstrap/deployment workflow and
service/model metadata reads, image publication, runtime operations and passing
the selected execution roles. The bootstrap CloudFormation execution role must
allow both creation and deletion of the deployed resources, including IAM.
Runtime execution roles created by setup are managed by a CloudFormation stack;
existing compatible execution roles are preserved.

The default security stack needs a CloudTrail trail slot in the selected Region.
Setup checks the fixed five-trail limit, including shadow trails, before cloud
writes. At capacity, retire only an explicitly authorized obsolete project trail
or select a target with room. Setup never deletes existing trails or
requests a quota increase automatically.

Amazon Linux 2 is not an automatic native installation target because its old
glibc cannot run the supported Node toolchain. Use an AL2023 test/development
host or a documented compatible container environment. Other platforms must
satisfy the helper's prerequisite diagnostics before setup; a failed check does
not authorize cloud deployment. Inspect without installing:

```bash
bash scripts/lib/prepare_host.sh --check
```

### Setup configuration

`.env` supplies persisted configuration. On first run, `setup.sh` creates it from
[`.env.example`](.env.example) and prompts for missing values. Explicit selector flags win over
shell and `.env` settings. Region lookup then uses the selected profile's local AWS config;
there is no built-in deployment region. `--yes` requires usable configured values without prompts.
The setup keys are:

| `.env` key | Purpose | Default | Req? |
|---|---|---|---|
| `AMLAS_AWS_ACCOUNT_ID` | The target account the **safety gate** asserts against (`sts get-caller-identity` must equal it) | *(none — fails loud)* | **REQUIRED** |
| `AWS_PROFILE` (or `AMLAS_AWS_PROFILE`) | Local AWS CLI profile that maps to that account; **headless preferred** (see Profiles) | standard credential chain or prompt | optional |
| `AWS_REGION` (or `AMLAS_AWS_REGION`) | Region for every `aws`/`cdk` call; service and model metadata are checked here | selected profile, then prompt | **REQUIRED** |
| `AGENTCORE_RUNTIME_NAME` | Managed AgentCore runtime name | selected deployment prefix, with hyphens converted to underscores | optional |
| `AGENTCORE_EXEC_ROLE_NAME` | IAM role for the selected runtime; existing policies must match | `<deployment-prefix>-runtime-exec-<region>` | optional |
| `AMLAS_DEPLOYMENT_PREFIX` | Isolated physical resource namespace; up to 24 lowercase characters | `amlas` | optional |
| `AMLAS_SSM_PREFIX` | Configuration path for the selected installation | `/<deployment-prefix>` | optional |
| `TAVILY_SECRET_ID` | Secrets Manager secret **id** that `SecretsStack` imports | `<deployment-prefix>/tavily-api-key` | optional |
| `AMLAS_TAVILY_API_KEY` | Optional hidden setup input; use the prompt rather than putting the value in `.env` | *(blank ⇒ no-key research)* | optional |
| `AMLAS_KMS_KEY_ARN` | BYO CMK ARN — **must stay EMPTY** so CDK mints a per-stack rotation-enabled CMK (the secure default) | *(empty)* | **leave empty** |
| `AMLAS_ENV` | `dev`/`prod`; `prod` flips the data stacks to `RemovalPolicy.RETAIN` | `dev` | optional |

> **Why `AMLAS_KMS_KEY_ARN` must stay EMPTY (FIX-08 / F15).** `.env.example` deliberately ships
> this key **empty**. If an ARN-shaped *placeholder* reaches `.env`, the CDK app could import
> that fake ARN as a BYO key — no real CMK is minted and
> `DetectionsStack` fails CFN `KmsKeyId` validation (this exact bug broke the first deploy).
> Leave it empty unless you set it to a **real, existing** `arn:aws:kms:` value;
> [`infra/app.py`](infra/app.py) additionally rejects any value containing `<` or not starting
> with `arn:aws:kms:` and falls back to the per-stack CMK.

### Optional research access

Tavily is optional. Interactive setup asks for a key with terminal echo disabled;
leave it blank to use no-key research. To request that one prompt while keeping
other defaults, add `--ask-tavily-key` to the setup command. Existing configured
secret values are preserved unless you supply a replacement. The key is sent
through stdin to Secrets Manager and is not stored by setup in `.env`, source,
command arguments or logs.

No-key operation keeps the free research sources and tries rate-limited keyless
Tavily Search. Set `AMLAS_TAVILY_KEYLESS=false` to disable that optional source.
When search is unavailable, provide public source URLs to `research_fetch_urls`
or the `urls` argument of `research_search`. Retrieval covers only supplied URLs:
at most three pages, 256 KiB per page, 15 seconds total and three validated
redirects, with no discovered-link crawl. Private/metadata addresses and URL
userinfo are rejected. Retrieved text is untrusted source data and does not
authorize tool actions. Failed sources and missing URL seeds remain explicit
coverage limits. Retrieved text is a bounded 20,000-character excerpt; each page
reports returned and available text lengths and marks truncated content as partial.

The optional secret is imported by `SecretsStack`. To configure or replace it later,
rerun setup with `--ask-tavily-key`; setup sends the value through stdin and preserves
an existing configured value when no replacement is supplied.

### What gets deployed

`setup.sh` deploys these 9 stacks by default, in dependency order (from
[`scripts/lib/deploy_common.sh`](scripts/lib/deploy_common.sh)) — **never `cdk deploy --all`**
(`RuntimeStack` collides with `AsyncTrainingStack` on fixed-name resources and needs an
out-of-band image; `BackendIamStack` is synth-only — both are intentionally excluded).
`--skip-harness` removes HarnessStack from synthesis, preflight, deployment, and verification:

| # | Stack | Provides |
|---|---|---|
| 1 | `AgentCoreRuntimeStack` | ECR repo `amlas-runtime` for the runtime image + `/amlas/runtime-ecr-uri` |
| 2 | `LakeStack` | Medallion S3 lake (`amlas-lake-<acct>-<region>`, own CMK) + Glue DB + `/amlas/lake-*` |
| 3 | `ModelRegistryStack` | Governed SageMaker Model Registry group `amlas-models` |
| 4 | `SecretsStack` | Imports the Tavily secret + publishes `/amlas/tavily-secret-id` |
| 5 | `AsyncTrainingStack` | Async-training plane: session bucket, DDB `amlas-training-jobs`, SageMaker exec role, callback Lambda |
| 6 | `NetworkStack` | PrivateLink VPC + interface/gateway endpoints (+ 1 NAT) + `/amlas/vpc-id` |
| 7 | `DetectionsStack` | CloudTrail security detections: trail bucket (own CMK), alarms, SNS |
| 8 | `GuardrailStack` | Bedrock Guardrail (`amlas-guardrail`) + `/amlas/guardrail-*` |
| 9 | `HarnessStack` | Managed AgentCore harnesses and their SSM discovery parameters |

The table shows names for the default `amlas` prefix. A selected
`--deployment-prefix` changes physical stack/resource names and the SSM path
while retaining the nine logical stack selections.

**Bootstrap runs automatically.** A fresh account needs `cdk bootstrap` first; `setup.sh` does
it for you (STEP 8) and **skips** it when the `/cdk-bootstrap/hnb659fds/version` SSM parameter
already exists — so you never run `cdk bootstrap` by hand.

### Verify the deploy

`setup.sh` prints per-stack status and the selected SSM namespace at the end.
Use the same profile, Region and prefix to inspect the installation independently:

```bash
# Check the selected installation stacks for CREATE_COMPLETE / UPDATE_COMPLETE:
aws cloudformation list-stacks --profile "$AWS_PROFILE" --region "$AWS_REGION" \
  --query "StackSummaries[?StackStatus=='CREATE_COMPLETE'||StackStatus=='UPDATE_COMPLETE'].StackName"

# Read the configuration path selected by setup (default /amlas):
aws ssm get-parameters-by-path --path "${AMLAS_SSM_PREFIX:-/amlas}" --recursive --profile "$AWS_PROFILE" --region "$AWS_REGION" \
  --query "Parameters[].[Name,Value]" --output text
```

### Developer verification

Developer verification uses a separate environment; it is not required to run
the installed application. A new shell must activate the tools installed by the
checked-in host helper; setup activates them only in its own process. From the
verified checkout, use the existing activation seam (no package installation or
global shell-profile change):

```bash
source scripts/lib/prepare_host.sh
_amlas_host_configure_paths
command -v uv node npm docker
```

Keep TMPDIR and caches in the dedicated temporary workspace outside the checkout.
Select a separate verifier path and prepare the declared locked dependencies:

```bash
UV_PROJECT_ENVIRONMENT=<VERIFY_ENV_PATH> uv sync --frozen \
  --extra dev --extra cdk --extra agents --extra runtime-cpu
UV_PROJECT_ENVIRONMENT=<VERIFY_ENV_PATH> uv run --frozen --no-sync python -m pytest tests
```

### Teardown

Setup records its owned resources in `output/deploy/deployment-manifest.json`.
Retain the manifest and preview the exact installation before cleanup:

```bash
scripts/teardown.sh --manifest output/deploy/deployment-manifest.json --dry-run
scripts/teardown.sh --manifest output/deploy/deployment-manifest.json --yes
```

Cleanup validates recorded native identities and ownership tags, stops recorded
runtime sessions, removes the managed runtime and its auxiliary role stack,
deletes the selected stacks in reverse order, and removes exact owned retained
resources. Pre-existing/shared resources and the CDK bootstrap are preserved;
`--nuke-bootstrap` is rejected. A resource-name prefix alone cannot authorize deletion.

KMS requires at least seven days before deletion. Pending key deletion is reported
separately from confirmed resource absence. Prerequisite, synthesis and image checks
also remain distinct from a successful managed experiment.

### Profiles (headless vs SSO)

Use a **headless** profile (credential-process / credential-helper — no browser) for automation:
it lets `setup.sh --yes` run unattended. An interactive **SSO** profile also works for a manual
run. In either case, the profile must map to the configured target account; `setup.sh` verifies
that identity before making any mutation.

The safety gate protects every profile choice: deployment aborts unless the live
account equals the configured account.

## 📁 Project layout

```
AMLAS--sample-ml-engineering-agent-swarm/     # repo root (distribution: agentic-ml-lifecycle-automation-surface)
├── pyproject.toml                 # build, dependencies, and console scripts
├── LICENSE  NOTICE                # MIT-0 + attribution
├── .agenticml.yaml.example        # project memory
├── .env.example                   # shared-base env + *_BACKEND selectors
├── .env.{agentcore,swarm,tui}.example   # per-layer overlays
├── bin/{amlas,amlas-ui}           # canonical CLI/TUI launchers
│
├── src/amlas/
│   ├── backends/                  # THE SEAM — ports & adapters
│   │   ├── ports.py               #   the 25 Protocol ports + ALL_PORTS + port_key
│   │   ├── types.py               #   domain value types (JobHandle, ModelRef, …)
│   │   ├── registry.py            #   BackendRegistry.resolve(port, steering, scale, budget)
│   │   └── adapters/              #   per-port adapters (sagemaker / local / bedrock_alt / …)
│   ├── control_plane/             # NL→tool-call control plane (11 modules)
│   │   ├── capability.py          #   invoke_capability — the single funnel
│   │   ├── approvals.py plan_mode.py guardrails.py   # safe-by-default gates
│   │   └── traceability.py cost_governance.py mcp_bridge.py …
│   ├── flows/                     # the 21 opinionated flows (flow_id → Flow + run_<id>)
│   ├── leads/  subagents/         # the 7 Lead agents + the specialist subagent swarm
│   ├── tools/                     # @tool fns (flat backend-neutral modules + 6 subpackages: data_quality/impute/synth/mlops/lake/research)
│   ├── arbiter/                   # the deterministic Arbiter (EvaluationBackend default)
│   ├── data_eng/                  # the SteeringProfile dial + data-engineering logic
│   ├── config/                    # externalized SSM/env config + back-compat seam
│   ├── cli/ tui/                  # the CLI (10 groups in cli/commands/) + the Textual TUI (9 panes)
│   └── pipeline/ evaluation/ knowledge/ memory/ telemetry/ cloud/ …
│
├── infra/                         # CDK IaC: app.py (the app entry) + cdk_stacks/ (lake, registry, runtime, per-backend IAM, …)
├── scripts/                       # setup/teardown entry points + private runtime helpers
├── prompts/                       # runtime agent prompts
├── specs/                         # one example ML specification
└── data/                          # local datasets (ignored; supply your own)
```

---

## 🔐 Security

Please **do not** open public issues for security vulnerabilities. See
[`SECURITY.md`](SECURITY.md) for reporting guidance and the project security posture.

See the [sample-code notice at the top of this README](#agentic-ml-engineering) for deployment responsibilities.

## 📄 License & attribution

Licensed under the **MIT No Attribution License (MIT-0)** — see [`LICENSE`](LICENSE). Attribution for prompt/pattern inspirations (no third-party source is vendored or redistributed) is recorded in [`NOTICE`](NOTICE), and includes ml-ralph (Apache-2.0), MetaGPT (MIT), AutoKaggle, mle-bench (MIT), and the research works R&D-Agent (arXiv:2505.14738), MLE-STAR (arXiv:2506.15692), and CAAFE (arXiv:2305.03403). Canonical AWS Strands + Bedrock AgentCore integration patterns follow the published aws-samples conventions.
