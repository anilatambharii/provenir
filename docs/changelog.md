# Changelog

All notable changes to Provenir are documented here.

---

## v0.8.0 — Supply-Chain, Corpus, and Regulatory Trust (2026)

Extends the trust layer from the training run to everything around it: the
model artifact, the retrieval corpus, the fine-tuning chain, and the regulatory
paperwork. v0.7.0 was not released separately; its work ships here.

### Promotion gate (`provenir.governance.promotion_gate`)

`PromotionGate(...)` evaluates a `ModelPassport` against a configurable set of
checks before promotion to a target stage: supply-chain scan, retraction, PII,
contamination, signing, and validity windows. Every check is opt-in; a gate
with defaults always passes. `evaluate()` returns a `PromotionResult` with
per-check `PromotionCheck` entries; `load_and_gate()` raises `PromotionBlocked`.

New CLI command: **`provenir gate promote`**.

### RAG corpus trust (`provenir.governance.rag_corpus`)

`RAGCorpusScanner.scan(path)` checks a retrieval corpus for PII, retracted DOIs,
and train/RAG overlap (SHA-256 content hashing). The result rolls up into a
`CorpusComponent` for the BOM; `gate_rag_corpus()` raises `RAGCorpusBlocked`
on protected stages.

New CLI command: **`provenir rag-corpus scan`**.

### Retraction monitor (`provenir.governance.retraction`)

`RetractionMonitor.check(dois)` flags training-corpus DOIs found in a
known-retracted set. The `RetractionComponent` is signed into the BOM;
`gate_retraction()` raises `RetractionBlocked` on protected stages.

New CLI command: **`provenir retraction check`**.

### Hub passport verifier (`provenir.governance.hub_verify`)

`HubPassportVerifier` / `verify_model_dir()` recompute a composite hash over a
model directory's weight files (`.bin`, `.safetensors`, `.pt`, `.ckpt`,
`.gguf`) and compare it to the BOM embedded in the stored passport.

New CLI command: **`provenir passport verify-hub`**.

### Fine-tune lineage signing (`provenir.governance.lineage`)

`link_parent()` records the parent BOM's content hash in
`parent_passport_hash`. Because that field is inside the signed content, the
chain (base → SFT → RLHF → adapter → production) is tamper-evident;
`LineageVerifier` walks and checks it.

New CLI command: **`provenir lineage show`**.

### DSSE signing and SBOM export

- `provenir.governance.sigstore_signing`: `sign_dsse()` / `verify_dsse()` wrap
  passports in a DSSE envelope (offline HMAC-SHA256 variant; optional
  Sigstore/Rekor submission). CLI: **`provenir passport sign-dsse`**.
- `provenir.governance.export`: `export_passport()` emits CycloneDX 1.5 or
  SPDX 3.0 JSON, stdlib only. CLI: **`provenir passport export`**.

### Regulation-as-code evidence (`provenir.governance.regulation`)

`RegulationGenerator` turns a signed passport into an EU AI Act Art. 53 /
Annex XII training-data summary, an Annex IV technical-documentation skeleton,
and a coverage report. No value is fabricated: anything the BOM can't supply is
marked `MISSING` with a note on what to provide. Evidence generation is a
documentation aid, not a compliance determination.

New CLI commands: **`provenir regulation art53 | annex-iv | fda-pccp | nist-rmf`**.

### Acquisition package (`provenir.governance.acquisition`)

`generate_acquisition_package()` bundles the passport, scan, regulatory
evidence, reward validity, contamination, reproducibility, retraction, and
lineage results into one signed due-diligence package.

New CLI command: **`provenir export acquisition-package`**.

### RLVR diagnostics (`provenir.environments`)

- `reward_validity`: `RewardValidityHarness` runs short ablations under
  degenerate reward controls (random, constant, format-only, length, …) to test
  whether gains come from the reward or from pre-trained priors.
  `gate_reward_validity()` raises `RewardValidityBlocked`.
  CLI: **`provenir reward-validity`**.
- `tim`: `TIMDetector` measures KL divergence between training-time and
  inference-time log-probs on held-out probes to flag training–inference
  mismatch. `gate_tim()` raises `TIMBlocked`. CLI: **`provenir tim-check`**.

### REST API and dashboard

- `src/provenir/server/app.py`: new endpoints `/scan`, `/passport/load`,
  `/passport/verify`, `/gate/promote`, `/rag-corpus/scan`, `/retraction/check`,
  `/regulation`. Pydantic models moved to module level (fixes Pydantic v2
  ForwardRef resolution).
- `src/provenir/server/static/dashboard.html`: single-page dashboard covering
  the trust primitives.

### Supply-chain scanner (`provenir.governance.scan`)

`ModelScanner.scan(path)` inspects every file under a model directory for seven
threat classes — **pickle_reduce**, **scanner_evasion**, **chat_template_exec**,
**keras_lambda**, **weight_format**, **namespace_pin**, and **embedded_secret** —
using stdlib only (`pickletools`, `zipfile`, `struct`, `re`, `json`). Nothing is
executed or deserialised; any parse error is itself a `high`-severity finding
(fail-closed). Returns a `ScanReport` with deterministic `content_hash()` and
`to_dict()` for embedding in a passport.

`scan_gate(report)` raises `ScanBlocked` if the report is unsafe (`critical` or
`high` findings). Mirrors `reliability.gate_promotion`; `allow_severities` can
downgrade specific severity levels for non-production environments.

`ScanComponent.from_report(report)` captures the scan verdict into a BOM
component. `ModelBOM` gains an additive, defaulted `scan: ScanComponent | None`
field; `risk_flags()` adds `"unsafe_model_scan"` when `scan.unsafe`. Because
`canonical_json` feeds the passport signature, **the scan verdict is inside the
signed envelope** — a clean passport cannot be signed over a dirty model.

New CLI command: **`provenir scan <path> [--json out.json]`** — exits `1` when
unsafe. Supports EU AI Act Art. 15 (cybersecurity/robustness) and OWASP LLM03/LLM05.

### Test suite

- 1,516 tests total, with new suites for every module in this release
  (including 20+ in `tests/test_scan.py`).
- ruff + mypy --strict clean, zero breaking changes.

---

## v0.6.0 — Verifier-Reliability Harness (2026)

Verifier reliability as a first-class trust primitive for RLVR.

### Verifier-reliability harness (`provenir.environments.reliability`)

`ReliabilityHarness.evaluate(verifier, probes)` stress-tests any `Verifier`
across six failure modes — **consistency**, **invariance**, **sensitivity**,
**gameability**, **monotonicity**, and **boundary** — and returns a
`ReliabilityReport` with per-mode scores, an overall weighted score, a
`hard_fail` flag (set when sensitivity or gameability is violated), and a
full outcome log.

`gate_promotion(report, stage)` blocks promotion to protected stages
(`"production"`, `"prod"`, `"release"`) when the verifier fails; raises
`PromotionBlocked` with a human-readable reason. Mirrors the enterprise
pattern of requiring a validated artifact before model registration.

New CLI command: **`provenir verify-reliability --verifier <name> --probes <file.jsonl> [--stage production] [--output report.json]`**

The report embeds cleanly in a Model Passport, so adversarial testing results
travel with every promoted artifact. Supports EU AI Act Art. 15 (accuracy /
robustness) and Art. 55(1)(a) (documented adversarial testing).

### Test suite

- 32 new tests in `tests/test_reliability.py` — all passing.
- ruff + mypy --strict clean, zero breaking changes.

---

## v0.5.0 — Observability, Alerts, and Passport Hub Push (2026)

Operational completeness: run reports, webhook alerts, and passport-signed Hub pushes.
**1 153 tests, all passing.**

### Run Report (`provenir.report`)

`RunReport.from_run_dir(path)` reads the JSON artifacts written by any `ProvenirRun` and
produces a **self-contained HTML report** — health badge, eval table, reward-hacking signals
by category, lineage nodes, and full flight-recorder summary — with no additional
dependencies beyond the stdlib.  `RunReport.from_run(run)` builds the same report directly
from a live `ProvenirRun` object without touching disk.

New CLI command: **`provenir report <run_dir> [--output report.html]`**

### Webhook / Slack alerts (`provenir.alerts`)

`AlertConfig` + `Alerter` fire JSON POST payloads to any HTTP endpoint (Slack incoming
webhooks, PagerDuty, generic HTTP) using **stdlib `urllib.request` only** — no new package
dependencies.  All network errors are caught and suppressed so alerting can never crash a
training run.

Wire into any run with three `TrackingConfig` fields:

```python
with provenir.track(
    "my-run",
    alert_webhook_url="https://hooks.slack.com/...",
    alert_on_anomaly=True,
    alert_on_hacking=True,
) as run:
    ...
```

Alerts fire immediately on each flight-recorder anomaly (severity-gated via
`AlertConfig.min_severity`) and on batch hacking detection at finalization.
`run.alerter.fired` exposes fired alerts for testing without a real URL.

### Hub → Passport push (`provenir.adapters.hub`)

`HubClient.push_with_passport(adapter_path, config, passport_json)` writes
`provenir_passport.json` and `provenir_passport.md` alongside the adapter before uploading,
so the signed attestation travels with every model pushed to HuggingFace Hub.

New CLI flag: **`provenir hub push <adapter> <repo> --passport <passport.json>`**

### Interactive dashboard (`dashboard/`)

A **Streamlit demo app** (`streamlit run dashboard/app.py`) that imports Provenir and
demonstrates every feature interactively with sample datasets — run tracking, contamination
firewall, reward-hacking detection, RL flight recorder, Loop Doctor, Model Passport, Lineage
DAG, agentic environments, and RH-Bench (if the local private module is present).

### Test suite

- **1 153 tests** — all passing on Python 3.11 and 3.12.
- ruff + mypy --strict clean.

---

## v0.4.0 — Loop Doctor + Agentic Environments (2026)

Two features that make the loops *intelligent* and unlock agentic post-training.

### The Loop Doctor (`provenir.loop`)

When a training loop stalls, "it's not working" is useless. The Loop Doctor does
**differential diagnosis** over Provenir's trust signals and attributes the stall
to one of four causes — and only Provenir can, because it already produces all
four signals:

- **eval** — the eval is contaminated, so the metrics are lying (checked first);
- **reward** — the reward is being gamed (reward hacking);
- **algorithm** — the optimization is unstable (entropy/advantage/KL collapse),
  with a concrete fix per anomaly;
- **data** — the model has plateaued for lack of sufficient or fresh data.

When the verdict is *data*, it emits a concrete, human-facing **`DataRequest`**
(which slices, how many examples, how recent) — turning "give me more data" into
an actionable ask. `LoopController` maps the diagnosis to the next action
(`clean_eval` / `fix_reward` / `stabilize` / `collect_data` / `continue`).
`SliceAnalyzer` localizes failures to specific data slices. New CLI:
`provenir diagnose <reward_history...>`.

### Agentic environments (`provenir.environments.agentic`, `.tasks`)

Stateful, multi-turn, **tool-use environments** with verifiable rewards —
"environments" are the acknowledged #1 RL bottleneck of 2026.

- **`ToolEnvironment`** — an OpenEnv-compatible multi-turn env: the agent calls
  tools (JSON tool-calls) that read/write shared episode state, then submits a
  final answer verified by any Provenir `Verifier`.
- **`EpisodeRunner`** + **`AgentPolicy`** — run a policy against an environment
  to a terminal reward; `StubAgentPolicy` for deterministic tests.
- **Multi-turn credit assignment** (`assign_credit`, `CreditConfig`) — spread a
  terminal reward across turns (`last_turn` / `uniform` / `discounted`),
  addressing the sparse "reward only on the last token" problem.
- **`AGENTIC_TASK_REGISTRY`** — shareable, discoverable tasks (`lookup`,
  `calculator`) demonstrating the "environments hub" pattern, with a `safe_eval`
  that never calls `eval`.

### Test Suite

- 1000+ tests, all passing. `ruff` + `mypy --strict` + `pytest` + `mkdocs --strict`.

---

## v0.3.1 (2026)

Follow-up to the Trust Layer release.

- **Real GRPO reference learner** (`provenir.train.grpo_learner`): a
  self-contained, dependency-free `TabularGRPOLearner` that implements the
  actual GRPO update — group-relative advantages + softmax policy-gradient
  ascent — and provably maximizes a verifiable reward (tested end to end). It is
  the reference that proves the RL loop learns, and it streams metrics to the
  flight recorder.
- **Pluggable update seam**: `PolicyUpdater` protocol + `GRPOUpdater` /
  `NoOpUpdater`. `RLOrchestrator` now accepts an optional `updater` so its
  gradient seam reports genuine advantage/gradient statistics.
- **TRL production path**: `TRLGRPOAdapter` wraps a Provenir `Verifier` as a
  TRL-compatible reward function and delegates the real LLM policy-gradient step
  to `trl.GRPOTrainer` (requires `pip install 'provenir[train]'`). The reward
  function and availability check work without TRL installed.
- **Docs accuracy pass**: the Trust Layer guide's code snippets are now
  copy-paste accurate against the shipped v0.3 API.
- Test suite: 943 tests, all passing.

---

## v0.3.0 — The Trust Layer (2026)

Major release — Provenir becomes **the trust layer for model post-training**.
It orchestrates the best RL engines (verl, TRL, Unsloth) instead of
reimplementing kernels, and wraps every run with RL observability, reward
verification, contamination-safe evaluation, deterministic replay, and a
signed Model Passport. Zero breaking changes.

### Pillar A — RL Flight Recorder + reward-hacking detection

- **`provenir.observability` — RL Flight Recorder**: a "black box" for RL runs.
  Detects KL blowup/collapse, entropy collapse, response-length explosion, GRPO
  advantage collapse, reward-std collapse, reward spikes, and gradient
  explosion. RL-native observability that verl / TRL / OpenRLHF do not ship.
- **`provenir.observability` — RewardHackingDetector**: catches the #1 RL
  failure mode — length inflation, format exploits, test tampering
  (`unittest.skip` / `sys.exit(0)` / monkeypatch), verifier gaming, proxy-reward
  divergence, degenerate repetition, and advantage collapse.

### Pillar B — Contamination-safe trustworthy eval + judge calibration

- **`provenir.eval.contamination`**: contamination firewall with 13-gram,
  embedding, and exact train/eval overlap detection, plus MinHash for scale.
- **`provenir.eval.canary`**: canary-tagged private eval vaults that detect if
  a held-out set leaks into training.
- **`provenir.eval.judge_calibration`**: measures LLM-judge position bias,
  self-consistency, and flip-rate. Adds `DebiasedJudge` (evaluates both
  orderings) and `EnsembleJudge` (majority vote).

### Pillar C — Verifiable-reward environments + GRPO/DAPO/GSPO orchestration

- **`provenir.environments`**: sandboxed, hack-resistant reward functions for
  RLVR behind an OpenEnv-compatible `Environment` protocol — `ExactAnswerVerifier`,
  `MathVerifier`, `RegexFormatVerifier`, `JSONSchemaVerifier`, `ToolCallVerifier`,
  `ContainsVerifier`, `CompositeVerifier`, and a `CodeVerifier` with a
  `PythonSandbox` (subprocess isolation + reward-hacking detection).
- **`provenir.train.rl`**: GRPO + DAPO (decoupled clip + dynamic sampling,
  ByteDance) + GSPO (sequence-level, stabilizes MoE, Qwen) configs, plus a real
  `RLOrchestrator` loop (rollout → verify → reward → flight recorder → hacking
  detector → eval gate; gradient step delegates to a backend).
- **`provenir.train.backends.adapters`**: backend-agnostic adapters wrapping
  verl / TRL / Unsloth with capability detection + a `BackendSelector` that
  auto-routes by scale tier.
- **`provenir.train.rl_eval_gate`**: fuses contamination-safety + regression +
  reward-hacking into one loop guard that halts a run before it wastes GPU
  budget.

### Pillar D — Deterministic replay + lineage DAG + signed Model Passport

- **`provenir.provenance`**: content-addressed environment fingerprint,
  kernel-determinism flags, a lineage DAG (dataset → run → adapter → eval →
  merge), and a `ReplayEngine`. Maps to EU AI Act Article 12 (tamper-proof
  audit trails + model lineage, enforced Aug 2, 2026).
- **`provenir.governance.bom`**: a portable Bill-of-Materials of what data +
  code + evals + config produced a model.
- **`provenir.governance.passport`**: a signed (HMAC-SHA256) Model Passport
  over the BOM with compliance risk flags (`unscanned_pii`,
  `contaminated_eval`, `unknown_license`).

### `import provenir` wrapper

- **`provenir.integrations`**: the viral 3-line substrate — drop provenance +
  trustworthy eval + reward-hacking detection + a signed passport into ANY
  training run via `with provenir.track(...) as run:`. Exposes `run.manifest`,
  `run.flight_recorder`, `run.hacking_report`, and `run.passport`.

### New CLI commands

- `provenir rl <config.yaml>` — verifiable-reward RL with the flight recorder
  (`--algorithm grpo|dapo|gspo`, `--verifier exact_answer|math|contains`).
- `provenir contamination <train.jsonl> <eval.jsonl>` — train/eval overlap check.
- `provenir passport show|verify <passport.json>` — inspect / verify a signed
  Model Passport.

### Test Suite

- 909 tests — all passing.
- CI: ruff + mypy (strict) + pytest on Python 3.11 and 3.12.

---

## v0.2.0 (2025)

Major release — acquisition-grade feature set. Full parity with and significant
extension beyond Axolotl, TRL, and Unsloth in the orchestration and evaluation
layers.

### New Features

**Training**
- TRL backend: SFT, DPO, LoRA, QLoRA via HuggingFace TRL + PEFT
- `PEFTConfig`: LoRA, QLoRA (4-bit, 8-bit), rsLoRA scaling
- `DistributedConfig`: FSDP, DeepSpeed (stages 1/2/3), DDP
- `DPOTrainer`, `GRPOTrainer`, `PPOTrainer` algorithm classes
- `GridSweep`, `RandomSweep` for hyperparameter search
- Training observability: W&B, MLflow, TensorBoard, in-memory
- `EvalCallback`: mid-training evaluation, early stopping, regression gate
- **`RLAIFPipeline`**: AI-feedback iteration loop (judge → DPO → eval → iterate)

**Data**
- `PEFTConfig` and six prompt templates: Alpaca, ChatML, Llama3, Mistral, Phi3, RawCompletion
- `CurriculumSampler`: difficulty-based data ordering
- `SemanticDecontaminationChecker`: embedding-based decontamination (falls back to substring)
- **`RAGDataGenerator`**: document → chunk → Q&A → quality filter → dataset
- **`DataFlywheel`**: mine failures → generate variants → quality filter → augment

**Evaluation**
- RAG metrics: faithfulness, context_precision, answer_relevance
- LLM-as-Judge: `StubJudge`, `CachedJudge`, `AnthropicJudge`, `OpenAIJudge`
- **`BenchmarkEvaluator`**: MMLU, HellaSwag, ARC, TruthfulQA, Winogrande, GSM8K, HumanEval

**Adapters**
- **`ModelMerger`**: SLERP, TIES, DARE adapter merging algorithms
- **`HubClient`**: HuggingFace Hub push/pull with SHA-256 hash verification

**Infrastructure**
- **REST API server** (FastAPI): `/health`, `/jobs/train`, `/manifests`, `/eval`, `/adapters`, `/audit`
- 13 CLI commands: `train`, `eval`, `audit`, `model-card`, `reproduce`, `sweep`, `compare`, `benchmark`, `merge`, `hub push`, `hub pull`, `serve`, `rlaif`
- `CostEstimator` for pre-run budget estimation

**Governance**
- `PIIScanner`, `PIIMasker`: detect and mask PII before training
- `SecretScanner`: detect accidentally included credentials
- `ModelCardGenerator`: HuggingFace-compatible model card generation

### Test Suite
- 456 tests, 30 test modules — all passing
- CI: ruff + mypy (strict) + pytest on Python 3.11 and 3.12

---

## v0.1.0 (2024)

Initial release — reproducibility-first core.

### Features
- `RunManifest`: content-addressed run records (config hash, dataset hash, git SHA)
- `RunConfig`: YAML-based unified training configuration (Pydantic)
- `JsonlDataset`: JSONL ingestion, filtering, and provenance
- `QualityScorer`: lexical quality scoring and filtering
- `DecontaminationChecker`: substring-based train/eval overlap detection
- `DifficultyScorer`: difficulty estimation for curriculum sampling
- `AdapterRegistry`: versioned adapter lineage tracking
- Evaluation: ExactMatch, TokenF1, BLEU-4, ROUGE-L with Wilson 95% CI
- `RegressionGate`: blocks model promotion on quality regression
- Reward primitives: `ExactMatchReward`, `FormatReward`, `WeightedSumReward`, etc.
- `AuditLogger`: append-only JSONL audit trail
- `SecretScanner`: credential detection in datasets
- `CostEstimator`: pre-run token and compute cost estimation
- `PluginRegistry`: protocol-based plugin registration
- CLI: `train`, `eval`, `audit`, `model-card`, `reproduce`, `sweep`, `compare`
- StubBackend: zero-dependency testing backend
- 206 tests, 100% passing
