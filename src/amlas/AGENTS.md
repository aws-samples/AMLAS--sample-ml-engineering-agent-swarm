# src/amlas

## Purpose

Provide the shared application, agent factory and runtime invocation surfaces for Agentic Machine Learning Engineering.

## Ownership

Inherits [../AGENTS.md](../AGENTS.md); this document owns the files directly in this directory.

## Local Contracts

<!-- normal-native-report-contract:begin -->
- Selected normal prompt reports publish the exact bounded terminal conversation
  to the existing immutable versioned session S3 namespace, then append its closed
  descriptor by exact existing jobs-row CAS. Reconstructed post-worker context
  verifies the original role/table/run/SDK owner; it enrolls or claims no owner,
  lease, epoch or job. Same-content retention keeps the original winning version;
  conflicting content and unresolved publication fail explicitly after SDK cleanup.
  Passive selected-native reads verify the current row and exact S3 version/hash/
  size/bucket owner without API resume, local fallback, model, write or producer.
  Unconfigured runtime retains its local Session behavior. Report flags remain
  conversation-only with false lifecycle/quality claims; no SFT completion is
  required for an ordinary terminal conversation.
  Original prompt workers select native report applicability only from their
  source-owned context after verified enrollment acknowledgement/readback.
  An INPUT-denied unenrolled prompt returns its held response and creates no
  native report/row; its public/model response fields cannot select this choice.
  Direct retention and cold completed contexts remain native-required.
<!-- normal-native-report-contract:end -->

- Normal prompt entry captures its transport session only from the existing
  BedrockAgentCoreContext accessor, once with its derived report/session hash.
  The optional private prepare keyword is supplied only when raw SDK DATA exists;
  no public payload/header selects it and caller signature errors are never retried.
  The existing passive hash-only helper contract remains. Resume workers independently
  capture their current SDK transport/hash under copied context. Private graph UUIDs,
  policies, guards and original job identity remain unchanged; routing DATA grants
  no authentication, native permission, automatic wake or lifecycle acceptance.

- Managed normal resume uses the existing copied-context worker on the original
  run/session, with atomic busy ownership, SDK cleanup and report retention before
  worker completion. Qualified completed work invokes the retained Agent once;
  pending/refused preparation keeps its exact closed status and no final report.
  Start/heartbeat publication waits for the trusted ready-to-continue signal on
  resume; ordinary prompt behavior and current campaign qualification remain.
  Disconnect/deadline do not clear a live worker. No new goal is enrolled/replayed.

- Normal completed resume selects freshly qualified schema2 READY continuation
  DATA before snapshot loading, then wins the existing unique whole-row INVOKING
  CAS before the retained Agent is called. Stable claim tokens preserve SDK hook
  identity; stale receipts and losing contexts refuse. Legacy/started cold claims
  remain closed. Pending/refused preparation retains its status and private scope;
  arbitrary post-effect recovery, automatic wake and lifecycle proof remain separate.


- Every AgentCore invocation applies the existing idempotent `agentcore` layered
  environment before recovery/read dispatch or policy/catalog snapshots. Cold
  report/status/resume routes retain their no-model/no-producer boundaries and
  existing unavailable envelope; initialization keeps existing best-effort errors.

- Normal cold pending resume keeps the original server run/SDK namespace and
  accepts only the fresh native-bound parent/TASK handoff. Normal constructors
  preserve exact acquired/model/CASE/PREP aliases and build same-correlation
  SFT/GEN/PAIR shells. Original SFT restore is read-only and freshly qualified;
  pending mode creates no new goal, SDK task, model/tool invoke or producer.
- Every text that `_history_admission_texts` derives from the immutable captured
  prefix messages obtains current INPUT admission
  before public `Snapshot.from_dict`/`Agent.load_snapshot`. Constructor cycle and
  receipts are fresh; no saved checker/policy/witness is restored. Only absent
  TASK retains legacy observation; selected checkpoint/guard/UNKNOWN refusal is
  uniform unavailable. Private activation always unwinds before outward stream
  yield. Only the limited first consume/load is provided; invocation/report and
  broader recovery remain separate required slices.


- Wake entry activation exists only in isolated worker/API execution, never across
  outward generator yields. Consumer close/cancellation leaves no private ENTRY;
  incompatible runtime/entry factories refuse. Current qualification follows engine
  construction, precedes model dispatch, follows awaited result and precedes stream
  publication. Revocation produces refusal without exposing a conversation result.
- Explicit spec_path/spec_text precedence remains legacy when campaign extras are
  unrelated. Qualified prompt/wake share cold env/error-log/secret setup before
  policy use; setup does not authenticate callers or approve native boundaries.

- Normal API prompt processing enters the optional private campaign scope around
  the existing ChatEngine. Literal prompt and fresh typed caller policy stay on
  the normal path; no factory means unchanged legacy behavior. App daemon threads
  copy the private context, and API/error/cancellation scopes reset afterward.
  Public prompt remains exactly {prompt}; it cannot attach identity/policy/context.
- App recognizes only the existing exact nine-field private WakeHint when a
  separately qualified server runtime factory is configured. Fresh private ingress,
  protected original C+H and native observation must resolve the original prompt.
  awaiting_original never calls API/agent; verified continuation calls the same
  normal API with the original literal. Conversation response never claims native
  lifecycle/quality acceptance. Missing authentication/configuration refuses.

- `_build.py:build_agent` — Build a Strands Agent with Amlas canonical defaults.
- `_build.py` filters provider sampling/cache fields through shared model
  capabilities; explicit model overrides retain precedence over role defaults.
- `_build.py:build_agent` takes an optional `conversation_manager` (added 2026-11-12). `None` leaves the key out of
  the Agent kwargs, so the installed SDK default applies (a 40-message sliding window on the locked Strands 1.65.0, as
  on 1.42.0; `build_agent` never passes the newer `context_manager` argument, which would replace it); a named manager
  reaches `Agent` only if the installed `Agent.__init__` declares it. Only the normal-run chat backend names one
  (window 100, see `tui/chat/AGENTS.md`).
- `_build.py:context_preamble` — Compose a null-safe steering/problem PREAMBLE for a subagent system prompt (H2-6).
- [Added 2026-11-10] `_runtime_env_pack.py` is the stdlib-only, import-free codec for the
  managed runtime's 4,000-byte environment limit. `pack` folds the closed stage-pin family
  (`AMLAS_<STAGE>_IMAGE_URI`, `_SOURCE_COMMIT`, `_ADMISSION_DIGEST`, the pair launcher digest and
  the four preparation exclusions selectors) and the byte-identical canonical approved-action
  list (frozen profile `campaign_v1`, never the live closed set) into `AMLAS_RUNTIME_ENV_PACK`,
  with its sha256 in `AMLAS_RUNTIME_ENV_PACK_SHA256`. Admission digests stay literal. `unpack`
  refuses a digest mismatch, any key present both plain and packed, and any unknown version,
  stage, field or profile. `__init__.py:_initialize_environment` expands before the root `.env`
  layer, all or nothing, removes both keys, writes one stderr line
  `RUNTIME_ENV_PACK_EXPANDED keys=<n> sha256=<digest>` (no values) and refuses a pack that a `.env`
  file adds. Without a pack it changes nothing. Stage images never receive a pack: adapters pass
  their values as explicit job Environment.
- `_version.py:package_version` — Returns the package version without stating it in the source. A source checkout reads root `VERSION` and maps `N.NN` to `N.<NN as an integer>.0`. An installed package reads its own distribution metadata. A copy with neither reports `unknown`. `__init__.py` resolves `__version__` through it on first access and does no version work at import. `amlas --version` and `amlas info version` print it. It uses only the standard library.
- `_runtime_guard.py:apply_openmp_safety_guard` — Neutralise the macOS duplicate-libomp OpenMP abort (behaviour-preserving).
- `_runtime_guard.py:install_error_excepthook` — Funnel ANY uncaught exception into the centralized ``ERROR_LOG`` (process safety net).
- `api.py:preview` — Plan-Mode preview a capability from Python — build the read-only plan, run nothing.
- `api.py:run_prompt` delegates exact natural input to the normal ChatEngine.
  Caller-supplied ApprovalPolicy is trusted code input, not model-authored JSON.
- `app.py:agent_invocation` — Entry point invoked by AgentCore Runtime.
- AgentCore prompt-only invocations accept exactly a nonempty `prompt` and delegate
  its unchanged string to `api.run_prompt` with default noninteractive approval.
  Optional server-only `AMLAS_RUNTIME_APPROVED_ACTIONS` is a JSON array of closed
  coding-campaign action IDs, transported as a typed ALLOWLIST policy outside
  model input. Explicit configured actions have no automatic cost ceiling; absent
  or empty configuration grants nothing, and malformed/unrelated IDs refuse before
  the API starts. Public payload cannot configure or override this policy.
  Public payload cannot set policy, identity, backend catalogs, native grants,
  environment or session selectors. Legacy spec payloads retain their existing route.
  Prompt heartbeat/completion envelopes label typed ChatResponse data as conversation;
  assistant claims never establish training, lifecycle verification or coding quality.
  Trusted request ContextVars follow the daemon worker. Each API call constructs
  one chat engine and retains it for its privately captured original producer waiting;
  cross-invocation resume and durable stores remain separate required integration. An explicit ops deadline reports
  `outcome_unknown`; returning or disconnecting cannot prove worker/job cancellation.
- The normal prompt worker retains its existing typed response snapshot under
  the server-generated opaque `run_id` in the existing server-CWD Session store.
  Its same-worker write follows successful completion of its own SDK task and
  current entry qualification; persistence failures never mask task cleanup.
  A lock-protected set contains only active original run IDs, installed before
  worker startup. Passive reads remain unavailable even after the snapshot is
  saved until the same worker signals completion in finally and removes its ID.
  Startup refusal also removes the active ID; no completed-entry registry grows.
  `metadata.normal_prompt_report_owner` privately binds schema1 to a hash of the
  SDK session captured at prompt entry, outside the unchanged public envelope.
  The early passive `{action: "get_prompt_report", run_id: <32hex>}` branch starts
  no prompt, engine, SDK task, model or producer. Malformed or extra fields refuse;
  absent SDK context refuses. Absent, unfinished, unbound and foreign-session
  records share one unavailable result without path, owner or existence details.
  Same-session reads return the exact original typed terminal report, preserving
  held/UNKNOWN data and false lifecycle/quality flags. Other workers' busy status
  does not block a completed original. Existing local `api.resume` stays intact.
  SDK session context is not a typed caller-principal claim; actual service IAM,
  native storage writability and client retrieval need live qualification. Cold
  durability and execution resume remain separate work. Save errors log only
  closed labels, never response, session or filesystem details.
- Normal prompt workers register one SDK async task before `Thread.start` and
  complete that exact task in the actual worker finally. Startup refusal releases
  the unowned task and returns only the error type. Deadline or stream disconnect
  leaves a running worker busy until it finishes. SDK ping timestamps follow actual
  status transitions; this ownership proves neither warm continuation nor durable
  restart, managed-job cancellation, native admission or lifecycle completion.
- Caught normal worker failures publish one best-effort warning from the worker,
  independent of SSE consumer lifetime. Closed phases are `work_body` and
  `cleanup_report`; exact reviewed exception types map to fixed categories and
  other types to `Exception`. The deepest reviewed Source frame adds a fixed
  `source_label` and integer `source_line` in 1..200000; an unmapped or absent
  traceback closes to `unknown`/0. Only these labels, line and the validated opaque
  server run ID appear in rendered/structured logs, with no error message, raw
  traceback, path, response, session or private reference. Ordinary logger errors cannot replace the original
  outcome or skip SDK/task/active-set cleanup; logger-origin process control retains
  its existing propagation through worker finally. Existing status/report semantics and worker
  lifetime remain unchanged; a warning does not prove native cause or recovery.

- Owned files: `__init__.py`, `_build.py`, `_runtime_env_pack.py`, `_runtime_guard.py`, `_version.py`, `api.py`, `app.py`, `orchestrator.py`, `prompts.py`, `thesis_experiment.py`.

- api.run_prompt transparently returns the chat engine response, including closed guardrail intervention DATA when verified by the real SDK result. Guardrail action remains UNKNOWN and assessment unavailable; final text and existing execution records are preserved. This outcome is not native admission, blocked-content proof, permission, retry or ML completion. No API input/normalization or guardrail policy change is introduced.

- Normal API returns the original conversation response with closed
  `warm_model_continuation.disposition=submission_unresolved` when the exact
  original MODEL exhausts its finite UNKNOWN observation budget. It grants no
  acceptance/acquisition/native completion or retry. The actual worker exits and
  completes its existing SDK task once in finally, so worker_finished is truthful;
  known PENDING/RUNNING work retains its uncapped wait. No live invocation is
  migrated or reopened by a source update.

- An original CASE's persistent source-qualified verification/observation failure
  may close its conversation wait through the existing submission_unresolved
  disposition and explicit native outcome UNKNOWN. Exact originals/history remain
  retained with no consumption/replay/cancel. Healthy same-original observations
  reset the failure streak; this adds no overall training or runtime-age deadline.

- Normal checkpoint configuration is a private server runtime-role ARN/RoleId
  pair. Both absent preserves legacy behavior; partial/malformed selection refuses
  before model/effect dispatch. Inert run/session data is activated only within the
  original daemon worker and reset finally, never across outward stream yields.
  New exact status/recovery actions select only the server run ID under the actual
  SDK session; payload cannot add identity, policy or native selectors. A verified
  ACCEPTED pending original may be observed under fresh native and resume policy
  gates; for these reads UNKNOWN/ambiguous records remain held. These reads start
  no fresh goal, model, staging, Create, Stop or async task and write no record.
  [Changed 2026-11-27] One writer may record a submission outcome that was never
  recorded: the promotion of a prepared checkpoint at a resume. It writes ACCEPTED
  for a journal record that is CREATE_ATTEMPTED or AMBIGUOUS and holds its
  submission snapshot, once, by the journal's conditional transition, only after
  the complete restore verification found the job under the record's fixed name
  running or completed and its description holds no setting outside the recorded
  request. RESERVED and REJECTED records and records without a snapshot stay
  refused. A job that does not verify is never recorded, created again or stopped.
  The submitting worker's own TASK save records nothing. Before this change every
  record that was not ACCEPTED stayed held and such a run could not be resumed.
  That worker ends held as before, and its held report names the job and says
  what follows (`tui/chat/AGENTS.md`).
  Detail: `control_plane/AGENTS.md`. Completed-result continuation and
  automatic replacement wake remain separate required integration. The existing passive report schema and completion barrier remain
  unchanged. Enrollment alone establishes neither cold SFT recovery, automatic
  continuation nor lifecycle/quality completion; those require separate proof.

## Work Guidance

Update this contract when owned interfaces, configuration, side effects or boundaries change. Read indexed child contracts before editing their files.

## Verification

Use the root verification contract and the owning regressions for changed behavior.

## Child DOX Index

| Path | Covers |
| --- | --- |
| `arbiter/AGENTS.md` | Grade predictive results deterministically and produce acceptance reports without delegating the decision to an LLM. |
| `async_callback/AGENTS.md` | Translate managed training events into callback/job-state handling and optional runtime resumption. |
| `backends/AGENTS.md` | Define typed backend ports, domain handles and adapter resolution at the workflow-to-compute boundary. |
| `cli/AGENTS.md` | Expose the command-line application and its shared configuration/display entry points. |
| `cloud/AGENTS.md` | Stage datasets/specifications, dispatch managed-runtime calls and resolve configured research secrets. |
| `config/AGENTS.md` | Resolve runtime configuration, selected AWS Region/profile and deployment namespaces at call time. |
| `control_plane/AGENTS.md` | Own capability dispatch, approval/plan policy, cost boundaries, project memory, sessions and integration hooks. |
| `data_eng/AGENTS.md` | Own domain constraints and portable public dataset metadata/acquisition job code. |
| `decisions/AGENTS.md` | Produce rules-based experiment recommendations, next-step decisions and model-card content. |
| `demos/AGENTS.md` | Provide the optional code-interpreter demonstration runner and its explicit staging/execution boundary. |
| `errors/AGENTS.md` | Classify failures, produce user-facing error messages and apply bounded recovery/retry behavior. |
| `evaluation/AGENTS.md` | Store and compare experiment results, leaderboards and statistical evidence. |
| `experiments/AGENTS.md` | Configure and execute experiment plans and hyperparameter selections. |
| `flows/AGENTS.md` | Declare and register reusable ML lifecycle flows with execution and approval metadata. |
| `golden/AGENTS.md` | Load evaluation fixtures and retain frozen train/test split manifests for repeatable grading. |
| `harness/AGENTS.md` | Provision and invoke opted-in managed Lead hosting and resolve its supported contracts. |
| `knowledge/AGENTS.md` | Provide algorithm knowledge and persisted learning used by recommendations. |
| `leads/AGENTS.md` | Declare and build the seven lifecycle Lead agents and their shared tool/prompt contracts. |
| `memory/AGENTS.md` | Connect agent hooks to managed memory and session state. |
| `pipeline/AGENTS.md` | Coordinate local and agentic experiment pipeline execution and result summaries. |
| `pricing/AGENTS.md` | Cache public AWS pricing inputs used for cost estimates. |
| `sagemaker_entrypoints/AGENTS.md` | Run managed tabular training/processing entrypoints and write their expected result artifacts. |
| `scheduler/AGENTS.md` | Manage project queues, research cadence and scheduler/dashboard state. |
| `security/AGENTS.md` | Enforce shared model-artifact loading boundaries across application layers. |
| `spec/AGENTS.md` | Parse task specifications and acceptance configuration into validated models. |
| `subagents/AGENTS.md` | Declare bounded specialist agents and their reusable tools/prompts. |
| `telemetry/AGENTS.md` | Write run traces, error records and execution state for inspection. |
| `tools/AGENTS.md` | Expose agent-callable data, research, ML, deployment and operational tools. |
| `tui/AGENTS.md` | Provide the Textual application, feature flags and shared capability presentation. |
| `training/AGENTS.md` | Fixed Qwen SFT and independent safe adapter reload |

- Normal API retains its original engine/campaign scope while any captured private
  original producer remains pending. Model and DATA/CASE/PREP/SFT/reload/GEN/PAIR
  observations use their exact owning records and seven-store graph. Each tick
  observes one retained original; fixed source-owned15s async sleep rechecks current
  context before/after observation/wait/exposure. Current caller policy and original
  native/artifact boundaries qualify every read and exposure. Independently verified
  completion appends bounded DATA to the same Agent with fresh invocation_state;
  historical ToolResults and signed thinking remain unchanged. Recognized native
  failures retain other live originals. Public response/status/ref/text cannot select
  work; observers never stage/Create/reload/cancel/replay/adopt. Normal AgentTurn
  rendering/fold is reused. App SDK busy ownership ends only in the actual worker
  finally. UNKNOWN holds and current refusal/intervention closes honestly. This is
  warm continuation only; cold durability, native admission, lifecycle completion
  and coding quality remain separate required evidence.

- Direct API cancellation permanently refuses its exact engine-owned originals.
  In-flight producer observation is shielded and drained/joined before cancellation
  propagates; repeated cancellation cannot abandon the copied-context thread.
  Pending-sleep cancellation closes the same original. No native job cancellation,
  resubmission, hard preemption or cold durability is asserted. App client stream
  deadline/disconnect still leaves its independent actual worker/task alive.

- API warm_model_continuation optionally includes the exact source-owned closed
  refusal diagnostic scalars. Pure projection retains message/tools/disposition,
  and no-diagnostic nominal results keep their prior data shape. This is source
  failure observability, never native cause proof, readiness or permission.

- Normal prompt workers privately scope one bounded original-model diagnostic slot.
  UNKNOWN observations may stage immutable six-field Create diagnostics only from
  the exact source-owned original. Stream publication freshly requalifies that
  owner in its copied source context, suppresses current refusal/expiry, and emits
  no refs/jobs/prompt/provider bodies. Worker/stream close expires publication,
  never cancels the original task; public prompt/API signatures remain unchanged.

- Optional diagnostic publication rechecks actual worker completion and any
  authoritative active entry after consumer qualification and immediately before
  yield. A finished worker follows the existing run_completed path; current entry
  refusal suppresses diagnostic DATA without inventing a legacy entry or cancelling
  the worker. This is a bounded publication fence, not atomic-delivery evidence.

## Normal restoration diagnostics

The normal resume failure path remains closed. Its private warning records only a fixed restoration stage and a reviewed builtin exception category; unknown types become Exception. Do not log messages, arguments, exception objects, traceback/frame/source details, snapshots or provider/resource values. A logging failure must preserve the closed failure response and zero effects. The stage set also contains
`continuation` (added 2026-11-07) for an error raised by the continuation itself.
A transient attempt that the restore loop repeats logs `normal_restore_unavailable reason=transient_retry attempt=N
attempts=3 restore_stage=<stage> exception_class=<category>` instead (added 2026-11-10): the same closed
stage and reviewed category, plus the fixed reason and the attempt number. Only the attempt that ends the restore, by
success of a later attempt, a permanent error or the last attempt, decides.
The final refusal logs `normal_restore_unavailable reason=final restore_stage=<stage> exception_class=<category>`
(changed 2026-11-11). Logging extras do not reach the runtime log stream, so the bare text
`normal_restore_unavailable` could not be read for its cause; that bare text is no longer written. The stage and the
category in the text are the same closed values as the two extra fields, which are kept: one of `run_prepare`,
`checkpoint_promote`, `checkpoint_load`, `snapshot_load`, `continuation` (any other stage, `report_retention`
included, still reads `run_prepare` in this line) and a reviewed builtin category or `Exception`. Both forms are whole
`key=value` tokens separated by single spaces. A reader tells them apart by the `reason` token: `final` is the
refusal, `transient_retry` is an attempt the loop repeats, and any other reason is unrecognized. Keep the retry form
byte-equal and add no free text, identifier or path to either line.

Normal resume checks qualified prepared presence only when accepted TASK is absent.
It promotes under the current policy, rechecks TASK presence, then uses the unchanged
qualified loader and SDK path. When neither descriptor is present, resume preserves
the legacy status path. Promotion failure stays closed with the fixed
checkpoint_promote warning stage.

## Status and report polls run off the event loop (added 2026-11-07)

`agent_invocation` runs `get_prompt_run_status` and `get_prompt_report` through `_read_off_loop`. The read (`_read_prompt_run`,
`_read_prompt_report`) runs on a daemon thread started with the caller's contextvars, so the app's event loop keeps serving
heartbeats, other polls and the prompt streams while a read verifies stored model bytes. Polls whose payload is exactly
`action` and `run_id` share one run per (action, run, session hash); each waiter receives its own deep copy of the answer, a
cancelled waiter does not cancel the read, and the entry ends with the read. A poll waits at most
`AMLAS_STATUS_RESPONSE_SECONDS` (default 60, below the client's 120 s read timeout) and then answers the closed
`unavailable` projection (`found` false), which says only that no verified status is available now; the read continues and
the next poll joins it. Requests of any other shape get their closed refusal inline, with no I/O. The read itself is unchanged,
as are `resume_prompt_run` and the worker threads. Why: the first status poll after the SFT task was accepted re-hashed the
17.99 GiB model pack on the loop thread for about 35 minutes; no heartbeat or poll was served and the response stream broke.

## Normal resume is a state query and starter (added 2026-11-07)

A `resume_prompt_run` request answers with one closed first event, emitted before any restore work:
`{"event":"resume_state","state":S,"run_id":...}`. `S` is `restoring` (a resume-owned worker exists
and has not started the continuation; this request started it or found it running), `continuing` (that
worker claimed the completion and is starting the continuation), `completed` (this process finished the
run, or a resume worker of this process found the original SFT job FAILED or STOPPED with its report
retained; a retained report alone is no completion proof, see below), `original_active` (the run is active
in this process but was
not started by a resume), `failed_transient` or `failed` (the previous resume worker's restore ended with
a classified error; the event then also carries `diagnostic` with exactly `restore_stage` and
`exception_class`, both from the closed sets of the restoration warning). The request never blocks its
response on the restore, so the caller's read timeout and drain deadline do not decide the outcome; the
worker thread owns the restore and the continuation and survives the stream ending or being abandoned.
The state is decided under `_PROMPT_REPORT_LOCK`, atomically with the busy fence, and lives in
`_RESUME_WORKERS`: a started restore is `restoring` until `on_ready` (completion claimed, continuation
about to start) flips it to `continuing`; the worker's final step records `completed` or the failure in
the same critical section that releases the fence. A permanent `failed` answers `failed` for 30 s
(`_RESUME_FAILED_COOLDOWN_SECONDS`) without a second restore and then restores again, so a misclassified
error cannot strand a live process; `failed_transient`, a pending original and an unqualified projection
let the next request restore again.

Which original is continued (added 2026-11-11): the restore claims the completion when
`control_plane.normal_run_checkpoint._original_training_complete` accepts the freshly observed original SFT
result: trained, and for any recipe other than `fit_v1` also `full_training_complete`. This is the rule of the
original worker's own wait. A pending original, a FAILED or STOPPED original and every other observation are
handled as before. Why: the restore required the full-training flag, which a `fit_v1` pilot never carries, and
answered `unavailable` for a completed pilot.

The replay-safe restore section (fresh context and engine, qualified reads, conditional writes that
reconcile an unknown outcome by reading the row back) runs at most three times with full-jitter pauses
of `[0, 0.5]` then `[0, 1.0]` seconds, only for throttling, HTTP 5xx, endpoint-connection,
connection-closed, connect-timeout and read-timeout classes (a `ValueError` raised `from` such a cause
takes its class). The continuation is never inside the retry. ValueError/TypeError, byte-limit, digest,
schema, binding and immutable-prefix refusals, access denied, qualification refusals and unreviewed
exception types are never retried. boto3 clients stay single-attempt. `completed` is recorded only by
a resume worker whose run ended in this process with a retained report (the response that the continuation
returned, its held end or its error end), by a resume worker whose body returned the closed `completed` event
for an original SFT job that ended FAILED or STOPPED, or by an original worker whose model received its
SFT call result (late resume, below). A retained report pointer on the run row is
NOT a completion proof: the original worker also retains its pause-turn response there, so a replacement
that read the pointer as completion would acknowledge a wake it never continued. A late duplicate wake
that reaches a fresh process after the run finished therefore attempts the restore, is refused by the
completion claim (the continuation already has an owner) and answers `failed`.

Status and resume of a run that ended before fine-tuning (added 2026-11-23): a row in stage `enrolled` that
holds `report_checkpoint_ref` is a run that has ended. It has no checkpoint, no continuation and no wake, so
nothing can continue it. `read_normal_run_status` verifies that retained report with the read that
`get_prompt_report` uses, keeps every key and value of the `enrolled` answer (`status` `enrolled`,
`resume_ready` false) and adds exactly three keys: `run_state` `ended`, `ended_action` (`input_admission_held`,
`guardrail_intervened`, or `response_received` for every other response action) and `message` (the run has
ended, the final report is kept, how to read it, how to start again). `_ended_keys` also repeats
`original_sft_ended`, which the app writes only for a row in stage `sft`, so a row in stage `enrolled` that
the app wrote reads one of these three values. `resume_prompt_run` for such a row
answers `restoring` and then that same `prompt_run_status` answer, where it used to end with `unavailable`.
No `resume_state` value changes, the answer is never `completed`, and no entry stays in `_RESUME_WORKERS`, so
every later admitted resume reads the row again. The resume path still checks the deployment's approval first: without
the fine-tuning approval it ends with `failed` at `run_prepare`, as for every run. A report that cannot be
verified, or a row that changes during the read, gives the closed `unavailable` answer; before, such a row
read `enrolled`, because the status read never touched the object. A row in stage `sft` is never read this
way; what its status answers once the fine-tuning job has ended is described under "Status after fine-tuning"
below. A row without a report (an active run, or a
worker whose report could not be stored) and a prompt held before its run was enrolled (no row) also read as
before. Nothing is written. A status poll adds the three keys only after the run's worker released its busy
mark: `_read_prompt_run` drops them for `get_prompt_run_status` while the run id is in
`_ACTIVE_PROMPT_REPORTS`. The worker stores its report before it releases the mark, and a report read answers
`unavailable` until then, so `ended` never precedes a readable report. A poll in that moment gives the plain
`enrolled` answer, or `unavailable` when the report cannot be verified just then. The mark is process-local,
as is the busy check of the report read: a process that holds no mark for the run answers both requests
from the stored report, so the two requests agree in every process. The resume read is not gated, because
the resume worker holds the mark itself; while a resume request of the same ended run is being answered, a
status poll therefore shows the plain `enrolled` answer and a report read answers `unavailable`, as under
every busy worker. Why: such a run read `enrolled` like a live run and its resume ended with `unavailable`,
so a caller could not tell that the run was over or where its report was. Regression:
`tests/test_normal_run_ended_status.py`.

Status after fine-tuning (added 2026-11-27): for a row in stage `sft` whose fine-tuning job has ended,
`read_normal_run_status` now answers `available` with `found` true and `progress`, where it answered
`unavailable`. `progress` gives the job's final status, its end time and what the run's row shows after the
job. Once the worker that took over stored its final report, `progress` says that this report is stored. That
answer, and the answer for a `Failed` or `Stopped` job with the app's own end report
(`_report_original_sft_end`), carry `run_state` `ended`, `ended_action` and `message`. `_ended_keys` repeats
`input_admission_held`, `guardrail_intervened` and `original_sft_ended`, and gives `response_received` for
every other response action. Both reports that the app writes itself, in `_report_original_sft_end` and
`_continuation_error_response`, have the response action `original_sft_ended`. For that action, `message`
starts with `This run has ended.` and names no final response, because neither report is a final response of
the agent. No response action word is new: the status repeats the word of the stored report.
`control_plane/AGENTS.md` describes every key and check. The app meets the new answer in four places.
`_read_prompt_run` drops the three ended keys while the run id is in `_ACTIVE_PROMPT_REPORTS`, so a poll in
that moment keeps `progress`, also with `state` `final_report_stored`, and `ended` never precedes a readable
report. `_restore_held_answer` adds its three keys to the `available` answer after the job has ended, as it
did while the job ran; the event that follows the `failed` state of a resume request keeps `unavailable` with
`found` false. `_restore_held_answer` returns None for an answer whose `run_state` is `ended`, so
`_read_prompt_run` gives the ended answer as it is: the hold record describes the last restore of this
process, not the end of the run. A hold record can meet an ended run with one live process. After the process
that ended the run is gone, a `resume_prompt_run` request can reach a process without a resume record of the
run and start a restore. The restore's input check runs before the completion claim, so if the selected
guardrail holds a stored message there, the request ends `failed` and the process keeps the cause.
`_read_off_loop` still answers the closed `unavailable` projection when a read exceeds its bound: the first
read that observes the job in a fresh process verifies the stored model files, and the answer from a stored
final report runs no such verification. `resume_prompt_run` reads with `resume` true and answers as before.
`available` no longer means that the job is running; a caller reads `progress.pending` and `run_state`. Limit:
`_read_prompt_run` takes `_PROMPT_REPORT_LOCK` once for the busy mark and once for the hold record, so if a
worker of this process ends a held restore of an ended run between the two, that one poll shows the three keys
of the hold over `progress.state` `final_report_stored` without the ended keys, and the next poll gives the
ended answer. Regression: `tests/test_normal_run_status_after_fine_tune.py`; for the status after the error
end of a resumed run, `tests/test_normal_resumed_run_error_end.py`; for the ended answer after a held restore,
`tests/test_normal_restore_held_cause.py`.

Restore held by the input check (added 2026-11-25; changed 2026-11-27): before it loads the snapshot, the
restore sends the texts that `_history_admission_texts` derives from each stored message through the selected
guardrail's INPUT check (see `tui/chat/AGENTS.md`). It sends the completion result through the same check as
one text.
`ChatEngine` raises `_RestoreAdmissionHeldError` when the check holds one of these texts and writes its own
receipt for it. This error is a subclass of the private hold error. It carries closed
DATA: `schema_version` 1, `data_only`, `boundary`, `message_position`, `message_count`, `message_role`,
`message_blocks`, `outcome` and `reason`, and `guardrail_assessment` when the native answer could be read.
`_resume_normal_prompt_body` writes the same final warning as before, passes the session hash and the DATA to
`on_restore_held` and returns the same closed failure event as before: stage `snapshot_load`, category
`Exception`, never transient. No log line changes. In its final step, the resume worker keeps the session hash
and the DATA beside the `failed` state in `_RESUME_WORKERS`, as `restore_hold`. `_restore_held_answer` builds
the status answer from that pair for the session hash that owns it. It takes a `prompt_run_status` answer with
status `unavailable` or `available`, keeps every key and value and adds `run_state` `restore_held`, `message`
and `restore_hold`. It leaves an answer whose `run_state` is `ended` as it is, so an answer that says `ended`
never gets these three additions. The limit under "Status after fine-tuning" names the poll in which the
status of a run that has ended can still show them.
`_restore_held_message` fills fixed sentences from the DATA alone. The blocked, the
masked and the no-verdict sentence each say `text in message N of M`, because the DATA names only the
message. For `HISTORY_TEXT` the held text is one of the texts that the history form derives from that
message. For `TOOL_RESULT` it is the whole completion result as one text. For masked text the function
gives the reason by boundary: the message that contains the text is never rewritten (`HISTORY_TEXT`), and the
completion result that the restore adds is never rewritten (`TOOL_RESULT`). A `HISTORY_TEXT` hold is on a
stored message or, for a finished job, on the completion result as the last message of the conversation being
restored. No key of the DATA names which of the two it is. Position, role and block kinds tell them apart.
The last stored message is the `assistant` message that holds the fine-tuning call. The completion result
follows it as message M of M, a `user` message whose only block kind is `toolResult`.
`_restore_held_message` names a message without a content block by its role alone.
A `resume_prompt_run` request that answers `resume_state` `failed` for such a restore sends one
more event after it: the closed `unavailable` projection with the three keys. That holds after the worker's
event and after the answer of the 30 s cooldown. The cause in that event is the one of the `failed` answer
above it: the worker's final step and `admission` capture it under `_PROMPT_REPORT_LOCK` in the step that
decides the answer, so a record that a later request replaces meanwhile changes nothing. They keep that answer
beside the cause, and the stream sends the event only when that answer is the last event it sent. An
operator's run limit ends the stream with `run_completed` and status `outcome_unknown` while the worker still
restores. Such a stream sends no cause event, also when the caller asks it for more after the restore was
held. The record keeps the cause for the status answer and for the next request inside the cooldown. In the
cause event `found` is false, also for a run whose status request answers `available` with `found` true, so a
caller reads `run_state`. The first event and every `resume_state` event keep their closed shape, so the
stream function reads what it read before. `_read_prompt_run` reads the record under the lock and returns the
status answer with the three keys for a status poll. The run is not ended, and the app writes nothing for the
hold: no report and no pointer. The fine-tuning job, its results and every stored report are kept. What the
restore wrote before the hold stays. The restore of a run with a finished job checks the stored conversation
twice, and `context.claim_completion` writes the claim under `continuation` in the run record between the two
passes, with `status` `consumed-ready` and `invocation_state` `ready`. A hold in the second pass, in
`claim_normal_completion`, comes after that write, as it did before. The claim has started nothing. It
changes no other key of the run record, no other row and no stored object. The next restore takes the claim
with the same token. The checks of the pending restore, of the completion result and of the first pass
write nothing to the run record and store no object. One write can precede each of these holds, the hold in
the second pass included. A restore that finds a prepared checkpoint and no task checkpoint first publishes
the task checkpoint (`promote_prepared_task`, stage `checkpoint_promote`). That adds `task_checkpoint_ref`
to the run record and stores the task checkpoint as one object, unless that object is stored already. The
publication stays, and the next restore finds the task checkpoint and publishes nothing.
The `failed` state restores again after the
cooldown, and the next restore replaces the record, so a restore that passes removes the three keys. The
record is process-local and describes the last restore of the run in this process. A process that ran no
restore of the run answers as before, and so does a request of another session. What another process did with
the run since then is not seen here, so the message says what that restore did and makes no statement about
the run's present state. These holds stay the plain hold and read as before: a hold set before the check and a
changed guardrail selection, which leave no receipt of the held check, and a hold on the research results that
`_restore_runtime_research_profile` sends once more, which is not wrapped. A cause that cannot be rendered
leaves the closed answers as they are. Why: with a guardrail deployed, the verdict on one stored message could
hold every restore of a run, and status and resume said only `failed`. Regression:
`tests/test_normal_restore_held_cause.py`.

Final report of a resumed run (added 2026-11-07): the worker of a resumed run publishes its typed report
through `_retain_prompt_report(..., _resumed=True)` (`_prompt_worker_events(..., report_resumed=True)`), which passes
`resumed=True` to `retain_normal_prompt_report`: the report goes to the separate resumed pointer and supersedes the
report that an early-ended original worker retained under `report_checkpoint_ref`. The original worker's own path is
unchanged (three-argument call, conflict refusal kept). The resume envelope names the approval policy in force
(`deployment_allowlist` when `AMLAS_RUNTIME_APPROVED_ACTIONS` selects one, else `default_noninteractive`), as the
original's envelope does; it used to say `default_noninteractive` whatever policy the replacement ran under. The
other typed constants of the report (`durable_resume` false, `lifecycle_verified` false, `quality_success` false,
`state_scope` `single_invocation`) are fixed by the closed report validators and are not lifecycle evidence for a
resumed run; read the durable rows for that.

Late resume of a run the original finished (added 2026-11-10): with no worker stop, the original worker
waits for its SFT job in process, its model receives the `submit_qwen_sft` result, it finishes the run and retains its
report, and it never writes a continuation. The stream record for that job keeps retrying while the original is busy
(`original_active` is not acknowledged), so a delivery can arrive after the original finished. The tool backend marks
the delivery on the original's `NormalRunContext` (`note_original_result_delivered`, process-local), and the original
worker's final step (`_record_finished_original`, the `on_finish` that `_prompt_events` passes to `_prompt_worker_events`,
under `_PROMPT_REPORT_LOCK` with the release of the busy fence) records `completed` in `_RESUME_WORKERS` when the worker
returned a response and retained its report. A later resume in this process answers `completed` as its first event (the
stream Lambda acknowledges it) and starts no restore, claim, model call or job; the retained report is unchanged. While
the original is busy the answer stays `original_active`. An original that ended before its SFT result reached the model
(a pause or held turn, a stopped worker) records nothing, so a later resume restores and continues as before. Limit: the
mark is process-local. Neither the run row nor the retained report holds a durable fact that the original's model received
the SFT result (an early-ended original writes the same report pointer), so a late resume that reaches a fresh process
still restores and continues the run. Regression: `tests/test_normal_late_resume_after_finished_run.py`.

Failed or stopped SFT after a worker stop (added 2026-11-10): when the restored original SFT job is FAILED
or STOPPED (`restore_sft_store` now returns such a verified original instead of refusing it), there is no checkpoint
and nothing to continue. If the run row holds no report yet (`NormalRunContext.has_retained_report`), the resume worker
reads the job once more (`_original_sft_end`: native status and a closed reason class from `FailureReason` prefix or
`SecondaryStatus`, never the native text) and, outside the replay-safe restore attempts, retains one source-written
report under the original pointer (`_report_original_sft_end`, action `original_sft_ended`, `data.original_sft` with
`job_name`, `native_status`, `failure_class`, `recipe_id`, `checkpoint` false, and since 2026-11-10
`SelectedInstanceType` and `SelectedInstanceCount` of a preference-list job, both or neither: absent for a fixed-type
job and for a job that ended before SageMaker selected a type). It then answers `completed`; a later
resume answers `completed` from the retained report. No model call, no job, no stop and no retry. Limit: an original
that had already retained an early-end report keeps that report, which does not name the SFT failure. Regression:
`tests/test_normal_failed_sft_after_stop_report.py`.

End of a run that has only its prepared checkpoint (added 2026-11-27): `_resume_normal_prompt_body` catches a
`ValueError` of `promote_prepared_task` and asks `_prepared_original_sft_end(run_id, context, policy, refusal)`.
None means the refusal is raised as before, and the resume answers `failed` at `checkpoint_promote`. A refusal that
the promotion marked as an end of the run (`control_plane/AGENTS.md`: the run's own verified job ended `Failed` or
`Stopped`, or the job under the run's name has ended and `_other_request` finds a complete, readable description
with a corresponding value for each recorded value and at least one unequal pair) ends the run. When a report is already retained (`has_retained_report`, for example the first worker's
held report), the resume answers `completed` and writes nothing: each report pointer is written once, and the
second pointer belongs to a worker that took the run over. Otherwise the function returns an `_OriginalSftEnd`, whose
new keyword-only fields are `confirmed` (default true) and `prepared_only` (default false), and the existing step
after the restore attempts retains one report through `_report_original_sft_end` on the original pointer and
answers `completed`. A confirmed end has the message and data of the report above (`failure_class`, `checkpoint`
false, the selected instance fields). An end that is not confirmed has its own fixed sentences (the job ended, its
description does not match the request this run recorded, the runtime could not confirm it as the job the run
requested, the run used nothing from it, the job was not stopped, its output stays stored under that job; they
name no cause, because the runtime does not know one) and `data.original_sft` with `job_name`, `native_status`, `recipe_id` and
`confirmed` false, without `failure_class` and `checkpoint`. Both use the action `original_sft_ended` from
`_original_sft_report_response`. `_retain_prompt_report(..., _prepared_only=True)` stores the report only while
the run's row still holds no TASK checkpoint; a refused write answers `failed` at `report_retention`, and the next
request takes the path of a run with a TASK checkpoint. `_retain_prompt_report` raises its `TypeError` when
`_resumed` and `_prepared_only` are both true, before anything is stored: the row condition belongs to the
original pointer alone. Afterwards a resume answers `completed` first in the same
process and `restoring` then `completed` in a new one, and writes nothing; `get_prompt_report` returns the report.
The callback function reads the first event of a resume answer and acknowledges `continuing` and `completed`; the
write of the report pointer is no record it acts on. `get_prompt_run_status` answers `available` with `run_state`
`ended` for an accepted record whose job ended `Failed` or `Stopped`; for a record without its outcome and for a
job that is not confirmed it stays `unavailable` with `found` false, and the report request is the way to read the
end. No model call, no job, no stop, no log line and no response action word were added. Limits: a run whose
worker was lost and whose request created no job still has no report (no completion event comes and a resume finds
nothing to end), and a job whose tags alone differ ends nothing. Regression:
`tests/test_normal_unconfirmed_original_report.py`.

Error end of a resumed run (added 2026-11-27; changed 2026-12-02): when the continuation of a replacement worker raises an
`Exception`, `_resume_normal_prompt_body` writes the same final warning and builds the same closed `failed` event
as before (stage `continuation`, reviewed category). It then passes the engine and `failed["diagnostic"]` to
`_continuation_error_end`. The body returns the `failed` event if that helper gives None, and also if it gives a
response while the run's row already holds a final response of the first worker (next paragraph). Otherwise it
returns the response.
`ChatEngine.end_started_normal_completion(respond)` decides whether the run may end here: it has the
facts of a started invocation that ended with an error and without a hold, and it runs the checks of the held end
before and after the response is built (see `tui/chat/AGENTS.md`). The helper gives None when the engine has no
callable method of that name, and when the diagnostic is not exactly `restore_stage` `continuation` with an
`exception_class` from the reviewed categories or `Exception`. Its `respond` raises `ValueError` unless the
original result is a dict whose `job_name` has 1 to 63 ASCII letters, digits and hyphens and starts with a letter
or digit, and for which `_original_training_complete` holds. The response has action `original_sft_ended`,
`data.original_sft` with `job_name`, `native_status` `Completed`, `recipe_id` (`fit_v1` or `full_v1`, else null)
and `checkpoint` true, `data.diagnostic` with the two diagnostic values, `data_only` true, `quality_success` false
and no suggestions. For an error raised inside the agent call, `exception_class` is `ValueError`, the class of the
continuation's closed error, and does not name the cause; for an error outside that call it is the reviewed
category of the error or `Exception`. The response names the SFT job only: it lists no tool call, no other job and
no result of the continuation. Its message is fixed sentences filled with the job name and the two diagnostic values:
fine-tuning finished, the job ended Completed, its output stays stored under that job, the worker that took over
stopped with an error and no final report of the agent was stored, earlier actions stand and submitted jobs may
still be running, the runtime did not run the continuation again and did not submit the SFT training job again,
the run cannot be resumed, and a prompt starts a new run. The message makes no statement about retries, because
the backend retries a transient model error inside the one invocation and the helper may ask the engine again.
The message never holds the text of the error. The helper asks the engine at most `_RESTORE_ATTEMPTS` times. It asks
again only after a refusal that `_restore_error_is_transient` accepts, after
`_restore_pause(_restore_backoff(n))`; every other refusal gives None. `_original_sft_report_response` builds the
typed response of both reports that the runtime writes itself. The report of `_report_original_sft_end` keeps its
content: `checkpoint` false, `failure_class`, no `diagnostic`. The returned response goes the worker's existing
way: `_prompt_worker_events(..., report_resumed=True)` retains it through `_retain_prompt_report(...,
_resumed=True)` under `resumed_report_checkpoint_ref`, the stream ends with `run_completed` and status
`response_received`, and the worker's final step records `completed` in `_RESUME_WORKERS`. A retention that fails
ends as for every response: `run_completed` with status `failed`, the record `failed` at stage `report_retention`,
nothing stored. Afterwards `get_prompt_report` returns the report. `resume_prompt_run` answers `completed` in the
process that ended the run and `failed` at `snapshot_load` in a new one, because the continuation has an owner, as
after a held end. As described under "Status after fine-tuning", `read_normal_run_status` uses the row with
`resumed_report_checkpoint_ref` and the stored report to answer `get_prompt_run_status` with `status` `available`,
`found` true, `progress.state` `final_report_stored`, `progress.report` `resumed`, `run_state` `ended`,
`ended_action` `original_sft_ended` and a `message` that starts with `This run has ended.` `_ended_keys` repeats the
report's own action, and the `message` names no final response. No request continues the run and no job is
submitted again. No log line is added or changed. A request that ends this way writes `normal_restore_completed`
after the start write, one `AMLAS_INPUT_HOLD` line of the closing handler or of the fence, and the one
`normal_restore_unavailable reason=final restore_stage=continuation` line. That line still says that the
continuation failed; a stored report can now follow it. Limits: a start write whose outcome is unknown, an
interrupt outside `Exception`, a final report that cannot be stored, and a session that ends or a worker that dies
after the start write still leave no report. An input hold set inside the invocation leaves none either when a
fence refuses after the hold and the run's record no longer names this worker's invocation (a fence refusal after a
hold otherwise takes the held end), when a check of the held end refuses or when the hold is first seen after the call
returned. Nor does an error end whose own checks refuse, for a transient class on each of the at most three tries.
Why: such a run had cost a fine-tuning job and hours of work, the resume answered `failed`, every later
resume was refused, and the user had no report, no reason and no pointer to the job's output. Regression:
`tests/test_normal_resumed_run_error_end.py`.

Kept final report of the first worker (added 2026-11-27; changed 2026-11-28): `_resume_normal_prompt_body` asks
`_continuation_error_end` first. Only when that helper gives a response does the body call
`_original_final_report_kept(run_id, session_hash)`, right before it would return the response; when the function
returns True, the body returns the closed `failed` event and the worker retains nothing. The function calls
`read_normal_prompt_report`, the verified read of `get_prompt_report`, and classifies a returned report with
`_is_agents_final_response`. That function first reads `response["action"]` with `_reads_as_final_response`,
which uses `_ended_keys` of `normal_run_checkpoint.py`: the response actions `input_admission_held`,
`guardrail_intervened` and `original_sft_ended` are no final response, and the message of such a report is not
read. For every other action it reads `response["message"]` with
`ToolBindingBackend.stands_in_for_an_answer`. Three kinds of report of a first worker carry the action
`tool_agent_turn` and hold a text that the backend wrote in the place of an answer: the text of a turn whose
agent call failed, which starts with `ToolBindingBackend.ERROR_TEXT_PREFIX` or with
`CREDENTIAL_DIAGNOSTIC_PREFIX` of `config/bedrock_creds.py`; the waiting text of a paused turn,
`ToolBindingBackend.WAITING_TEXT`, alone or as the last paragraph below the tool lines; and (added 2026-11-28)
a message that is exactly `CONTINUATION_CLOSED_TEXT`, `ACQUISITION_PENDING_TEXT` or `CASE_UNKNOWN_TEXT` of
`ToolBindingBackend`, the fixed texts of a turn whose original continuation is closed, whose model acquisition
is still pending or whose evaluation case was left without a known outcome. They are no final response. The stored report of such a turn has no
field that tells it from an answer, so the reader uses the definitions that the writers use (see
`src/amlas/tui/chat/AGENTS.md`). The error end is stored beside a first report that is no final response, as
it was before a final report was kept. Every other report is the agent's own final response and is kept. A
read that returns None means that native
storage is not selected; the retention then stores no native report, and the function keeps nothing. When the
verified read refuses with an error that is not transient, the function asks `NormalRunContext.has_retained_report`
on a context from `prepare_normal_run`, because the verified read refuses a row without a report pointer and a
report it cannot verify alike. False keeps nothing, so a run whose first worker left no report gets the error end
as before. True, a missing context and a refusal of the presence read that is not transient keep the report. A
transient refusal of either read is asked again after `_restore_pause(_restore_backoff(n))`, at most
`_RESTORE_ATTEMPTS` times in all; when the attempts run out, the report counts as kept. The function writes
nothing and adds no log line. A request that ends this way sends `resume_state` `restoring`, `run_started` and
`resume_state` `failed` with stage `continuation`, writes the log lines of every failed continuation, stores no
object and writes no report pointer; the run's row keeps the started `continuation`. Afterwards
`get_prompt_report` returns the first worker's report unchanged, `get_prompt_run_status` answers `status`
`available` with `found` true, `progress.status` `Completed`, `progress.state` `continuation_invoking` and
`progress.report` `original` and no ended key, and `resume_prompt_run` answers `failed` in the same process and in
a new one. No job is submitted again.
A hold or a guardrail intervention of such a late continuation is withheld as well, but only for a final response
that the verified read returned (added 2026-11-27; changed 2026-11-28).
`_resume_normal_prompt_body` reads the action of the response that its continuation returned with
`_reads_as_final_response`: a hold, a guardrail intervention and a report of the runtime itself are no final
response, and every other action is one. The message of a returned response is not read, so a waiting text
that the continuation returns is stored as before. When the action is no final response and
`_original_final_report_kept(run_id, session_hash, in_doubt=False)` returns True, the body raises `ValueError`
inside its own `try`. The
existing handler then writes the one final warning of every failed continuation and returns the closed `failed`
event with `restore_stage` `continuation` and `exception_class` `ValueError`. The engine has no end of a failed
invocation to give, because its continuation returned, so no report is built. No log call is added. The request,
the stores, the row, `get_prompt_report` and `get_prompt_run_status` read as described above for the error end,
and the hold line of a held call is written as before. With `in_doubt=False`, `_original_final_report_kept`
returns True only when `read_normal_prompt_report` returns a report that `_is_agents_final_response` reads as
the agent's own final response. A refusal of that read that is not transient gives False at once, without a
call to
`NormalRunContext.has_retained_report`. A transient refusal is asked again after
`_restore_pause(_restore_backoff(n))`, at most `_RESTORE_ATTEMPTS` times in all, and gives False when the
attempts run out. A returned report whose action or message cannot be read gives the value of `in_doubt`. So a
hold or a guardrail intervention of the worker that took over is stored as before when the run has no first
report, when its first report is a hold, a guardrail intervention or a report of the runtime, when its first
report holds a text that the backend wrote in the place of an answer, and when the stored report cannot be read
or verified. For the error end the body calls the function with `in_doubt` at its default True,
as described above. Why the answer in doubt differs: earlier releases stored a hold or an intervention of the
worker that took over whatever the first report was, so withholding it in doubt could leave a held run without
a readable report; they stored no report of an error end, so withholding that one in doubt can hide no report.
A final response of the continuation is returned and stored as before, and the stored report is not read for
it.
Limit: the read and the retention of the error end are two steps, so a final
report that another process stores between them is not seen; the read is the last step before the response is
returned, which keeps that gap short. Limit: the texts are read from the message. An answer of the agent
that shows no tool line and starts with `ERROR_TEXT_PREFIX` or `CREDENTIAL_DIAGNOSTIC_PREFIX` or is exactly one
of the three fixed texts, and an answer whose last paragraph is exactly the waiting text, read as those texts
and are not kept; the end of a later continuation is then stored and returned in place of that answer. Limit:
the status reads the action alone. For a run that ended in its first stage, before a fine-tuning job was
associated, and whose only report, read and verified, is a waiting text, an error text or a fixed text,
`get_prompt_run_status` still answers `ended_action` `response_received` and a message that names a final
response. A run in the fine-tuning stage whose only report is the first worker's carries no ended key.
Limit: when a final report of the first worker is damaged, or its verified read fails three times in a row with a
transient error, a hold or an intervention of a late continuation is stored and `get_prompt_report` returns it in
place of that final report, as in earlier releases.
Limit: a late continuation that ends with a final response of its own, or with a waiting text, is still stored
and is then returned in place of the first worker's final report.
Why: the report of the worker that took over is returned in place of the first worker's report. A first worker
that waited for its job can finish the run, and a late resume that reaches a new process still continues such a
run (see "Late resume of a run the original finished"). The error end of that continuation took the place of the
readable final report of a finished run, with a message that said no final report of the agent was stored.
Storing nothing can never hide a report. Regression: `tests/test_normal_resumed_run_error_end.py`.
