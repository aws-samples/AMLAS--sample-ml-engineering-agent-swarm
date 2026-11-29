"""What the status answers once the fine-tuning job of a normal run has ended.

While the job runs, `get_prompt_run_status` answers `available` with the job's status and `pending` true. From the
job's end on it used to answer `unavailable` with `found` false, for the rest of the run and after it, so a caller
could not tell a working run from a finished or a lost one. These tests pin what the passive status answers from
then on: `available`, `found` true and a `progress` object that states only what the run's stored record, the
verified job description and a verified stored report show.

- A read that verified the ended job gives the job's final status, `pending` false, the job's end time when the
  description holds one, what the record shows after the job (`job_ended`, `continuation_ready`,
  `continuation_invoking`) and which report pointer holds a verified report (`none`, `original`).
- A record that holds the final report of the worker that took over reads as ended at once: `final_report_stored`,
  `resumed` and the three ended keys, from the checks of the report read alone, with no job read.
- A job that ended Failed or Stopped reads as ended when the stored report is the end report that the runtime
  itself writes for such a job. A first worker's report on the same pointer shows no end.
- For a report that the runtime wrote itself, the ended answer repeats the report's action and its message
  names no final response. Every other action outside the two held ones reads as a final response.

The controls pin what stays as it was: the answer while the job runs, every answer of the resume read, the closed
`unavailable` answer for a record or report that cannot be verified, for a continuation of schema version 1, for a
journal record that was never accepted and for another session. No read writes anything.

Two guards are pinned with a replaced input, each beside a control that answers. A job observation whose
mapped state differs from its native status keeps the closed `unavailable` answer: the adapter builds both
from one value, so only a replaced observation can differ. Fine-tuning settings of the deployment that differ
from those of the run's job keep it too, also for a stored final report, while the report request answers.

Two fixtures are used. The captured original is one real submission whose stored DATA a fresh route reads; row
variants and reports are made up in the test from that DATA. The cold fixture runs whole scripted runs, with the
take-over in this process or in a child process. Both establish source behaviour over neutral native ports, not
native storage or a deployed run.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import json
import logging
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from bedrock_agentcore.runtime.context import BedrockAgentCoreContext
from normal_run_status_answers import job_ended, run_ended, unavailable
from normal_sft_cold_fixture import FIT_FINAL_TEXT, close, cloud_data, original_precommit, setup
from test_normal_resumed_run_held import complete_the_submitted_generation, stopped_replacement
from test_normal_run_sft_checkpoint import configured_work, pending_progress
from test_normal_run_sft_checkpoint import original_sft as original_sft
from test_normal_sft_cold_continuation import child
from test_normal_sft_recovery_closed import captured_original as captured_original
from test_normal_sft_recovery_closed import replace_companion
from test_runtime_connected_warm_model import close_original_worker
from test_runtime_prompt_entry import inert_runtime_setup as inert_runtime_setup

from amlas import app as runtime
from amlas.backends.adapters.campaign_state import _STATUS
from amlas.backends.adapters.qwen_sft import SageMakerQwenSftBackend
from amlas.backends.types import JobState
from amlas.control_plane import normal_run_checkpoint as checkpoint
from amlas.control_plane import producer_snapshot
from amlas.control_plane.campaign_state import _encode_private_record

RESUMED_POINTER = "resumed_report_checkpoint_ref"
# The refusal that turned every status after the job's end into the closed unavailable answer.
NOT_PENDING = "normal run original SFT is not freshly verified pending"
# A made-up descriptor of a stored TASK checkpoint: a record needs one before it can hold a continuation.
TASK = {
    "uri": "s3://declared-session-bucket/declared/tasks/" + "4" * 64 + ".json",
    "version_id": "declared-task-version",
    "sha256": "4" * 64,
    "byte_count": 2,
    "format": "json",
}
# A made-up stored conversation of the shape that continuations of schema version 1 and 2 carry.
SNAPSHOT = {
    "scope": "agent",
    "schema_version": "1.0",
    "created_at": "2026-01-01T00:00:00+00:00",
    "data": {"messages": [], "state": {}, "conversation_manager_state": {}, "interrupt_state": {}},
    "app_data": {},
}


# ── the captured original: one real submission, read by a fresh route ────────────────────────────────────────


def variant(snapshot, *, job="Completed", row=None, objects=None):
    """A copy of the captured DATA with another job state, changed stored objects and a changed run record."""
    changed = copy.copy(snapshot)
    changed.data = copy.deepcopy(snapshot.data)
    changed.data["training_states"][changed.name] = job
    made = objects(changed.data) if objects is not None else None
    if row is not None:
        changed = replace_companion(changed, lambda _item, record: row(record, made))
    return changed


def stored_report(data, descriptor):
    key = descriptor["uri"].split("/", 3)[3]
    return next(
        entry["body"]
        for entry in data["checkpoint_objects"]
        if (entry["key"], entry["version_id"]) == (key, descriptor["version_id"])
    )


def first_report_descriptor(data):
    record = json.loads(data["ddb"]["PROMPT_RUN#" + data["run_id"]]["record"]["S"])
    return record["report_checkpoint_ref"]


def another_report(action, message):
    """Store a copy of the first worker's report with another action and message; returns its descriptor."""

    def store(data):
        descriptor = first_report_descriptor(data)
        report = json.loads(stored_report(data, descriptor))
        report["response"]["action"] = action
        report["response"]["message"] = message
        raw = checkpoint._canonical(report).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        uri = descriptor["uri"].rsplit("/", 1)[0] + "/" + digest + ".json"
        version = "declared-report-version-" + digest[:8]
        data["checkpoint_objects"].append({"key": uri.split("/", 3)[3], "version_id": version, "body": raw})
        return {"uri": uri, "version_id": version, "sha256": digest, "byte_count": len(raw), "format": "json"}

    return store


def claimed(record, version=3, started=False):
    """Add the continuation that a worker writes when it takes a run over, and its start when `started`."""
    record["task_checkpoint_ref"] = dict(TASK)
    continuation = {
        "schema_version": version,
        "epoch": 2 if started else 1,
        "token": "1" * 32,
        "status": "consumed-ready",
        "operation_digest": record["sft"]["operation_digest"],
    }
    if version == 3:
        continuation["sdk_snapshot_sha256"] = "2" * 64
    else:
        continuation["sdk_snapshot"] = copy.deepcopy(SNAPSHOT)
    if version in (2, 3):
        continuation["invocation_state"] = "invoking" if started else "ready"
        continuation["invocation_token"] = "3" * 32 if started else None
    record["continuation"] = continuation


def no_report(record, _made):
    del record["report_checkpoint_ref"]


def finished_by_a_second_worker(record, made):
    claimed(record, started=True)
    record[RESUMED_POINTER] = made


def runtime_end_report(record, made):
    record["report_checkpoint_ref"] = made


END_REPORT = another_report("original_sft_ended", "Declared end report of a job that did not finish.")
FINAL_REPORT = another_report("tool_agent_turn", "Declared final report of the worker that took over.")


def noted_refusals(monkeypatch):
    """Collect what the fine-tuning stage of the status read refuses, so a failing test shows why."""
    refusals = []
    pending = checkpoint._pending

    def noted(*args, **kwargs):
        try:
            return pending(*args, **kwargs)
        except Exception as error:
            refusals.append(str(error))
            raise

    monkeypatch.setattr(checkpoint, "_pending", noted)
    return refusals


def kept(route):
    """Everything a read could change: rows, objects, writes, staging, jobs, stops and model calls."""
    return (
        copy.deepcopy(route.ports.items),
        copy.deepcopy(route.ports.objects),
        [name for name, _args in route.ports.calls if name in {"PutItem", "UpdateItem", "PutObject"}],
        list(route.s3.mutations),
        list(route.s3.staging_attempts),
        len(route.native.calls),
        list(route.native.stops),
        route.model.calls,
    )


@contextmanager
def fresh_route(snapshot, monkeypatch, directory):
    """A fresh configured normal route over a copy of the captured DATA, as a new process has it.

    `refusals` holds what the fine-tuning stage of the status read refused.
    """
    directory.mkdir()
    context = None
    try:
        inert_runtime_setup.__wrapped__(monkeypatch)
        context, route = configured_work(monkeypatch, directory, captured=copy.deepcopy(snapshot.data))
        route.refusals = noted_refusals(monkeypatch)

        async def forbidden_model(*args, **kwargs):
            route.model.calls += 1
            raise AssertionError("a status read dispatched a model")
            yield None

        monkeypatch.setattr(route.model, "stream", forbidden_model)
        yield route
    finally:
        if context is not None:
            context.close()


def status(route, run_id, *, writes_nothing=True):
    """One passive status read; by default it must leave every stored row and object as it was."""
    before = kept(route)
    answer = runtime._read_prompt_run({"action": "get_prompt_run_status", "run_id": run_id})
    if writes_nothing:
        assert kept(route) == before, "the status read changed stored state"
    return answer


def resume_read(run_id):
    """The status read that a resume request makes: the same function with the deployment's approval."""
    return runtime._read_prompt_run({"action": "resume_prompt_run", "run_id": run_id})


def read_once(snapshot, monkeypatch, directory, prepare=None, **options):
    """One passive status read in a fresh route; returns the answer and what the fine-tuning stage refused."""
    with monkeypatch.context() as patch, fresh_route(snapshot, patch, directory) as route:
        marker = prepare(route, patch) if prepare is not None else None
        answer = status(route, snapshot.run_id, **options)
        return answer, route.refusals, marker


def rewrite_row(ports, run_id, transform):
    """Change the stored run record as another writer would: the body and its hash together."""
    item = ports.items["PROMPT_RUN#" + run_id]
    record = json.loads(item["record"]["S"])
    transform(record)
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    item["record"] = {"S": raw}
    item["record_sha256"] = {"S": hashlib.sha256(raw.encode()).hexdigest()}


def later_note(row):
    row["history"].append({"note": "declared later change"})


def same_value_in_other_bytes(row):
    """Replace a stored 1 by true: the decoded records compare equal and the stored bytes differ."""
    assert row["history"] == [{"declared": 1}]
    row["history"] = [{"declared": True}]


def change_the_row_at_the_report_read(run_id, change):
    def prepare(route, patch):
        read = route.ports.get_object

        def get_object(**kwargs):
            answer = read(**kwargs)
            if "/reports/" in kwargs["Key"]:
                rewrite_row(route.ports, run_id, change)
            return answer

        patch.setattr(route.ports, "get_object", get_object)

    return prepare


def job_observations(route, patch):
    """Count the reads of the job description."""
    describe, seen = route.native.describe_training_job, {"reads": 0}

    def described(**kwargs):
        seen["reads"] += 1
        return describe(**kwargs)

    patch.setattr(route.native, "describe_training_job", described)
    return seen


@pytest.mark.parametrize(
    "row,state,report",
    [
        (no_report, "job_ended", "none"),
        (None, "job_ended", "original"),
        (lambda record, _made: claimed(record), "continuation_ready", "original"),
        (lambda record, _made: claimed(record, started=True), "continuation_invoking", "original"),
        (lambda record, _made: claimed(record, version=2), "continuation_ready", "original"),
        (lambda record, _made: claimed(record, version=2, started=True), "continuation_invoking", "original"),
    ],
    ids=["no_report", "first_report", "claimed", "started", "claimed_schema_2", "started_schema_2"],
)
def test_a_completed_job_reads_available_with_its_final_status_and_what_the_record_shows(
    captured_original, monkeypatch, tmp_path, row, state, report
):
    snapshot = variant(captured_original, row=row)
    answer, refusals, _ = read_once(snapshot, monkeypatch, tmp_path / "completed")
    # The whole answer. The job is named, its final status is given, and nothing says that the run has ended.
    expected = job_ended(snapshot.run_id, snapshot.record.native_job_arn, "Completed", state, report)
    assert answer == expected, refusals
    assert refusals == [] and "run_state" not in answer


@pytest.mark.parametrize("terminal", ["Failed", "Stopped"])
@pytest.mark.parametrize(
    "row,report", [(None, "original"), (no_report, "none")], ids=["first_report", "none"]
)
def test_a_failed_or_stopped_job_reads_its_final_status_and_no_end_without_the_end_report(
    captured_original, monkeypatch, tmp_path, terminal, row, report
):
    """A first worker's report on the first report pointer is a pause text. It does not show that the run ended."""
    snapshot = variant(captured_original, job=terminal, row=row)
    answer, refusals, _ = read_once(snapshot, monkeypatch, tmp_path / "ended-job")
    expected = job_ended(snapshot.run_id, snapshot.record.native_job_arn, terminal, "job_ended", report)
    assert answer == expected, refusals
    assert "run_state" not in answer


@pytest.mark.parametrize("terminal", ["Failed", "Stopped"])
def test_the_end_report_of_the_runtime_shows_the_end_only_for_a_failed_or_stopped_job_without_a_take_over(
    captured_original, monkeypatch, tmp_path, terminal
):
    """The report that the runtime writes for a job that did not finish sits on the first report pointer."""
    arn, run_id = captured_original.record.native_job_arn, captured_original.run_id
    ended = variant(captured_original, job=terminal, objects=END_REPORT, row=runtime_end_report)
    answer, refusals, _ = read_once(ended, monkeypatch, tmp_path / "ended")
    # The three ended keys are added; the state stays what the record shows after the job. The report is the
    # runtime's own: the status repeats its action and its message names no final response.
    assert answer == job_ended(
        run_id, arn, terminal, "job_ended", "original", ended_action="original_sft_ended"
    ), refusals
    assert answer["ended_action"] == "original_sft_ended" and "final response" not in answer["message"]
    # The same report under a job that completed shows no end: such a run can still be continued.
    completed = variant(captured_original, objects=END_REPORT, row=runtime_end_report)
    answer, refusals, _ = read_once(completed, monkeypatch, tmp_path / "completed")
    assert answer == job_ended(run_id, arn, "Completed", "job_ended", "original"), refusals

    # Nor does it with a recorded take-over, which the product never writes for such a job.
    def taken_over(record, made):
        runtime_end_report(record, made)
        claimed(record)

    unexplained = variant(captured_original, job=terminal, objects=END_REPORT, row=taken_over)
    answer, refusals, _ = read_once(unexplained, monkeypatch, tmp_path / "unexplained")
    assert answer == job_ended(run_id, arn, terminal, "continuation_ready", "original"), refusals


@pytest.mark.parametrize(
    "action,expected",
    [
        ("tool_agent_turn", "response_received"),
        ("input_admission_held", "input_admission_held"),
        ("guardrail_intervened", "guardrail_intervened"),
        # The action of a report that the runtime wrote itself is repeated; the message names no final response.
        ("original_sft_ended", "original_sft_ended"),
        # Only the closed words are repeated: any other action reads as a final response.
        ("declared_other_action", "response_received"),
    ],
)
def test_a_stored_final_report_of_the_second_worker_reads_ended_without_a_job_read(
    captured_original, monkeypatch, tmp_path, action, expected
):
    report = another_report(action, "Declared final report of the worker that took over.")
    snapshot = variant(captured_original, objects=report, row=finished_by_a_second_worker)
    answer, refusals, seen = read_once(snapshot, monkeypatch, tmp_path / "ended", prepare=job_observations)
    assert answer == run_ended(snapshot.run_id, snapshot.record.native_job_arn, expected), refusals
    assert answer["ended_action"] == expected
    assert ("final response" in answer["message"]) is (expected == "response_received")
    # The end is read from the record and the report alone: the job was not observed.
    assert seen == {"reads": 0}


def test_the_job_end_time_is_given_in_utc_when_the_description_holds_one(
    captured_original, monkeypatch, tmp_path
):
    snapshot = variant(captured_original)
    arn = snapshot.record.native_job_arn
    cases = [
        (datetime(2026, 1, 2, 3, 4, 5, 678000, tzinfo=timezone(timedelta(hours=-7))), "2026-01-02T10:04:05Z"),
        (datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC), "2026-01-02T03:04:05Z"),
        # A time without a zone, a value that is no time and a missing value give no end time.
        (datetime(2026, 1, 2, 3, 4, 5), None),
        ("2026-01-02T03:04:05Z", None),
        (None, None),
    ]
    for number, (value, expected) in enumerate(cases):

        def with_end_time(route, patch, value=value):
            describe = route.native.describe_training_job

            def described(**kwargs):
                answer = describe(**kwargs)
                if value is not None:
                    answer["TrainingEndTime"] = value
                return answer

            patch.setattr(route.native, "describe_training_job", described)

        answer, refusals, _ = read_once(
            snapshot, monkeypatch, tmp_path / ("end-time-" + str(number)), prepare=with_end_time
        )
        assert answer == job_ended(
            snapshot.run_id, arn, "Completed", "job_ended", "original", end_time=expected
        ), refusals


def test_a_continuation_of_schema_version_1_gets_the_closed_unavailable_answer(
    captured_original, monkeypatch, tmp_path
):
    """Such a continuation carries no start mark, so the record cannot say whether its worker started."""
    legacy = variant(captured_original, row=lambda record, _made: claimed(record, version=1))
    answer, refusals, _ = read_once(legacy, monkeypatch, tmp_path / "schema-1")
    assert answer == unavailable(legacy.run_id) and len(refusals) == 1
    # Control: the same record with a continuation of schema version 3 names its state.
    current = variant(captured_original, row=lambda record, _made: claimed(record))
    answer, refusals, _ = read_once(current, monkeypatch, tmp_path / "schema-3")
    assert answer.get("progress", {}).get("state") == "continuation_ready", refusals


@pytest.mark.parametrize("job", ["InProgress", "Stopping"])
def test_a_running_job_reads_exactly_as_before(captured_original, monkeypatch, tmp_path, job):
    arn, run_id = captured_original.record.native_job_arn, captured_original.run_id
    running = pending_progress(run_id, arn)
    running["progress"]["status"] = job
    answer, refusals, _ = read_once(variant(captured_original, job=job), monkeypatch, tmp_path / "running")
    assert answer == running and refusals == []

    # A report pointer that cannot be verified does not matter while the job runs: the report is not read.
    def damaged(record, _made):
        record["report_checkpoint_ref"]["sha256"] = "f" * 64

    snapshot = variant(captured_original, job=job, row=damaged)
    answer, refusals, _ = read_once(snapshot, monkeypatch, tmp_path / "damaged-pointer")
    assert answer == running and refusals == []


def test_the_resume_read_answers_as_before_in_every_state(captured_original, monkeypatch, tmp_path):
    """The status read of a resume request keeps every answer it had: the new answers are passive only."""
    arn, run_id = captured_original.record.native_job_arn, captured_original.run_id
    stopping = pending_progress(run_id, arn)
    stopping["progress"]["status"] = "Stopping"
    cases = [
        ("running", variant(captured_original, job="InProgress"), pending_progress(run_id, arn)),
        ("stopping", variant(captured_original, job="Stopping"), stopping),
        ("completed", variant(captured_original), unavailable(run_id)),
        ("no-report", variant(captured_original, row=no_report), unavailable(run_id)),
        ("claimed", variant(captured_original, row=lambda r, _m: claimed(r)), unavailable(run_id)),
        (
            "started",
            variant(captured_original, row=lambda r, _m: claimed(r, started=True)),
            unavailable(run_id),
        ),
        (
            "schema-1",
            variant(captured_original, row=lambda r, _m: claimed(r, version=1)),
            unavailable(run_id),
        ),
        (
            "final-report",
            variant(captured_original, objects=FINAL_REPORT, row=finished_by_a_second_worker),
            unavailable(run_id),
        ),
        ("failed", variant(captured_original, job="Failed"), unavailable(run_id)),
        ("stopped", variant(captured_original, job="Stopped"), unavailable(run_id)),
        (
            "end-report",
            variant(captured_original, job="Failed", objects=END_REPORT, row=runtime_end_report),
            unavailable(run_id),
        ),
    ]

    def resume_reads(snapshot, directory):
        """One status read of a resume request; returns the answer, the refusals and what the read consulted."""
        with monkeypatch.context() as patch, fresh_route(snapshot, patch, directory) as route:
            seen = {"reports": 0, "approvals": 0}
            verified, approved = checkpoint._verified_report, producer_snapshot._approved_read

            def counted_report(*args, **kwargs):
                seen["reports"] += 1
                return verified(*args, **kwargs)

            def counted_approval(policy):
                seen["approvals"] += 1
                return approved(policy)

            patch.setattr(checkpoint, "_verified_report", counted_report)
            patch.setattr(producer_snapshot, "_approved_read", counted_approval)
            before = kept(route)
            answer = resume_read(run_id)
            assert kept(route) == before
            return answer, route.refusals, seen

    for name, snapshot, expected in cases:
        answer, refusals, seen = resume_reads(snapshot, tmp_path / name)
        assert answer == expected, (name, refusals)
        # No report is read for a resume request.
        assert seen["reports"] == 0, name
        if expected == unavailable(run_id):
            # An ended job is refused where it always was, after exactly the reads of the same record with a
            # running job: the deployment's approval is consulted as often, neither more nor less.
            assert refusals == [NOT_PENDING], name
            twin = variant(snapshot, job="InProgress")
            running, _, twin_seen = resume_reads(twin, tmp_path / (name + "-running"))
            assert running == pending_progress(run_id, arn), name
            assert seen["approvals"] == twin_seen["approvals"] > 0, (name, seen, twin_seen)


@pytest.mark.parametrize(
    "case",
    ["first_report", "claimed", "final_report", "end_report"],
)
def test_a_read_after_fine_tuning_writes_nothing_and_logs_nothing(
    captured_original, monkeypatch, tmp_path, caplog, case
):
    snapshot = {
        "first_report": lambda: variant(captured_original),
        "claimed": lambda: variant(captured_original, row=lambda record, _made: claimed(record)),
        "final_report": lambda: variant(
            captured_original, objects=FINAL_REPORT, row=finished_by_a_second_worker
        ),
        "end_report": lambda: variant(
            captured_original, job="Failed", objects=END_REPORT, row=runtime_end_report
        ),
    }[case]()
    with monkeypatch.context() as patch, fresh_route(snapshot, patch, tmp_path / "read") as route:
        before = kept(route)
        calls = len(route.ports.calls)
        with caplog.at_level(logging.DEBUG):
            answer = status(route, snapshot.run_id)
        assert answer["status"] == "available" and answer["found"] is True, route.refusals
        # Byte-equal rows and objects, no put and no update, no staging, no job, no stop, no model call.
        assert kept(route) == before
        names = {name for name, _args in route.ports.calls[calls:]}
        assert names <= {"STS", "DescribeTable", "GetItem"}, names
        assert [record for record in caplog.records if record.name.startswith("amlas.control_plane")] == []


@pytest.mark.parametrize("state", ["RESERVED", "CREATE_ATTEMPTED", "AMBIGUOUS", "REJECTED"])
def test_a_journal_record_that_was_never_accepted_stays_unavailable_after_the_job_ended(
    captured_original, monkeypatch, tmp_path, state
):
    snapshot = variant(captured_original)
    entry = snapshot.data["ddb"][snapshot.name]
    replacement = dataclasses.replace(snapshot.record, disposition=state)
    entry["private_record"] = {"B": _encode_private_record(replacement)}
    entry["record_state"], entry["status"] = {"S": state}, {"S": _STATUS[state]}
    answer, refusals, _ = read_once(snapshot, monkeypatch, tmp_path / "journal")
    assert answer == unavailable(snapshot.run_id)
    assert refusals == ["normal run original SFT intent differs"]


def test_an_ended_job_whose_restore_validation_did_not_verify_it_stays_unavailable(
    captured_original, monkeypatch, tmp_path
):
    """The first observation fails, so the restore validation verifies nothing; the second one reads Completed."""

    def fail_the_first_observation(route, patch):
        describe, seen = route.native.describe_training_job, {"reads": 0}

        def described(**kwargs):
            seen["reads"] += 1
            if seen["reads"] == 1:
                raise TimeoutError("declared failure of the first observation")
            return describe(**kwargs)

        patch.setattr(route.native, "describe_training_job", described)
        return seen

    answer, refusals, seen = read_once(
        variant(captured_original), monkeypatch, tmp_path / "unverified", prepare=fail_the_first_observation
    )
    assert answer == unavailable(captured_original.run_id)
    assert seen == {"reads": 2} and refusals == [NOT_PENDING]


def test_a_job_state_that_names_no_end_stays_unavailable(captured_original, monkeypatch, tmp_path):
    """The restore validation sees Completed; the observation that the answer would be built from sees another."""

    def change_the_second_observation(route, patch):
        describe, seen = route.native.describe_training_job, {"reads": 0}

        def described(**kwargs):
            seen["reads"] += 1
            answer = describe(**kwargs)
            if seen["reads"] > 1:
                answer["TrainingJobStatus"] = "Deleting"
            return answer

        patch.setattr(route.native, "describe_training_job", described)
        return seen

    answer, refusals, seen = read_once(
        variant(captured_original), monkeypatch, tmp_path / "unmapped", prepare=change_the_second_observation
    )
    assert answer == unavailable(captured_original.run_id)
    assert seen == {"reads": 2} and refusals == [NOT_PENDING]


@pytest.mark.parametrize(
    "job,mapped",
    [
        ("Completed", JobState.FAILED),
        ("Completed", JobState.RUNNING),
        ("Failed", JobState.SUCCEEDED),
        ("Stopped", JobState.FAILED),
    ],
    ids=["completed_as_failed", "completed_as_running", "failed_as_succeeded", "stopped_as_failed"],
)
def test_an_observation_whose_mapped_state_differs_from_its_native_status_stays_unavailable(
    captured_original, monkeypatch, tmp_path, job, mapped
):
    """The native status names an end and the adapter's mapped state names something else.

    The adapter builds both from one value, so only a replaced observation can differ. The restore validation
    keeps its own observation; the one that the answer would be built from is replaced.
    """

    def replace_the_second_observation(state):
        def prepare(_route, patch):
            observe, seen = SageMakerQwenSftBackend.status, {"observations": 0}

            def observed_status(self, handle, **options):
                seen["observations"] += 1
                observed = observe(self, handle, **options)
                if seen["observations"] > 1 and state is not None:
                    observed = dataclasses.replace(observed, state=state)
                return observed

            patch.setattr(SageMakerQwenSftBackend, "status", observed_status)
            return seen

        return prepare

    snapshot = variant(captured_original, job=job)
    # Control: the same replacement that keeps the adapter's own state answers with the job's final status.
    answer, refusals, seen = read_once(
        snapshot, monkeypatch, tmp_path / "agreeing", prepare=replace_the_second_observation(None)
    )
    expected = job_ended(snapshot.run_id, snapshot.record.native_job_arn, job, "job_ended", "original")
    assert answer == expected, refusals
    assert seen == {"observations": 2}
    answer, refusals, seen = read_once(
        snapshot, monkeypatch, tmp_path / "differing", prepare=replace_the_second_observation(mapped)
    )
    assert answer == unavailable(snapshot.run_id)
    assert seen == {"observations": 2} and refusals == [NOT_PENDING]


@pytest.mark.parametrize("case", ["first_report", "final_report"])
def test_other_fine_tuning_settings_of_the_deployment_keep_the_status_unavailable_and_the_report_readable(
    captured_original, monkeypatch, tmp_path, case
):
    """The deployment selects other fine-tuning settings than the ones the run's job was submitted with.

    The journal check stands in front of every answer of the fine-tuning stage, also the one for a stored final
    report, and refuses. The report request does not consult those settings.
    """
    snapshot = (
        variant(captured_original)
        if case == "first_report"
        else variant(captured_original, objects=FINAL_REPORT, row=finished_by_a_second_worker)
    )
    record = json.loads(snapshot.data["ddb"]["PROMPT_RUN#" + snapshot.run_id]["record"]["S"])
    pointer = RESUMED_POINTER if case == "final_report" else "report_checkpoint_ref"
    kept_report = json.loads(stored_report(snapshot.data, record[pointer]))
    with monkeypatch.context() as patch, fresh_route(snapshot, patch, tmp_path / "settings") as route:
        # Control: with the settings of the run's job the status answers.
        answer = status(route, snapshot.run_id)
        assert answer["status"] == "available" and answer["found"] is True, route.refusals
        selected = checkpoint._selected_sft_catalog

        def other_settings():
            catalog = selected()
            commit = catalog.source_commit
            return dataclasses.replace(
                catalog, source_commit=commit[:-1] + ("0" if commit[-1] != "0" else "1")
            )

        patch.setattr(checkpoint, "_selected_sft_catalog", other_settings)
        route.refusals.clear()
        assert status(route, snapshot.run_id) == unavailable(snapshot.run_id)
        assert route.refusals == ["normal run original SFT intent differs"]
        # The kept report stays readable: the final one once it is stored, else the first worker's.
        assert runtime._read_prompt_report({"action": "get_prompt_report", "run_id": snapshot.run_id}) == {
            "event": "prompt_report",
            "status": "available",
            "run_id": snapshot.run_id,
            "found": True,
            "report": kept_report,
        }


@pytest.mark.parametrize("change", [later_note, same_value_in_other_bytes])
@pytest.mark.parametrize("case", ["first_report", "final_report"])
def test_a_record_that_changes_during_the_report_read_stays_unavailable(
    captured_original, monkeypatch, tmp_path, case, change
):
    def with_history(record, made):
        record["history"] = [{"declared": 1}]
        if case == "final_report":
            finished_by_a_second_worker(record, made)

    snapshot = variant(captured_original, objects=FINAL_REPORT, row=with_history)
    # Control: the unchanged record answers.
    answer, refusals, _ = read_once(snapshot, monkeypatch, tmp_path / "control")
    assert answer["status"] == "available", refusals
    answer, refusals, _ = read_once(
        snapshot,
        monkeypatch,
        tmp_path / "changed",
        prepare=change_the_row_at_the_report_read(snapshot.run_id, change),
        writes_nothing=False,
    )
    assert answer == unavailable(snapshot.run_id)
    assert refusals == ["normal run record changed during the ended read"]


@pytest.mark.parametrize("case", ["first_report", "final_report"])
def test_a_report_that_cannot_be_verified_stays_unavailable_and_never_falls_back(
    captured_original, monkeypatch, tmp_path, case
):
    snapshot = (
        variant(captured_original)
        if case == "first_report"
        else variant(captured_original, objects=FINAL_REPORT, row=finished_by_a_second_worker)
    )
    record = json.loads(snapshot.data["ddb"]["PROMPT_RUN#" + snapshot.run_id]["record"]["S"])
    pointer = RESUMED_POINTER if case == "final_report" else "report_checkpoint_ref"
    key = record[pointer]["uri"].split("/", 3)[3]
    entry = next(row for row in snapshot.data["checkpoint_objects"] if row["key"] == key)
    # The same size and one changed byte: only the digest tells. The first worker's report stays intact.
    entry["body"] = entry["body"][:-1] + b" "
    answer, _refusals, _ = read_once(snapshot, monkeypatch, tmp_path / "damaged")
    assert answer == unavailable(snapshot.run_id)


@pytest.mark.parametrize("case", ["first_report", "final_report"])
def test_another_session_reads_unavailable_after_the_job_ended(
    captured_original, monkeypatch, tmp_path, case
):
    snapshot = (
        variant(captured_original)
        if case == "first_report"
        else variant(captured_original, objects=FINAL_REPORT, row=finished_by_a_second_worker)
    )

    def other_session(_route, _patch):
        BedrockAgentCoreContext.set_request_context("ordinary-foreign-request", "ordinary-foreign-session")

    answer, refusals, _ = read_once(snapshot, monkeypatch, tmp_path / "foreign", prepare=other_session)
    # The record is refused before the fine-tuning stage is looked at: no detail of the run is given.
    assert answer == unavailable(snapshot.run_id) and refusals == []


# ── whole scripted runs ──────────────────────────────────────────────────────────────────────────────────────


async def requested(payload):
    return [event async for event in runtime.agent_invocation(payload) if event.get("event") != "heartbeat"]


def record_of(state):
    return json.loads(state.ports.items["PROMPT_RUN#" + state.run_id]["record"]["S"])


def kept_by_the_run(state):
    """Everything stored for the run: rows, every version of every object, jobs and model calls."""
    return (
        copy.deepcopy(state.ports.items),
        {key: hashlib.sha256(raw).hexdigest() for key, raw in state.ports.objects.items()},
        {
            key: hashlib.sha256(raw).hexdigest()
            for key, raw in state.objects.objects.items()
            if type(key) is tuple
        },
        len(state.native.calls),
        len(state.native.processing),
        state.model.calls,
    )


def test_a_run_reads_its_stored_facts_after_the_job_and_ended_once_the_second_worker_stored_its_report(
    monkeypatch, tmp_path
):
    """One real run of the scripted fixture: first worker, finished job, take-over in this process, final report."""

    refusals = noted_refusals(monkeypatch)

    async def scenario():
        state = setup(monkeypatch, tmp_path, variant="fit-only")
        try:
            await original_precommit(state, monkeypatch)
            await close_original_worker(state.work, state.reader)
            run_id = state.run_id
            arn = record_of(state)["sft"]["native_job_arn"]
            status_request = {"action": "get_prompt_run_status", "run_id": run_id}
            resume_request = {"action": "resume_prompt_run", "run_id": run_id}
            report_request = {"action": "get_prompt_report", "run_id": run_id}
            # While the job runs the answer is the one it always was.
            assert await requested(status_request) == [pending_progress(run_id, arn)]

            # The job completes and no worker has taken the run over.
            cloud_data(state, completed=True)
            state.native.states[state.original.id] = "Completed"
            before = kept_by_the_run(state)
            waiting = job_ended(run_id, arn, "Completed", "job_ended", "original")
            assert await requested(status_request) == [waiting], refusals
            assert await requested(status_request) == [waiting]
            assert kept_by_the_run(state) == before

            # A resume request restores the run in a new worker, which finishes it and stores its final report.
            resumed = await asyncio.wait_for(requested(resume_request), 180)
            assert [(event["event"], event.get("state")) for event in resumed] == [
                ("resume_state", "restoring"),
                ("run_started", None),
                ("run_completed", None),
            ]
            terminal = resumed[-1]
            assert FIT_FINAL_TEXT in terminal["response"]["message"]
            record = record_of(state)
            assert type(record.get(RESUMED_POINTER)) is dict
            assert record["continuation"]["invocation_state"] == "invoking"

            # The status says that the run has ended, from the record and the report alone: the job is not read.
            before, job_reads = kept_by_the_run(state), len(state.native.reads)
            ended = run_ended(run_id, arn, terminal["response"]["action"])
            assert ended["ended_action"] == "response_received"
            assert await requested(status_request) == [ended], refusals
            assert kept_by_the_run(state) == before and len(state.native.reads) == job_reads
            # The report that the message points to is the final one.
            assert await requested(report_request) == [
                {
                    "event": "prompt_report",
                    "status": "available",
                    "run_id": run_id,
                    "found": True,
                    "report": terminal,
                }
            ]

            # While a worker of this process is busy with the run, a poll keeps the stored facts and adds no
            # ended key, so "ended" never precedes a readable report.
            with runtime._PROMPT_REPORT_LOCK:
                runtime._ACTIVE_PROMPT_REPORTS.add(run_id)
            try:
                busy = await requested(status_request)
            finally:
                with runtime._PROMPT_REPORT_LOCK:
                    runtime._ACTIVE_PROMPT_REPORTS.discard(run_id)
            assert busy == [{key: ended[key] for key in ("event", "status", "run_id", "found", "progress")}]
            assert await requested(status_request) == [ended]

            # The status read of a resume request answers as before, and this process answers completed.
            refusals.clear()
            assert runtime._read_prompt_run(resume_request) == unavailable(run_id)
            assert refusals == [NOT_PENDING]
            assert await requested(resume_request) == [
                {"event": "resume_state", "state": "completed", "run_id": run_id}
            ]

            # A final report that cannot be verified is never replaced by the first worker's report.
            descriptor = record[RESUMED_POINTER]
            key = (descriptor["uri"].split("/", 3)[3], descriptor["version_id"])
            final = state.objects.objects[key]
            state.objects.objects[key] = final[:-1] + b" "
            assert await requested(status_request) == [unavailable(run_id)]
            state.objects.objects[key] = final
            assert await requested(status_request) == [ended]
            assert kept_by_the_run(state) == before
        finally:
            await close(state)

    asyncio.run(scenario())


async def status_after_the_resume(state, seen):
    """One status request in the same process after the resume request ended."""
    before = kept_by_the_run(state)
    answer = await requested({"action": "get_prompt_run_status", "run_id": state.run_id})
    return SimpleNamespace(status=answer, wrote_nothing=kept_by_the_run(state) == before)


@pytest.mark.parametrize("case", ["after_the_start", "after_a_submitted_job"])
def test_a_take_over_that_started_and_stored_no_report_reads_its_recorded_start(
    monkeypatch, tmp_path, caplog, case
):
    """The worker that took over started and its final report was never stored, as when that worker is lost.

    The record then shows the start and nothing after it, also when the worker had already submitted a job.
    """
    retain = checkpoint.retain_normal_prompt_report

    def refuse_the_final_report(run_id, session_hash, report, *, resumed=False):
        if resumed:
            raise ValueError("declared refusal of the final report")
        return retain(run_id, session_hash, report)

    monkeypatch.setattr(checkpoint, "retain_normal_prompt_report", refuse_the_final_report)
    refusals = noted_refusals(monkeypatch)
    options = (
        {}
        if case == "after_the_start"
        else {
            "variant": "spec-first",
            "scripted_calls": 1,
            "while_resuming": complete_the_submitted_generation,
        }
    )
    run = stopped_replacement(monkeypatch, tmp_path, caplog, after=status_after_the_resume, **options)
    assert run.new_training == (0 if case == "after_the_start" else 1)
    # The start of the take-over is recorded and no final report is stored.
    assert RESUMED_POINTER not in run.record
    assert run.record["continuation"]["invocation_state"] == "invoking"
    assert all(event.get("status") != "response_received" for event in run.resume)
    arn = run.record["sft"]["native_job_arn"]
    assert run.after.status == [
        job_ended(run.state.run_id, arn, "Completed", "continuation_invoking", "original")
    ], refusals
    assert run.after.wrote_nothing


@pytest.mark.parametrize("terminal", ["Failed", "Stopped"])
def test_a_failed_or_stopped_job_reads_ended_once_the_runtime_stored_its_end_report(
    monkeypatch, tmp_path, terminal
):
    """The first worker stopped while the job ran. The job ended without a result and a resume reported that."""
    refusals = noted_refusals(monkeypatch)

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            await original_precommit(state, monkeypatch)
            run_id = state.run_id
            # The stored state of a worker stop in the wait for the job: the checkpoint is saved, no report is.
            data = cloud_data(state)
            data["states"][data["original_job"]] = terminal
            answer = child(data, tmp_path / ("replacement-" + terminal.lower()))
            states = [
                event.get("state") for event in answer["events"] if event.get("event") == "resume_state"
            ]
            assert states == ["restoring", "completed"]
            report = next(event for event in answer["report"] if event.get("event") == "prompt_report")[
                "report"
            ]
            assert report["response"]["action"] == "original_sft_ended"
            # This process ends its own first worker and reads what the replacement process left.
            await close_original_worker(state.work, state.reader)
            transport = answer["transport"]
            state.ports.items = copy.deepcopy(transport["ddb"])
            state.ports.objects = {
                (entry["key"], entry["version"]): entry["raw"] for entry in transport["checkpoint_objects"]
            }
            for entry in transport["stage_objects"]:
                if (entry["key"], entry["version"]) not in state.objects.objects:
                    state.objects.install(entry["key"], entry["raw"], entry["version"])
            state.native.states = copy.deepcopy(transport["states"])
            record = record_of(state)
            assert "continuation" not in record and RESUMED_POINTER not in record
            arn = record["sft"]["native_job_arn"]
            before = kept_by_the_run(state)
            # The stored report is the runtime's own end report: the status repeats its action.
            ended = job_ended(
                run_id, arn, terminal, "job_ended", "original", ended_action="original_sft_ended"
            )
            assert ended["message"].startswith("This run has ended. The final report is kept")
            assert await requested({"action": "get_prompt_run_status", "run_id": run_id}) == [ended], refusals
            assert await requested({"action": "get_prompt_report", "run_id": run_id}) == [
                {
                    "event": "prompt_report",
                    "status": "available",
                    "run_id": run_id,
                    "found": True,
                    "report": report,
                }
            ]
            assert kept_by_the_run(state) == before
        finally:
            await close(state)

    asyncio.run(scenario())
