"""A fine-tuning submission whose outcome was never recorded, met by the worker that takes over the run.

The request that starts the fine-tuning job is sent once. When its answer is lost, when the write of its
outcome fails, or when the worker ends right after the call, the run's journal record of the job stays
CREATE_ATTEMPTED or AMBIGUOUS. These tests prepare that state from a real scripted submission: the fixture
run submits its job through the registered tools, its worker ends with only the prepared checkpoint stored,
and the test then rewrites the one stored journal record to what the product would have left. No job, row
or checkpoint is made up.

Every resume of such a run passes the promotion of the prepared checkpoint. The tests require that the
promotion records the job as ACCEPTED once, after the complete restore verification and a closed check of
the job description, and that the run then continues like an accepted run; that a reserved record, a
rejected record and a record without its submission snapshot stay refused; that a job which does not
verify, is not there yet or belongs to another run is never recorded; that the first worker's own checkpoint
save records nothing; and that nothing is created, stopped or staged on any of these paths.

The training service, the table and the object store are in-process fixtures with the SDK's request shapes.
The description shape follows the recorded descriptions of real jobs in
`fixtures/sagemaker_training_tag_read_real.json`. Nothing here proves a lost answer of the real service,
native permissions or the loss of a real worker.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import dataclasses
import datetime
import hashlib
import inspect
import json
import textwrap
from pathlib import Path

import pytest
import test_normal_wake_stream_transition as stream
from bedrock_agentcore.runtime import BedrockAgentCoreContext
from botocore.exceptions import ClientError
from normal_sft_cold_fixture import FIT_FINAL_TEXT, close, cloud_data, setup
from test_normal_prepared_promotion import _exact_object, _fresh_unpromoted_original
from test_normal_sft_cold_continuation import child
from test_runtime_prompt_entry import inert_runtime_setup as inert_runtime_setup

from amlas import app as runtime
from amlas.backends.adapters.campaign_state import _STATUS
from amlas.backends.adapters.failure_cause import RUN_RECORD_CHANGED, SFT_CATALOG_CHANGED, record_change
from amlas.backends.adapters.qwen_sft import SageMakerQwenSftBackend
from amlas.control_plane import normal_run_checkpoint as normal
from amlas.control_plane.campaign_state import _decode_private_record, _encode_private_record
from amlas.control_plane.normal_run_checkpoint import _task_causal_prefix, activate_normal_run

RECORDED = json.loads(
    (Path(__file__).parent / "fixtures" / "sagemaker_training_tag_read_real.json").read_text(encoding="utf-8")
)
# The loader's refusal, unchanged: what a record that may not be continued raises.
REFUSAL = "normal native-bound original TASK is unavailable"
# What the journal holds, by how the submission ended. A complete submission is ACCEPTED at revision 3
# (reserved 0, create attempted 1, snapshot attached 2, outcome 3).
SHAPES = {
    # The worker ended after the create call and before its outcome write, or that write failed.
    "CREATE_ATTEMPTED": {"disposition": "CREATE_ATTEMPTED", "revision": 2, "error_code": None},
    # The create call got no clear answer.
    "AMBIGUOUS": {"disposition": "AMBIGUOUS", "revision": 3, "error_code": "ReadTimeoutError"},
    # The service refused the request.
    "REJECTED": {"disposition": "REJECTED", "revision": 3, "error_code": "ValidationException"},
    # Nothing was sent.
    "RESERVED": {"disposition": "RESERVED", "revision": 0, "error_code": None, "submission_snapshot": None},
    # The create attempt was marked and the snapshot of the request was never attached: nothing was sent.
    "CREATE_ATTEMPTED without snapshot": {
        "disposition": "CREATE_ATTEMPTED",
        "revision": 1,
        "error_code": None,
        "submission_snapshot": None,
    },
    "AMBIGUOUS without snapshot": {
        "disposition": "AMBIGUOUS",
        "revision": 2,
        "error_code": "ReadTimeoutError",
        "submission_snapshot": None,
    },
}
REFUSED_SHAPES = ("RESERVED", "REJECTED", "CREATE_ATTEMPTED without snapshot", "AMBIGUOUS without snapshot")
MOMENT = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.UTC)


def journal_record(state, name):
    """The stored journal row of the job and its decoded record."""
    store = state.work.engines[0].tool_backend._sft_store
    with state.ports.lock:
        row = copy.deepcopy(state.ports.items[name])
    return row, _decode_private_record(bytes(row["private_record"]["B"]), store._execution_binding)


def shaped(record, shape):
    return dataclasses.replace(record, _persisted_body=None, **SHAPES[shape])


def write_journal(state, record):
    """Store `record` as the journal row of its job, as the product's own transitions write a row."""
    with state.ports.lock:
        row = state.ports.items[record.native_job_name]
        row["private_record"] = {"B": _encode_private_record(record)}
        row["record_revision"] = {"N": str(record.revision)}
        row["record_state"] = {"S": record.disposition}
        row["status"] = {"S": _STATUS[record.disposition]}
        return copy.deepcopy(row)


def leave_unconfirmed(state, name, shape):
    """Rewrite the accepted journal record of a real submission to the state `shape` names."""
    _row, accepted = journal_record(state, name)
    assert (accepted.disposition, accepted.revision, accepted.error_code) == ("ACCEPTED", 3, None)
    assert accepted.submission_snapshot is not None
    record = shaped(accepted, shape)
    return write_journal(state, record), record


def journal_calls(state, name, operation, start=0):
    return [
        values
        for called, values in state.ports.calls[start:]
        if called == operation and values["Key"]["job_name"]["S"] == name
    ]


def writes(state):
    return sum(operation in ("PutItem", "UpdateItem", "PutObject") for operation, _ in state.ports.calls)


def stored_objects(state):
    return {key for key in state.objects.objects if type(key) is tuple}


def run_row(state, key):
    with state.ports.lock:
        return json.loads(state.ports.items[key]["record"]["S"])


class ServiceAnswers:
    """The fixture's training service for the run's job, answering in the shape of real descriptions.

    Beside the request fields the fixture repeats, a description carries the fields the service writes itself
    and the two options the request never sets, at their off value. `describe` and `tags` change one answer
    for a negative case; `absent` makes the job unknown to the service. `asked` holds the job name of every
    description the service was asked for, also of a job it does not know.
    """

    def __init__(self, monkeypatch, state, name):
        self.name, self.describe, self.tags, self.absent = name, None, None, False
        self.operations, self.asked = [], []
        actual_describe, actual_tags, actual_check = (
            state.native.describe_training_job,
            state.native.list_tags,
            state.native.check,
        )

        def check(operation, values):
            self.operations.append(operation)
            return actual_check(operation, values)

        def describe(**values):
            self.asked.append(values["TrainingJobName"])
            if values["TrainingJobName"] != name:
                return actual_describe(**values)
            if self.absent:
                state.native.check("DescribeTrainingJob", values)
                raise ClientError(
                    {"Error": {"Code": "ValidationException", "Message": "Requested resource not found."}},
                    "DescribeTrainingJob",
                )
            answer = actual_describe(**values)
            running = answer["TrainingJobStatus"] == "InProgress"
            answer.update(
                {
                    "SecondaryStatus": "Training" if running else answer["TrainingJobStatus"],
                    "SecondaryStatusTransitions": [
                        {"Status": status, "StartTime": MOMENT, "StatusMessage": "neutral"}
                        for status in ("Starting", "Downloading", "Training")
                    ],
                    "CreationTime": MOMENT,
                    "LastModifiedTime": MOMENT,
                    "TrainingStartTime": MOMENT,
                    "EnableManagedSpotTraining": False,
                    "ProfilingStatus": "Disabled",
                    "ResponseMetadata": {"RequestId": "neutral", "HTTPStatusCode": 200, "RetryAttempts": 0},
                }
            )
            if not running:
                answer.update(
                    {"TrainingEndTime": MOMENT, "TrainingTimeInSeconds": 60, "BillableTimeInSeconds": 60}
                )
            if self.describe is not None:
                self.describe(answer)
            return answer

        def list_tags(**values):
            answer = actual_tags(**values)
            if self.tags is not None and values["ResourceArn"].rsplit("/", 1)[-1] == name:
                self.tags(answer)
            return answer

        monkeypatch.setattr(state.native, "check", check)
        monkeypatch.setattr(state.native, "describe_training_job", describe)
        monkeypatch.setattr(state.native, "list_tags", list_tags)


def promote(context, policy):
    with activate_normal_run(context):
        context.promote_prepared_task(policy=policy)


def assert_accepted_once(state, name, stored, unconfirmed):
    """The journal row is the unconfirmed record moved to ACCEPTED by exactly one transition."""
    row, accepted = journal_record(state, name)
    assert accepted == dataclasses.replace(
        unconfirmed, disposition="ACCEPTED", revision=unconfirmed.revision + 1, error_code=None
    )
    assert row == {
        **stored,
        "private_record": {"B": _encode_private_record(accepted)},
        "record_revision": {"N": str(unconfirmed.revision + 1)},
        "record_state": {"S": "ACCEPTED"},
        "status": {"S": "RUNNING"},
    }
    return row


def assert_task_published(state, key, before, prepared_raw):
    prior, promoted = json.loads(before["record"]["S"]), run_row(state, key)
    assert promoted == {**prior, "task_checkpoint_ref": promoted["task_checkpoint_ref"]}
    assert _exact_object(state, promoted["task_checkpoint_ref"]) == prepared_raw
    assert _exact_object(state, promoted["prepared_checkpoint_ref"]) == prepared_raw


def assert_nothing_recorded(state, name, key, stored, before, objects, updates):
    """No journal change or attempt, no TASK, no object, no request to create or stop a job."""
    row, _record = journal_record(state, name)
    assert row == stored, "the journal record changed"
    assert len(journal_calls(state, name, "UpdateItem")) == updates, "a journal write was attempted"
    with state.ports.lock:
        assert state.ports.items[key] == before, "the run's row changed"
    assert stored_objects(state) == objects, "an object was written"
    assert len(state.native.calls) == 1 and state.native.stops == []


@pytest.mark.parametrize(
    ("shape", "native_state"),
    [("CREATE_ATTEMPTED", "InProgress"), ("AMBIGUOUS", "InProgress"), ("AMBIGUOUS", "Completed")],
)
def test_the_promotion_records_a_verified_job_as_accepted_once_and_a_later_one_writes_nothing(
    monkeypatch, tmp_path, shape, native_state
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            stored, unconfirmed = leave_unconfirmed(state, original.id, shape)
            state.native.states[original.id] = native_state
            service = ServiceAnswers(monkeypatch, state, original.id)
            objects, updates = stored_objects(state), len(journal_calls(state, original.id, "UpdateItem"))
            reads, calls, model_calls = len(state.native.reads), len(state.ports.calls), state.model.calls

            promote(context, policy)

            accepted_row = assert_accepted_once(state, original.id, stored, unconfirmed)
            assert len(journal_calls(state, original.id, "UpdateItem")) == updates + 1
            # Two reads of the journal record: the promotion's loader and the TASK save's loader.
            assert len(journal_calls(state, original.id, "GetItem", calls)) == 2
            assert_task_published(state, key, before, prepared_raw)
            assert original.id in state.native.reads[reads:]
            assert set(service.operations) == {"DescribeTrainingJob", "ListTags"}
            assert len(state.native.calls) == 1 and state.native.stops == []
            assert all("/tasks/" in name for name, _version in stored_objects(state) - objects)
            assert state.model.calls == model_calls and state.loaded == [] and state.invoked == []
            # The closed check names the request fields by hand: the request this run recorded holds them and Tags.
            assert set(json.loads(unconfirmed.submission_snapshot.request_json)) == {
                *normal._SFT_REQUEST_FIELDS,
                "Tags",
            }

            # A later resume finds the record accepted and writes nothing.
            written, objects = writes(state), stored_objects(state)
            with state.ports.lock:
                promoted = copy.deepcopy(state.ports.items[key])
            promote(context, policy)
            row, _record = journal_record(state, original.id)
            assert row == accepted_row and writes(state) == written and stored_objects(state) == objects
            with state.ports.lock:
                assert state.ports.items[key] == promoted
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def fail_first_journal_write(monkeypatch, state, name, fault):
    """Make the first conditional write to the job's journal row end as `fault` names."""
    actual = state.ports.update_item
    met = []

    def update(**values):
        if values["Key"]["job_name"]["S"] != name or met:
            return actual(**values)
        met.append(fault)
        if fault == "another worker wrote the same first":
            actual(**values)  # the other worker's identical conditional write wins
            return actual(**values)  # this worker's write then fails its condition
        if fault == "the answer to the applied write was lost":
            actual(**values)
            raise TimeoutError("neutral lost answer")
        if fault == "the write never reached the table":
            state.ports._ddb("UpdateItem", values)
            raise TimeoutError("neutral unreachable table")
        _row, current = journal_record(state, name)
        assert current.disposition == "CREATE_ATTEMPTED"
        if fault == "the first worker recorded its lost answer first":
            write_journal(state, shaped(current, "AMBIGUOUS"))
            return actual(**values)
        assert fault == "an accepted record of another submission stands under the name"
        snapshot = current.submission_snapshot
        other = dataclasses.replace(snapshot, training_record_count=snapshot.training_record_count + 1)
        write_journal(
            state,
            dataclasses.replace(
                current, _persisted_body=None, disposition="ACCEPTED", revision=3, submission_snapshot=other
            ),
        )
        return actual(**values)

    monkeypatch.setattr(state.ports, "update_item", update)
    return met


@pytest.mark.parametrize(
    "fault", ["another worker wrote the same first", "the answer to the applied write was lost"]
)
def test_a_write_that_fails_after_the_record_became_accepted_is_settled_by_one_read(
    monkeypatch, tmp_path, fault
):
    """Two workers at the promotion: one conditional write wins, the other reads once and goes on."""

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            stored, unconfirmed = leave_unconfirmed(state, original.id, "CREATE_ATTEMPTED")
            ServiceAnswers(monkeypatch, state, original.id)
            met = fail_first_journal_write(monkeypatch, state, original.id, fault)
            calls = len(state.ports.calls)

            promote(context, policy)

            assert met == [fault], "the journal write under test was never reached"
            # One transition was applied, whoever applied it; the record is the same accepted record.
            assert_accepted_once(state, original.id, stored, unconfirmed)
            # Three reads of the journal record: the loader, the one settling read, the TASK save's loader.
            assert len(journal_calls(state, original.id, "GetItem", calls)) == 3
            assert_task_published(state, key, before, prepared_raw)
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def test_a_write_that_fails_with_the_record_not_accepted_refuses_and_a_later_resume_tries_again(
    monkeypatch, tmp_path
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            stored, unconfirmed = leave_unconfirmed(state, original.id, "CREATE_ATTEMPTED")
            ServiceAnswers(monkeypatch, state, original.id)
            objects = stored_objects(state)

            def refused_after(fault):
                """The promotion refuses; it read the journal record twice: its loader and the settling read."""
                calls = len(state.ports.calls)
                with monkeypatch.context() as patch:
                    met = fail_first_journal_write(patch, state, original.id, fault)
                    with pytest.raises(ValueError, match=REFUSAL):
                        promote(context, policy)
                    assert met, "the journal write under test was never reached"
                assert len(journal_calls(state, original.id, "GetItem", calls)) == 2, fault
                assert stored_objects(state) == objects
                with state.ports.lock:
                    assert state.ports.items[key] == before

            refused_after("the write never reached the table")
            row, _record = journal_record(state, original.id)
            assert row == stored

            # An accepted record that does not hold this submission's snapshot is not this worker's write.
            refused_after("an accepted record of another submission stands under the name")
            write_journal(state, unconfirmed)

            # The first worker's own outcome write lands between this worker's read and its write.
            refused_after("the first worker recorded its lost answer first")
            ambiguous_row, ambiguous = journal_record(state, original.id)
            assert ambiguous == shaped(unconfirmed, "AMBIGUOUS") and stored_objects(state) == objects
            with state.ports.lock:
                assert state.ports.items[key] == before

            # Nothing was lost: the next resume reads the record as it now is and records the job.
            promote(context, policy)
            assert_accepted_once(state, original.id, ambiguous_row, ambiguous)
            assert_task_published(state, key, before, prepared_raw)
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def test_a_catalog_or_run_row_that_changes_during_the_write_fails_the_promotion_with_its_cause(
    monkeypatch, tmp_path
):
    """The write states a fact about the verified job; it never lets a changed selection be published.

    The promotion's own recheck runs again after the write, so a change that the journal does not look at
    (the selected fine-tuning catalog) still ends the promotion with its typed cause before the TASK save.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            stored, unconfirmed = leave_unconfirmed(state, original.id, "AMBIGUOUS")
            ServiceAnswers(monkeypatch, state, original.id)
            objects = stored_objects(state)
            actual = state.ports.update_item
            changed = []

            with monkeypatch.context() as patch:

                def update_then_select_another_catalog(**values):
                    answer = actual(**values)
                    if values["Key"]["job_name"]["S"] == original.id and not changed:
                        patch.setenv("AMLAS_QWEN_SFT_SOURCE_COMMIT", "d" * 40)
                        changed.append("catalog")
                    return answer

                patch.setattr(state.ports, "update_item", update_then_select_another_catalog)
                with pytest.raises(ValueError) as refused:
                    promote(context, policy)
            assert changed == ["catalog"], "the journal write under test was never reached"
            assert record_change(refused.value) == SFT_CATALOG_CHANGED
            with state.ports.lock:
                assert state.ports.items[key] == before
            assert stored_objects(state) == objects
            # The write itself was applied: the job was verified before it.
            assert_accepted_once(state, original.id, stored, unconfirmed)
            # The same prepared state again, for the other change.
            write_journal(state, unconfirmed)
            changed.clear()

            def update(**values):
                if values["Key"]["job_name"]["S"] == original.id and not changed:
                    row = copy.deepcopy(before)
                    body = json.loads(row["record"]["S"])
                    body["admitted_prompt"] += " Declared concurrent row revision."
                    row["record"]["S"] = json.dumps(
                        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
                    )
                    row["record_sha256"] = {"S": hashlib.sha256(row["record"]["S"].encode()).hexdigest()}
                    with state.ports.lock:
                        state.ports.items[key] = row
                    changed.append(copy.deepcopy(row))
                return actual(**values)

            with monkeypatch.context() as patch:
                patch.setattr(state.ports, "update_item", update)
                with pytest.raises(ValueError) as refused:
                    promote(context, policy)
            assert len(changed) == 1, "the journal write under test was never reached"
            assert record_change(refused.value) == RUN_RECORD_CHANGED
            with state.ports.lock:
                assert state.ports.items[key] == changed[0]
            assert "task_checkpoint_ref" not in run_row(state, key) and stored_objects(state) == objects
            # The write itself was applied: the job was verified before it, and the fact stays true.
            assert_accepted_once(state, original.id, stored, unconfirmed)

            # The next resume reads the row as it now is and continues an accepted run.
            promote(context, policy)
            assert_task_published(state, key, changed[0], prepared_raw)
            assert_accepted_once(state, original.id, stored, unconfirmed)
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def test_a_reserved_or_rejected_record_and_a_record_without_snapshot_stay_refused_before_any_job_read(
    monkeypatch, tmp_path
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, _prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            _row, accepted = journal_record(state, original.id)
            ServiceAnswers(monkeypatch, state, original.id)
            objects, updates = stored_objects(state), len(journal_calls(state, original.id, "UpdateItem"))
            for shape in REFUSED_SHAPES:
                stored = write_journal(state, shaped(accepted, shape))
                reads = len(state.native.reads)
                with pytest.raises(ValueError, match=REFUSAL):
                    promote(context, policy)
                assert state.native.reads[reads:] == [], shape + ": the job was read"
                assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)
        finally:
            await close(state)

    asyncio.run(scenario())


def other_session(tags):
    for tag in tags["Tags"]:
        if tag["Key"] == "amlas:runtime-session-id":
            tag["Value"] = "another-ordinary-session"


# One change of what the service answers for the job under the run's name. None of these jobs is this run's
# request: each must leave the journal as it is. The first four fail the restore verification; the others pass
# it and are refused by the closed check of the description.
UNVERIFIED_JOBS = {
    "the session tag of another run": ("tags", other_session),
    "one tag more": ("tags", lambda tags: tags["Tags"].append({"Key": "ordinary", "Value": "extra"})),
    "another role": ("describe", lambda job: job.update(RoleArn=job["RoleArn"] + "-other")),
    "a longer run time": (
        "describe",
        lambda job: job.update(StoppingCondition={"MaxRuntimeInSeconds": 432000}),
    ),
    "a network configuration": (
        "describe",
        lambda job: job.update(
            VpcConfig={"SecurityGroupIds": ["sg-ordinary"], "Subnets": ["subnet-ordinary"]}
        ),
    ),
    "a checkpoint location": (
        "describe",
        lambda job: job.update(CheckpointConfig={"S3Uri": "s3://ordinary-bucket/checkpoints"}),
    ),
    "a retry strategy": ("describe", lambda job: job.update(RetryStrategy={"MaximumRetryAttempts": 2})),
    "managed spot training": ("describe", lambda job: job.update(EnableManagedSpotTraining=True)),
    "a profiler": ("describe", lambda job: job.update(ProfilingStatus="Enabled")),
    "an option the check does not know": ("describe", lambda job: job.update(OrdinaryLaterOption={})),
    "an unset option of another type": ("describe", lambda job: job.update(EnableManagedSpotTraining=0)),
}


# Both states that the promotion may record: the checks that keep a job from being recorded hold for each.
@pytest.mark.parametrize("shape", ["CREATE_ATTEMPTED", "AMBIGUOUS"])
def test_a_job_that_does_not_verify_is_not_there_or_belongs_to_another_run_is_never_recorded(
    monkeypatch, tmp_path, shape
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            stored, unconfirmed = leave_unconfirmed(state, original.id, shape)
            service = ServiceAnswers(monkeypatch, state, original.id)
            objects, updates = stored_objects(state), len(journal_calls(state, original.id, "UpdateItem"))

            for label, (answer, change) in UNVERIFIED_JOBS.items():
                setattr(service, answer, change)
                reads = len(state.native.reads)
                with pytest.raises(ValueError):
                    promote(context, policy)
                setattr(service, answer, None)
                assert original.id in state.native.reads[reads:], label + ": the job was never read"
                assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)

            # The run's own job, verified, that ended without a result: the promotion admits only a job
            # that is running or completed, so nothing is recorded.
            for ended in ("Stopped", "Failed"):
                state.native.states[original.id] = ended
                reads = len(state.native.reads)
                with pytest.raises(ValueError):
                    promote(context, policy)
                assert original.id in state.native.reads[reads:], ended + ": the job was never read"
                assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)
            state.native.states[original.id] = "InProgress"

            # A job of another run under a similar name (the last character differs), none under this run's name.
            similar = original.id[:-1] + ("0" if original.id[-1] != "0" else "1")
            request = json.loads(json.dumps(state.native.calls[0]).replace(original.id, similar))
            state.native.calls.append(request)
            state.native.states[similar] = "InProgress"
            service.absent = True
            asked = len(service.asked)
            with pytest.raises(ValueError):
                promote(context, policy)
            assert similar not in state.native.reads, "a job of another run was read"
            # The service was asked for the run's own name, which it does not know, and for no other name.
            assert set(service.asked[asked:]) == {original.id}, "the run's own name was not the one asked"
            state.native.calls.pop()
            del state.native.states[similar]
            assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)

            # The job is not there yet: the resume fails as before and nothing is written.
            asked = len(service.asked)
            with pytest.raises(ValueError):
                promote(context, policy)
            assert set(service.asked[asked:]) == {original.id}, "the run's own name was not the one asked"
            assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)

            # Once the service shows this run's own job, a later resume records it.
            service.absent = False
            promote(context, policy)
            assert_accepted_once(state, original.id, stored, unconfirmed)
            assert_task_published(state, key, before, prepared_raw)
            assert set(service.operations) == {"DescribeTrainingJob", "ListTags"}
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def test_the_first_workers_own_checkpoint_save_records_nothing(monkeypatch, tmp_path):
    """Only the promotion of a prepared checkpoint records a job; the save of the submitting worker refuses."""

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            _row, accepted = journal_record(state, original.id)
            ServiceAnswers(monkeypatch, state, original.id)
            prepared = json.loads(prepared_raw)
            objects, updates = stored_objects(state), len(journal_calls(state, original.id, "UpdateItem"))
            for shape in ("CREATE_ATTEMPTED", "AMBIGUOUS"):
                stored = write_journal(state, shaped(accepted, shape))
                reads = len(state.native.reads)
                with activate_normal_run(context), pytest.raises(ValueError, match=REFUSAL):
                    context.save_admitted_task(
                        copy.deepcopy(prepared["sdk_snapshot"]),
                        prepared["pending_tool_use_id"],
                        _task_causal_prefix(prepared),
                        original_job_name=original.id,
                        policy=policy,
                    )
                assert state.native.reads[reads:] == [], shape + ": the job was read"
                assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)
        finally:
            await close(state)

    asyncio.run(scenario())


def test_an_accepted_record_is_promoted_with_the_same_reads_and_no_journal_write(monkeypatch, tmp_path):
    """The accepted path: two journal reads, two job descriptions with their tag reads, no journal write."""

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            stored, accepted = journal_record(state, original.id)
            assert accepted.disposition == "ACCEPTED"
            service = ServiceAnswers(monkeypatch, state, original.id)
            calls, updates = len(state.ports.calls), len(journal_calls(state, original.id, "UpdateItem"))
            promote(context, policy)
            row, _record = journal_record(state, original.id)
            assert row == stored
            assert len(journal_calls(state, original.id, "UpdateItem")) == updates
            assert len(journal_calls(state, original.id, "GetItem", calls)) == 2
            assert service.operations == ["DescribeTrainingJob", "ListTags"] * 2
            assert_task_published(state, key, before, prepared_raw)
        finally:
            await close(state)

    asyncio.run(scenario())


def collect(request):
    async def read():
        return [event async for event in runtime.agent_invocation(request)]

    return read()


@pytest.mark.parametrize("shape", ["CREATE_ATTEMPTED", "AMBIGUOUS"])
def test_a_resume_continues_a_run_whose_outcome_was_never_recorded_and_refuses_the_other_states(
    monkeypatch, tmp_path, shape
):
    """The rule that changed on 2026-11-27, named with a prepared checkpoint.

    Before, a resume continued only an ACCEPTED record. Now the resume of a run with a prepared checkpoint
    also continues a CREATE_ATTEMPTED or AMBIGUOUS record that holds its submission snapshot and whose job
    verifies. RESERVED, REJECTED and records without a snapshot stay refused, and the status read never
    records anything.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, _policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            run_id = context.run_id
            assert BedrockAgentCoreContext.get_session_id() == context.transport_session_id
            _row, accepted = journal_record(state, original.id)
            ServiceAnswers(monkeypatch, state, original.id)
            objects, updates = stored_objects(state), len(journal_calls(state, original.id, "UpdateItem"))
            restoring = {"event": "resume_state", "state": "restoring", "run_id": run_id}
            unavailable = {
                "event": "prompt_run_status",
                "status": "unavailable",
                "run_id": run_id,
                "found": False,
            }

            for refused in REFUSED_SHAPES:
                stored = write_journal(state, shaped(accepted, refused))
                reads = len(state.native.reads)
                runtime._RESUME_WORKERS.clear()  # each resume request stands for a new runtime process
                events = await collect({"action": "resume_prompt_run", "run_id": run_id})
                assert events == [
                    restoring,
                    {
                        "event": "resume_state",
                        "state": "failed",
                        "run_id": run_id,
                        "diagnostic": {
                            "restore_stage": "checkpoint_promote",
                            "exception_class": "ValueError",
                        },
                    },
                ], refused
                assert state.native.reads[reads:] == [], refused + ": the job was read"
                assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)

            stored, unconfirmed = write_journal(state, shaped(accepted, shape)), shaped(accepted, shape)
            # The status read of the same run records nothing and answers as before.
            assert await collect({"action": "get_prompt_run_status", "run_id": run_id}) == [unavailable]
            assert_nothing_recorded(state, original.id, key, stored, before, objects, updates)

            runtime._RESUME_WORKERS.clear()
            calls = state.model.calls
            events = await collect({"action": "resume_prompt_run", "run_id": run_id})
            assert events[:1] == [restoring]
            assert_accepted_once(state, original.id, stored, unconfirmed)
            assert_task_published(state, key, before, prepared_raw)
            # After the publication the request answers as for a run whose record was accepted from the
            # start: one status answer, never a failed restore at the promotion.
            assert len(events) == 2 and events[1]["event"] == "prompt_run_status", events
            assert events[1]["run_id"] == run_id and events[1]["status"] in ("available", "unavailable")
            if events[1]["status"] == "available":
                progress = events[1]["progress"]
                assert progress["pending"] is True and progress["disposition"] == "awaiting_original"
                assert progress["native_job_arn"] == accepted.native_job_arn
            assert state.model.calls == calls and state.invoked == []
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def test_a_held_first_worker_and_a_completed_job_end_with_the_final_report_of_the_worker_that_took_over(
    monkeypatch, tmp_path
):
    """The whole path in a new process: record the job, publish the TASK, claim, continue, report.

    The first worker ended with only the prepared checkpoint and its own report. The job then completed.
    The replacement process receives the stored records alone.
    """
    monkeypatch.setenv("AMLAS_COLD_MODEL_VARIANT", "fit-only")

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, _policy, original, key, _before, _prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            assert original.extra["recipe_id"] == "fit_v1"
            stored, unconfirmed = leave_unconfirmed(state, original.id, "AMBIGUOUS")
            state.original, state.run_id = original, context.run_id
            data = cloud_data(state, completed=True)
            # The submitting worker of such a run never reached the TASK object: its save refused first.
            data["stage_objects"] = [item for item in data["stage_objects"] if "/tasks/" not in item["key"]]
            first = json.loads(data["ddb"][key]["record"]["S"])
            assert "prepared_checkpoint_ref" in first and "task_checkpoint_ref" not in first

            answer = child(data, tmp_path / "replacement")

            closed = [
                {name: event.get(name) for name in ("event", "state", "status") if name in event}
                for event in answer["events"]
                if event.get("event") != "heartbeat"
            ]
            assert closed[:1] == [{"event": "resume_state", "state": "restoring"}]
            assert [value["event"] for value in closed[1:]] == ["run_started", "run_completed"], json.dumps(
                {"events": closed, "restore": answer["restore_diagnostic"]}, sort_keys=True
            )
            assert answer["loaded"] and answer["invoked"]
            # The same job is used: nothing is created, stopped or sent again.
            assert answer["new_training"] == answer["new_processing"] == answer["stops"] == []
            row = answer["ddb_after"][original.id]
            assert row == {
                **stored,
                "private_record": {
                    "B": _encode_private_record(
                        dataclasses.replace(unconfirmed, disposition="ACCEPTED", revision=4, error_code=None)
                    )
                },
                "record_revision": {"N": "4"},
                "record_state": {"S": "ACCEPTED"},
                "status": {"S": "RUNNING"},
            }
            terminal = answer["events"][-1]
            assert terminal["event"] == "run_completed" and terminal["run_id"] == context.run_id
            assert FIT_FINAL_TEXT in terminal["response"]["message"]
            assert answer["report"] == [
                {
                    "event": "prompt_report",
                    "status": "available",
                    "run_id": context.run_id,
                    "found": True,
                    "report": terminal,
                }
            ]
            # Both reports are kept: the first worker's pointer is unchanged, the final one has its own.
            after = json.loads(answer["ddb_after"][key]["record"]["S"])
            assert "task_checkpoint_ref" in after and "resumed_report_checkpoint_ref" in after
            assert after.get("report_checkpoint_ref") == first.get("report_checkpoint_ref")
            assert after["prepared_checkpoint_ref"] == first["prepared_checkpoint_ref"]
        finally:
            await close(state)

    asyncio.run(scenario())


@pytest.mark.parametrize("shape", ["CREATE_ATTEMPTED", "AMBIGUOUS"])
def test_the_task_record_written_at_the_jobs_end_is_delivered_with_the_retained_terminal_hint(
    monkeypatch, tmp_path, shape
):
    """The wake of such a run at the job's end, through the callback function.

    The run has only the prepared checkpoint and its journal record was never confirmed. The terminal event
    of the job retains its hint and asks the runtime to resume the run once. The promotion of that resume
    records the job and publishes the TASK. The stream record of that TASK write, made after the hint, is
    then delivered: the runtime is asked to resume the run again. This is the scenario of
    `test_normal_wake_stream_transition.py` for a prepared checkpoint, with the journal left unconfirmed.
    It does not show that a failed terminal event is sent again.
    """
    left = {}
    fresh = stream._fresh_unpromoted_original

    async def fresh_unconfirmed(state, patch):
        found = await fresh(state, patch)
        name = found[2].id
        left["stored"], left["record"] = leave_unconfirmed(state, name, shape)
        state.native.states[name] = "Completed"
        left["service"] = ServiceAnswers(monkeypatch, state, name)
        return found

    monkeypatch.setattr(stream, "_fresh_unpromoted_original", fresh_unconfirmed)

    async def scenario():
        # The fixture delivers the terminal event first (one resume request, the hint retained), then runs
        # the promotion and builds the stream record of the run row's TASK write from the two stored rows.
        async with stream._fresh_actual_task_stream(monkeypatch, tmp_path) as case:
            assert_accepted_once(case.state, case.original.id, left["stored"], left["record"])
            assert set(left["service"].operations) == {"DescribeTrainingJob", "ListTags"}
            old = json.loads(case.record["dynamodb"]["OldImage"]["record"]["S"])
            new = json.loads(case.record["dynamodb"]["NewImage"]["record"]["S"])
            assert "prepared_checkpoint_ref" in old and "task_checkpoint_ref" not in old
            assert new == {**old, "task_checkpoint_ref": new["task_checkpoint_ref"]}
            assert len(case.runtime.calls) == 1
            with case.state.ports.lock:
                case.rows = copy.deepcopy(case.state.ports.items)

            stream._deliver_stream(case, [copy.deepcopy(case.record)])

            assert len(case.runtime.calls) == 2, "the TASK record written after the hint was not delivered"
            for invocation in case.runtime.calls:
                assert invocation["runtimeSessionId"] == case.route["transport_session_id"]
                assert json.loads(invocation["payload"]) == {
                    "action": "resume_prompt_run",
                    "run_id": case.context.run_id,
                }
            assert case.runtime.body.closed_called
            # Nothing was created, stopped or called, and no stored row changed by the delivery.
            stream._assert_original_unchanged(case)

    asyncio.run(scenario())


def test_the_description_of_a_real_fine_tuning_job_is_closed_and_one_more_setting_opens_it():
    """The closed check, on the recorded description of a real job and its stored request."""
    job = RECORDED["sft_job"]
    request, description = job["stored_request"], job["completed_describe"]
    closed = normal._description_is_closed
    assert closed(description, request) is True
    assert closed({**description, "ResponseMetadata": {"HTTPStatusCode": 200}}, request) is True
    assert closed({**description, "Environment": {}, "HyperParameters": {}}, request) is True
    for more in (
        {"VpcConfig": {"SecurityGroupIds": ["sg-ordinary"], "Subnets": ["subnet-ordinary"]}},
        {"CheckpointConfig": {"S3Uri": "s3://ordinary-bucket/checkpoints"}},
        {"RetryStrategy": {"MaximumRetryAttempts": 2}},
        {"DebugHookConfig": {"S3OutputPath": "s3://ordinary-bucket/debug"}},
        {"ExperimentConfig": {"ExperimentName": "ordinary"}},
        {"TensorBoardOutputConfig": {"S3OutputPath": "s3://ordinary-bucket/board"}},
        {"ProfilerConfig": {"DisableProfiler": False}},
        {"TuningJobArn": "ordinary"},
        {"Environment": {"ORDINARY": "1"}},
        {"HyperParameters": {"epochs": "2"}},
        {"EnableManagedSpotTraining": True},
        {"EnableManagedSpotTraining": 0},
        {"ProfilingStatus": "Enabled"},
        {"OrdinaryLaterOption": None},
    ):
        assert closed({**description, **more}, request) is False, more
    for name in normal._SFT_REQUEST_FIELDS:
        assert closed({key: value for key, value in description.items() if key != name}, request) is False
    # A recorded request with a field the verification does not compare is never closed.
    assert closed(description, {**request, "VpcConfig": {}}) is False
    assert closed(description, {key: value for key, value in request.items() if key != "Tags"}) is False
    assert closed(None, request) is False and closed(description, None) is False


def test_recorded_descriptions_from_pending_to_stopped_hold_only_fields_the_closed_check_knows():
    """Every recorded answer for one real job, from its first state to its last, by its field names."""
    job = RECORDED["list_job"]
    known = normal._SFT_REQUEST_FIELDS | normal._SFT_STATE_FIELDS | set(normal._SFT_UNSET_OPTIONS)
    states = []
    for read in job["describes"]:
        description = read["describe"]
        states.append(description["TrainingJobStatus"])
        assert set(description) <= known, sorted(set(description) - known)
        for name, off in normal._SFT_UNSET_OPTIONS.items():
            assert description[name] == off and type(description[name]) is type(off)
    assert states == ["InProgress"] * 3 + ["Stopping"] * 2 + ["Stopped"]


def test_the_closed_check_names_the_request_fields_the_restore_verification_compares():
    """The nine names are kept in two places; this fails when the verification's list changes."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(SageMakerQwenSftBackend.status)))
    compared = [
        [element.value for element in node.value.elts]
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and [target.id for target in node.targets if isinstance(target, ast.Name)] == ["fields"]
        and isinstance(node.value, ast.Tuple)
    ]
    assert len(compared) == 1 and len(compared[0]) == 9
    assert set(compared[0]) == normal._SFT_REQUEST_FIELDS


def scoped_calls(path):
    """Every call in the module at `path`, with the names of the classes and functions it stands in."""
    found = []

    def visit(node, scope):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
        if isinstance(node, ast.Call):
            found.append((".".join(scope), node))
        for inner in ast.iter_child_nodes(node):
            visit(inner, scope)

    tree = ast.parse(path.read_text(encoding="utf-8"))
    visit(tree, ())
    return tree, found


def test_one_call_loads_an_unconfirmed_record_and_one_call_records_it_both_in_the_promotion():
    """Source-level: which calls may meet a journal record that is not ACCEPTED.

    The loader `_original` takes a CREATE_ATTEMPTED or AMBIGUOUS record only for a caller that passes the
    keyword `unconfirmed`, and only `_confirm_original` records such a record. In the whole package one
    call passes the keyword and one call records, and both stand in `NormalRunContext.promote_prepared_task`.
    This fails when another caller is given either, also a caller that would meet only ACCEPTED records today.
    """
    source = Path(normal.__file__)
    promotion = "NormalRunContext.promote_prepared_task"
    passing = []
    for path in sorted(source.parents[1].rglob("*.py")):
        _tree, calls = scoped_calls(path)
        passing += [
            (path.name, scope, call)
            for scope, call in calls
            if any(keyword.arg == "unconfirmed" for keyword in call.keywords)
        ]
    assert [(name, scope) for name, scope, _call in passing] == [(source.name, promotion)]
    call = passing[0][2]
    assert isinstance(call.func, ast.Name) and call.func.id == "_original"
    (keyword,) = call.keywords
    assert isinstance(keyword.value, ast.Constant) and keyword.value.value is True
    # The keyword cannot be given by position or inside a mapping, and its default refuses.
    parameter = inspect.signature(normal._original).parameters["unconfirmed"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is False
    tree, calls = scoped_calls(source)
    named = {
        name: [
            (scope, call) for scope, call in calls if isinstance(call.func, ast.Name) and call.func.id == name
        ]
        for name in ("_original", "_confirm_original")
    }
    assert len(named["_original"]) > 1, "the loader's other callers are gone"
    assert all(keyword.arg is not None for _scope, call in named["_original"] for keyword in call.keywords)
    assert [scope for scope, _call in named["_confirm_original"]] == [promotion]
    # Neither function is passed on or wrapped inside the module: every use of its name is one of these calls.
    direct = {id(call.func) for found in named.values() for _scope, call in found}
    assert [
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in named
        and id(node) not in direct
    ] == []
