"""What a user reads when the request that starts the fine-tuning job was left without a recorded outcome.

The request is sent once. Its answer can be lost, it may never reach the service, or the write of its outcome can
fail. The worker that sent it then cannot save the task checkpoint and ends with the held report. These tests run
that worker through the registered tools with one fault at the training service or at the table, and read the
report it stores.

The tests require that the held report of this one case keeps its action and its first sentence and adds
sentences that name the job, say that no request to start it is sent from then on, what happens when the job
ends, how to look at the job and what stopping it means. A hold of another cause, a later turn of the same backend and a create
that the service refused read as before. The loader's refusal carries the job name only for a record whose
outcome alone is missing.

A run of this kind that has only its prepared checkpoint is taken over at a resume once its job has completed
and is confirmed as the run's own. The second part of this file requires an end for the runs that cannot be
taken over: when the run's own job ended Failed or Stopped, and when the job under the run's name has ended and
its description holds every value the run recorded and gives one of them another value, a resume stores one
report with the action of a run that ended without a final response and answers completed; a second request
returns that report and writes nothing. A run whose first worker left a report keeps that report as its one
report. A job that is not there, still runs, cannot be read or differs by its tags alone is no end. Neither is
a description that lacks a value the run recorded, that holds a null or an empty text, or that only holds a
name the run did not record: such a description proves no other request. Nothing is stored and a later resume
tries again, and once the service describes the run's own job in full a later request takes the job. No end
report is stored once the run's row holds a task checkpoint.

The last test follows the sentence of the held report on the one automatic attempt: after a resume request that
failed before the task checkpoint was saved, a later resume request in a new process takes the job and continues
the run once to its final report.

The training service, the table and the object store are in-process fixtures with the SDK's request shapes.
Nothing here proves a lost answer of the real service or the loss of a real worker.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import json
import logging
from types import SimpleNamespace

import pytest
import test_normal_wake_stream_transition as stream
from botocore.exceptions import ClientError
from normal_sft_cold_fixture import FIT_FINAL_TEXT, close, cloud_data, prepare_original_submission, setup
from test_normal_prepared_promotion import LIVENESS_WAIT_SECONDS, _fresh_unpromoted_original
from test_normal_sft_cold_continuation import child
from test_normal_unconfirmed_original_promotion import (
    RECORDED,
    REFUSAL,
    REFUSED_SHAPES,
    ServiceAnswers,
    assert_task_published,
    journal_record,
    leave_unconfirmed,
    shaped,
    write_journal,
)
from test_runtime_connected_warm_model import close_original_worker
from test_runtime_prompt_entry import inert_runtime_setup as inert_runtime_setup

from amlas import app as runtime
from amlas.async_callback import lambda_handler as callback
from amlas.control_plane import normal_run_checkpoint as normal
from amlas.control_plane.campaign_state import _encode_private_record
from amlas.control_plane.normal_run_checkpoint import _task_causal_prefix, activate_normal_run
from amlas.tui.chat import tool_binding_backend

HELD = "Model input was held at the admission boundary."
HOLD_LINE = "AMLAS_INPUT_HOLD phase=pending_bookkeeping reason=callback_refused"
# How the one request can be left without a recorded outcome, and what the journal then holds.
FAULTS = {
    "the answer was lost": {"jobs": 1, "journal": ("AMBIGUOUS", 3, "TimeoutError")},
    "the request never arrived": {"jobs": 0, "journal": ("AMBIGUOUS", 3, "TimeoutError")},
    "the outcome write failed": {"jobs": 1, "journal": ("CREATE_ATTEMPTED", 2, None)},
}


def unclear_message(job):
    """The held report of a worker whose request got no recorded outcome, written out by hand."""
    return (
        HELD
        + " The run's stored record has no outcome for the request to start the SFT training job "
        + job
        + ". The record does not show whether the job was started. The runtime sends no request to start the"
        " job from this point on. If the job exists, the runtime makes one"
        " automatic attempt to resume the run when the job ends. If that attempt does not get through, a"
        " resume_prompt_run request for this run continues it. The run continues to its final report only if"
        " the job completed and the runtime can confirm that it is the job this run requested. A new worker"
        " then uses the job. The job is not started again. If the job failed, was stopped, or cannot be"
        " confirmed as this run's job, the run does not continue. This report then stays the run's report."
        " Stopping the job ends the run for good. If no such job exists, nothing is running. Sending the prompt"
        " again then starts a new run from the beginning. The AWS CLI command aws sagemaker"
        " describe-training-job --training-job-name " + job + " shows the job."
    )


async def requested(payload):
    return [event async for event in runtime.agent_invocation(payload) if event.get("event") != "heartbeat"]


def install_fault(monkeypatch, state, fault):
    """Leave the one create request of the run as `fault` names; returns the list that receives the job name."""
    actual_create, actual_update = state.native.create_training_job, state.ports.update_item
    sent = []

    def create(**values):
        if sent:
            return actual_create(**values)
        sent.append(values["TrainingJobName"])
        if fault == "the answer was lost":
            actual_create(**values)
            raise TimeoutError("neutral lost answer")
        if fault == "the request never arrived":
            state.native.check("CreateTrainingJob", values)
            raise TimeoutError("neutral unreachable service")
        if fault == "the service refused the request":
            state.native.check("CreateTrainingJob", values)
            raise ClientError(
                {"Error": {"Code": "ValidationException", "Message": "neutral"}}, "CreateTrainingJob"
            )
        return actual_create(**values)

    def update(**values):
        accepted = any(
            value == {"S": "ACCEPTED"} for value in values.get("ExpressionAttributeValues", {}).values()
        )
        if (
            fault == "the outcome write failed"
            and sent
            and values["Key"]["job_name"]["S"] == sent[0]
            and accepted
        ):
            state.ports._ddb("UpdateItem", values)
            raise TimeoutError("neutral unreachable table")
        return actual_update(**values)

    monkeypatch.setattr(state.native, "create_training_job", create)
    monkeypatch.setattr(state.ports, "update_item", update)
    return sent


async def first_worker(state, monkeypatch, fault):
    """Run the prompt until its worker has ended; returns the worker's events, the job name and the run id."""
    sent = install_fault(monkeypatch, state, fault)
    reader, events, _backend = await prepare_original_submission(state, monkeypatch)
    await asyncio.wait_for(asyncio.shield(reader), LIVENESS_WAIT_SECONDS)
    await close_original_worker(state.work, reader)
    assert len(sent) == 1, "the run never sent its create request"
    run_id = next(event["run_id"] for event in events if event["event"] == "run_started")
    return [event for event in events if event.get("event") != "heartbeat"], sent[0], run_id


def run_record(state, run_id):
    with state.ports.lock:
        return json.loads(state.ports.items["PROMPT_RUN#" + run_id]["record"]["S"])


def rewrite_run_row(state, key, transform):
    """Change the stored run record as another writer would: the body and its hash together."""
    with state.ports.lock:
        item = state.ports.items[key]
        record = json.loads(item["record"]["S"])
        transform(record)
        raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        item["record"] = {"S": raw}
        item["record_sha256"] = {"S": hashlib.sha256(raw.encode()).hexdigest()}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_worker_whose_create_has_no_recorded_outcome_reports_the_job_and_what_follows(
    monkeypatch, tmp_path, caplog, fault
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            with caplog.at_level(logging.WARNING):
                events, job, run_id = await first_worker(state, monkeypatch, fault)
            assert [event["event"] for event in events] == ["run_started", "run_completed"]
            terminal = events[-1]
            assert terminal["status"] == "response_received" and terminal["worker_finished"] is True
            response = terminal["response"]
            # The action word and the first sentence are those of every held end.
            assert response["action"] == "input_admission_held"
            assert response["message"].startswith(HELD + " ")
            assert response["message"] == unclear_message(job)
            assert response["data"]["input_admission"]["status"] == "held"
            # Nothing but the job name is shown: no resource name, no run id, no other key in the data.
            assert response["message"].count(job) == 2
            assert "arn:" not in response["message"] and run_id not in response["message"]
            assert set(response["data"]) == {
                "input_admission",
                "pending_confirmation",
                "tool_summary",
                "tools_used",
                "warm_model_continuation",
            }
            # The stored report is that response, and it is the run's one report.
            assert await requested({"action": "get_prompt_report", "run_id": run_id}) == [
                {
                    "event": "prompt_report",
                    "status": "available",
                    "run_id": run_id,
                    "found": True,
                    "report": terminal,
                }
            ]
            row = run_record(state, run_id)
            assert "prepared_checkpoint_ref" in row and "report_checkpoint_ref" in row
            assert "task_checkpoint_ref" not in row and "resumed_report_checkpoint_ref" not in row
            # One request was sent and none again; nothing was stopped; the journal holds what the fault left.
            assert len(state.native.calls) == FAULTS[fault]["jobs"] and state.native.stops == []
            _row, record = journal_record(state, job)
            assert (record.disposition, record.revision, record.error_code) == FAULTS[fault]["journal"]
            assert record.submission_snapshot is not None
            # The hold wrote its one existing line and no other.
            holds = [line for line in caplog.messages if line.startswith("AMLAS_INPUT_HOLD")]
            assert holds == [HOLD_LINE]
        finally:
            await close(state)

    asyncio.run(scenario())


def test_a_create_that_the_service_refused_ends_as_before(monkeypatch, tmp_path, caplog):
    """A refused request leaves a rejected record: no job can exist, and the report gets no new sentence."""

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            with caplog.at_level(logging.WARNING):
                events, job, run_id = await first_worker(
                    state, monkeypatch, "the service refused the request"
                )
            response = events[-1]["response"]
            _row, record = journal_record(state, job)
            assert (record.disposition, record.error_code) == ("REJECTED", "ClientError")
            assert state.native.calls == [] and state.native.stops == []
            # The scripted model of the fixture does not go on after a refused submission; its turn ends with
            # the SDK's error text, as before this report existed.
            assert response["action"] == "tool_agent_turn"
            assert "has no outcome for the request" not in response["message"]
            assert job not in response["message"]
            assert "input_admission" not in response["data"]
            assert [line for line in caplog.messages if line.startswith("AMLAS_INPUT_HOLD")] == []
            row = run_record(state, run_id)
            assert "prepared_checkpoint_ref" in row and "task_checkpoint_ref" not in row
        finally:
            await close(state)

    asyncio.run(scenario())


def test_a_hold_of_another_cause_keeps_the_one_sentence_and_the_refusal_names_no_job(monkeypatch, tmp_path):
    """The loader's refusal names the job only when the outcome alone is missing.

    The fixture's first worker is held by another cause: its record was accepted and the write of its task
    checkpoint was refused. Its report is the one sentence. The test then gives the worker's own save each state
    of the journal record.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, _before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            first = await requested({"action": "get_prompt_report", "run_id": context.run_id})
            assert first[0]["status"] == "available"
            assert first[0]["report"]["response"]["action"] == "input_admission_held"
            assert first[0]["report"]["response"]["message"] == HELD

            _row, accepted = journal_record(state, original.id)
            prepared = json.loads(prepared_raw)

            def save():
                with activate_normal_run(context), pytest.raises(ValueError, match=REFUSAL) as refused:
                    context.save_admitted_task(
                        copy.deepcopy(prepared["sdk_snapshot"]),
                        prepared["pending_tool_use_id"],
                        _task_causal_prefix(prepared),
                        original_job_name=original.id,
                        policy=policy,
                    )
                assert type(refused.value) is ValueError and str(refused.value) == REFUSAL
                return refused.value

            for shape in ("CREATE_ATTEMPTED", "AMBIGUOUS"):
                write_journal(state, shaped(accepted, shape))
                assert normal._unconfirmed_original_job(save()) == original.id, shape
                # Another check of the loader that fails beside the missing outcome: no job is named.
                with state.ports.lock:
                    kept = copy.deepcopy(state.ports.items[key])
                rewrite_run_row(state, key, lambda row: row["sft"].update(model_ref="model_acq_" + "0" * 32))
                assert normal._unconfirmed_original_job(save()) is None, shape
                with state.ports.lock:
                    state.ports.items[key] = kept
            for shape in REFUSED_SHAPES:
                write_journal(state, shaped(accepted, shape))
                assert normal._unconfirmed_original_job(save()) is None, shape
            with state.ports.lock:
                row = json.loads(state.ports.items[key]["record"]["S"])
            assert "task_checkpoint_ref" not in row
        finally:
            await close(state)

    asyncio.run(scenario())


def test_only_the_exact_marked_refusal_names_a_job():
    reader = normal._unconfirmed_original_job
    marked = ValueError(REFUSAL)
    setattr(marked, normal._OUTCOME_MISSING, "ordinary-job-1")
    assert reader(marked) == "ordinary-job-1"

    class OtherRefusalError(ValueError):
        pass

    for mark in ("", None, 7, ["ordinary-job-1"]):
        other = ValueError(REFUSAL)
        setattr(other, normal._OUTCOME_MISSING, mark)
        assert reader(other) is None, mark
    forged = OtherRefusalError(REFUSAL)
    setattr(forged, normal._OUTCOME_MISSING, "ordinary-job-1")
    assert reader(forged) is None and reader(ValueError(REFUSAL)) is None and reader(None) is None
    try:
        raise RuntimeError("neutral") from marked
    except RuntimeError as wrapped:
        assert reader(wrapped) is None


class Backend:
    """The two values the held text reads of a backend."""

    def __init__(self, cycle, noted=None):
        self._input_cycle = cycle
        if noted is not None:
            self._unconfirmed_sft = noted


def test_the_added_sentences_belong_to_the_turn_and_to_a_plain_job_name():
    text = tool_binding_backend._held_text
    job = "ordinary-fine-tuning-job"
    assert text(Backend("turn-1", ("turn-1", job))) == unclear_message(job)
    # A backend without the note, a note of an earlier turn and a note in another form: the one sentence.
    assert text(Backend("turn-1")) == HELD
    assert text(Backend("turn-2", ("turn-1", job))) == HELD
    assert text(Backend("turn-1", ["turn-1", job])) == HELD
    assert text(Backend("turn-1", ("turn-1", job, job))) == HELD
    # Only a plain job name is shown: letters, digits and hyphens, at most 63 characters, no leading hyphen.
    for name in ("", "-" + job, job + " and more text", job + "\n", "a" * 64, "arn:aws:ordinary", None, 7):
        assert text(Backend("turn-1", ("turn-1", name))) == HELD, name
    assert text(Backend("turn-1", ("turn-1", "a" * 63))) == unclear_message("a" * 63)


# ---------------------------------------------------------------------------------------------------------------
# A run that has only its prepared checkpoint and whose job cannot be used: one report, at a resume.
#
# The fixture's first worker submitted its job and ended with only the prepared checkpoint stored. A test then
# leaves the stored records as the case needs them: the journal record accepted or without its outcome, and the
# run's row with or without the first worker's report (a worker that was lost stored none).


def restoring(run_id):
    return {"event": "resume_state", "state": "restoring", "run_id": run_id}


def completed(run_id):
    return {"event": "resume_state", "state": "completed", "run_id": run_id}


def failed_at_the_promotion(run_id):
    return {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": {"restore_stage": "checkpoint_promote", "exception_class": "ValueError"},
    }


def unavailable_status(run_id):
    return {"event": "prompt_run_status", "status": "unavailable", "run_id": run_id, "found": False}


def unavailable_report(run_id):
    return {"event": "prompt_report", "status": "unavailable", "run_id": run_id, "found": False}


def ended_message(job, status, reason):
    """The report of a run whose own job ended without a result, written out by hand."""
    return (
        "Fine-tuning did not finish, so this run ends here. The SFT training job "
        + job
        + " ended "
        + status
        + " (reason class: "
        + reason
        + ") after the worker that started the run had ended, and it produced no checkpoint. No generation or"
        " paired evaluation ran, no job was submitted again and nothing was retried. To train again, start a new"
        " run."
    )


def other_job_message(job, status):
    """The report of a run whose ended job has a description that does not match the recorded request."""
    return (
        "This run ends here. The SFT training job "
        + job
        + " ended "
        + status
        + ". The job's description does not match the request this run recorded. The runtime could not"
        " confirm that this was the job the run requested. So the run used nothing from the job. No generation"
        " or paired evaluation ran. No job was submitted again. The runtime did not stop the job. Nothing was"
        " retried. Any output stays stored under that job. To train again, start a new run."
    )


def everything(state):
    """Every stored row and the sha256 of every stored object of both object stores, by key and version."""
    objects = dict(state.ports.objects)
    objects.update({key: raw for key, raw in state.objects.objects.items() if type(key) is tuple})
    with state.ports.lock:
        rows = copy.deepcopy(state.ports.items)
    return rows, {key: hashlib.sha256(raw).hexdigest() for key, raw in objects.items()}


async def resume(run_id, *, new_process=True):
    """One resume request; by default as a runtime process without memory of earlier requests."""
    if new_process:
        runtime._RESUME_WORKERS.clear()
    return await requested({"action": "resume_prompt_run", "run_id": run_id})


def lose_the_first_worker(state, key):
    """Leave the run's row as a worker that was lost right after its request left it: without a report."""
    rewrite_run_row(state, key, lambda row: row.pop("report_checkpoint_ref", None))
    with state.ports.lock:
        return copy.deepcopy(state.ports.items[key])


async def prepared_only_run(state, monkeypatch, record, *, first_report):
    """The fixture run with only its prepared checkpoint; the journal record left as `record` names."""
    context, _policy, original, key, before, prepared_raw = await _fresh_unpromoted_original(
        state, monkeypatch
    )
    if record != "ACCEPTED":
        leave_unconfirmed(state, original.id, record)
    if not first_report:
        before = lose_the_first_worker(state, key)
    service = ServiceAnswers(monkeypatch, state, original.id)
    return SimpleNamespace(
        run_id=context.run_id,
        job=original.id,
        recipe=original.extra["recipe_id"],
        key=key,
        before=before,
        prepared_raw=prepared_raw,
        service=service,
        report_request={"action": "get_prompt_report", "run_id": context.run_id},
    )


def assert_one_end_report(state, run, stored_before):
    """The run's row gained the report pointer and nothing else changed; returns the pointer and the new objects."""
    rows, objects = everything(state)
    rows_before, objects_before = stored_before
    row, row_before = (
        json.loads(rows[run.key]["record"]["S"]),
        json.loads(rows_before[run.key]["record"]["S"]),
    )
    assert row == {**row_before, "report_checkpoint_ref": row["report_checkpoint_ref"]}
    assert "task_checkpoint_ref" not in row and "resumed_report_checkpoint_ref" not in row
    assert {key: value for key, value in rows.items() if key != run.key} == {
        key: value for key, value in rows_before.items() if key != run.key
    }, "a row other than the run's row changed"
    new = set(objects) - set(objects_before)
    assert len(new) <= 1 and all("/reports/" in key for key, _version in new), new
    assert {key: objects[key] for key in objects_before} == objects_before
    assert len(state.native.calls) == 1 and state.native.stops == []
    return row["report_checkpoint_ref"], new


@pytest.mark.parametrize("record", ["ACCEPTED", "CREATE_ATTEMPTED", "AMBIGUOUS"])
@pytest.mark.parametrize(
    ("ended", "reason", "describe"),
    [
        (
            "Failed",
            "AlgorithmError",
            lambda job: job.update(FailureReason="AlgorithmError: neutral cause text"),
        ),
        ("Failed", "unclassified", None),
        ("Stopped", "Stopped", None),
    ],
    ids=["failed with a reason", "failed", "stopped"],
)
def test_a_run_whose_job_ended_without_a_result_gets_one_report_at_a_resume(
    monkeypatch, tmp_path, record, ended, reason, describe
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            run = await prepared_only_run(state, monkeypatch, record, first_report=False)
            state.native.states[run.job] = ended
            run.service.describe = describe
            assert await requested(run.report_request) == [unavailable_report(run.run_id)]
            stored_before, model_calls = everything(state), state.model.calls

            events = await resume(run.run_id)

            assert events == [restoring(run.run_id), completed(run.run_id)]
            pointer, new = assert_one_end_report(state, run, stored_before)
            assert len(new) == 1, "the report object was not stored"
            report = await requested(run.report_request)
            assert [event["status"] for event in report] == ["available"]
            response = report[0]["report"]["response"]
            assert response["action"] == "original_sft_ended" and response["suggestions"] == []
            assert response["message"] == ended_message(run.job, ended, reason)
            assert response["data"] == {
                "original_sft": {
                    "job_name": run.job,
                    "native_status": ended,
                    "failure_class": reason,
                    "recipe_id": run.recipe,
                    "checkpoint": False,
                    # The fixture's job is a preference-list job that was given a machine.
                    "SelectedInstanceType": "ml.g6e.16xlarge",
                    "SelectedInstanceCount": 1,
                },
                "data_only": True,
                "quality_success": False,
            }
            # The text of the service's reason is never copied.
            assert "neutral cause text" not in json.dumps(report)
            assert state.model.calls == model_calls and state.loaded == [] and state.invoked == []
            assert set(run.service.operations) <= {"DescribeTrainingJob", "ListTags"}

            # The status of a run whose record was accepted says that the run has ended; a record without its
            # outcome keeps the closed answer, and the report request is the way to read the end.
            status = await requested({"action": "get_prompt_run_status", "run_id": run.run_id})
            if record == "ACCEPTED":
                assert status[0]["status"] == "available" and status[0]["found"] is True
                assert status[0]["run_state"] == "ended"
                assert (
                    status[0]["progress"]["status"] == ended and status[0]["progress"]["report"] == "original"
                )
            else:
                assert status == [unavailable_status(run.run_id)]

            # A second request, in the same process and in a new one, returns that report and writes nothing.
            kept = everything(state)
            assert await resume(run.run_id, new_process=False) == [completed(run.run_id)]
            assert await resume(run.run_id) == [restoring(run.run_id), completed(run.run_id)]
            assert await requested(run.report_request) == report
            assert everything(state) == kept
            assert json.loads(kept[0][run.key]["record"]["S"])["report_checkpoint_ref"] == pointer
            assert (
                state.model.calls == model_calls and len(state.native.calls) == 1 and state.native.stops == []
            )
        finally:
            await close(state)

    asyncio.run(scenario())


# Descriptions of an ended job under the run's name that hold every value the run recorded and give one of
# them another value: a value inside a request field, the role, or another job behind the name. In the last
# two the value that differs stands beside a name the run did not record.
OTHER_JOBS = {
    "another run time limit": lambda job: job.update(
        StoppingCondition={**job["StoppingCondition"], "MaxRuntimeInSeconds": 1}
    ),
    "another role": lambda job: job.update(RoleArn=job["RoleArn"] + "-other"),
    "another job behind the name": lambda job: job.update(TrainingJobArn=job["TrainingJobArn"] + "-other"),
    "another role beside an environment value": lambda job: job.update(
        RoleArn=job["RoleArn"] + "-other", Environment={"ORDINARY": "1"}
    ),
    "another run time limit beside one more name in the same field": lambda job: job.update(
        StoppingCondition={**job["StoppingCondition"], "MaxRuntimeInSeconds": 1, "MaxWaitTimeInSeconds": 5}
    ),
}


@pytest.mark.parametrize("record", ["ACCEPTED", "AMBIGUOUS"])
@pytest.mark.parametrize("ended", ["Completed", "Failed", "Stopped"])
def test_a_run_under_whose_name_another_job_ended_gets_one_report_at_a_resume(
    monkeypatch, tmp_path, record, ended
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            run = await prepared_only_run(state, monkeypatch, record, first_report=False)
            state.native.states[run.job] = ended
            for label, change in OTHER_JOBS.items():
                # Each case starts from the same stored records: the row is put back between the cases.
                with state.ports.lock:
                    state.ports.items[run.key] = copy.deepcopy(run.before)
                run.service.describe = change
                stored_before = everything(state)

                events = await resume(run.run_id)

                assert events == [restoring(run.run_id), completed(run.run_id)], label
                assert_one_end_report(state, run, stored_before)
                report = await requested(run.report_request)
                response = report[0]["report"]["response"]
                assert response["action"] == "original_sft_ended", label
                assert response["message"] == other_job_message(run.job, ended), label
                assert response["data"] == {
                    "original_sft": {
                        "job_name": run.job,
                        "native_status": ended,
                        "recipe_id": run.recipe,
                        "confirmed": False,
                    },
                    "data_only": True,
                    "quality_success": False,
                }, label
                status = await requested({"action": "get_prompt_run_status", "run_id": run.run_id})
                assert status == [unavailable_status(run.run_id)], label
                assert state.loaded == [] and state.invoked == []
        finally:
            await close(state)

    asyncio.run(scenario())


# What the service can answer at the top level of the description of a job that passes the restore
# verification, beside the request this run recorded: one more setting, an option the request never sets that is
# not at its off value, or one more name without a value.
MORE_SETTINGS = {
    "a network configuration": lambda job: job.update(
        VpcConfig={"SecurityGroupIds": ["sg-ordinary"], "Subnets": ["subnet-ordinary"]}
    ),
    "a profiling option that is null": lambda job: job.update(ProfilingStatus=None),
    "a profiling option that is an empty text": lambda job: job.update(ProfilingStatus=""),
    "a spot option that is null": lambda job: job.update(EnableManagedSpotTraining=None),
    "one more name with an empty mapping": lambda job: job.update(DebugHookConfig={}),
    "one more name with a null": lambda job: job.update(WarmPoolStatus=None),
}


@pytest.mark.parametrize("record", ["CREATE_ATTEMPTED", "AMBIGUOUS"])
def test_a_completed_job_with_a_setting_the_run_did_not_send_is_never_recorded_and_ends_nothing(
    monkeypatch, tmp_path, record
):
    """The job passes the restore verification and holds one more setting: it is never recorded.

    Every value the run recorded is equal in such a description, so it proves no other request. While the job
    runs and once it has completed, a resume fails as before and stores nothing: the run is not ended. Once
    the service describes the job without such a setting, a later resume records the job and takes the run.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            run = await prepared_only_run(state, monkeypatch, record, first_report=False)
            setting = {"VpcConfig": {"SecurityGroupIds": ["sg-ordinary"], "Subnets": ["subnet-ordinary"]}}
            run.service.describe = lambda job: job.update(setting)
            stored_before = everything(state)

            # The job still runs: no end.
            assert await resume(run.run_id) == [restoring(run.run_id), failed_at_the_promotion(run.run_id)]
            assert everything(state) == stored_before

            # The job has completed and the journal record was written by another worker meanwhile: no end.
            state.native.states[run.job] = "Completed"
            _row, unconfirmed = journal_record(state, run.job)
            other = dataclasses.replace(unconfirmed, _persisted_body=None, revision=unconfirmed.revision + 1)

            def change_then_describe(job):
                write_journal(state, other)
                job.update(setting)

            run.service.describe = change_then_describe
            assert await resume(run.run_id) == [restoring(run.run_id), failed_at_the_promotion(run.run_id)]
            write_journal(state, unconfirmed)
            assert everything(state) == stored_before

            # The job has completed and the record is as it was loaded: still no end, whatever the setting is.
            for label, change in MORE_SETTINGS.items():
                run.service.describe = change
                events = await resume(run.run_id)
                assert events == [restoring(run.run_id), failed_at_the_promotion(run.run_id)], label
                assert everything(state) == stored_before, label + ": something was stored"
                assert await requested(run.report_request) == [unavailable_report(run.run_id)], label

            # The service describes the job without such a setting: a later resume records the job and
            # publishes the task checkpoint. The run has no report that says it ended.
            run.service.describe = None
            events = await resume(run.run_id)
            assert events[0] == restoring(run.run_id) and events[-1]["event"] == "prompt_run_status", events
            assert_task_published(state, run.key, run.before, run.prepared_raw)
            _row, now = journal_record(state, run.job)
            assert now.disposition == "ACCEPTED"
            assert await requested(run.report_request) == [unavailable_report(run.run_id)]
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def tags_without_a_list(answer):
    answer.pop("Tags")


def another_tag(answer):
    answer["Tags"].append({"Key": "ordinary", "Value": "ordinary"})


def first_tag_read_fails():
    """A tag read that fails once: the restore verification does not verify the job, the read after it does."""
    met = []

    def tags(_answer):
        if not met:
            met.append(True)
            raise TimeoutError("neutral unreadable tags")

    return tags


def without_its_request_fields(job):
    for name in list(job):
        if name not in ("TrainingJobName", "TrainingJobArn", "TrainingJobStatus"):
            job.pop(name)


def without_one_request_field(job):
    job.pop("EnableNetworkIsolation")


def without_the_selected_machine(job):
    job["ResourceConfig"] = {
        name: value for name, value in job["ResourceConfig"].items() if not name.startswith("Selected")
    }


def without_its_arn(job):
    job.pop("TrainingJobArn")


def with_an_empty_arn(job):
    job["TrainingJobArn"] = ""


def without_a_value_inside_a_request_field(job):
    job["StoppingCondition"] = {}


def with_a_request_field_in_another_form(job):
    job["EnableNetworkIsolation"] = str(job["EnableNetworkIsolation"])


def with_an_environment_in_another_form(job):
    job["Environment"] = None


def with_other_values_beside_values_in_another_form(job):
    job["AlgorithmSpecification"] = {**job["AlgorithmSpecification"], "Ordinary": "1"}
    job["StoppingCondition"] = {
        "Ordinary": 1,
        **{name: str(value) for name, value in job["StoppingCondition"].items()},
    }


def with_another_role_beside_a_request_field_in_another_form(job):
    job["RoleArn"] = job["RoleArn"] + "-other"
    job["StoppingCondition"] = {name: str(value) for name, value in job["StoppingCondition"].items()}


def with_an_empty_role(job):
    job["RoleArn"] = ""


def with_an_empty_text_inside_a_request_field(job):
    job["OutputDataConfig"] = {**job["OutputDataConfig"], "S3OutputPath": ""}


def with_a_null_under_one_more_name(job):
    job["StoppingCondition"] = {**job["StoppingCondition"], "MaxWaitTimeInSeconds": None}


def with_another_name_in_the_place_of_a_recorded_value(job):
    job["StoppingCondition"] = {"MaxWaitTimeInSeconds": 5}


def with_a_channel_that_lacks_a_value_and_holds_one_more_name(job):
    channels = copy.deepcopy(job["InputDataConfig"])
    first = channels[0]
    first.pop(sorted(name for name in first if name != "ChannelName")[0])
    first["OrdinaryOption"] = "1"
    job["InputDataConfig"] = channels


def with_another_role_and_a_null_option(job):
    job.update(RoleArn=job["RoleArn"] + "-other", ProfilingStatus=None)


def with_another_role_and_an_empty_text_inside_a_request_field(job):
    job.update(
        RoleArn=job["RoleArn"] + "-other", OutputDataConfig={**job["OutputDataConfig"], "S3OutputPath": ""}
    )


def with_another_run_time_limit_beside_a_null_under_one_more_name(job):
    job["StoppingCondition"] = {
        **job["StoppingCondition"],
        "MaxRuntimeInSeconds": 1,
        "MaxWaitTimeInSeconds": None,
    }


def with_a_value_under_one_more_name(job):
    job["StoppingCondition"] = {**job["StoppingCondition"], "MaxWaitTimeInSeconds": 5}


def with_an_environment_value(job):
    job["Environment"] = {"ORDINARY": "1"}


def with_a_hyperparameter_value(job):
    job["HyperParameters"] = {"ordinary": "1"}


def with_one_more_entry_in_a_recorded_list(job):
    field = dict(job["AlgorithmSpecification"])
    name = sorted(key for key, value in field.items() if type(value) is list)[0]
    field[name] = [*field[name], "ordinary"]
    job["AlgorithmSpecification"] = field


# What is no end of the run: nothing is stored, the answer is the failed promotion of today, a later resume tries
# again. Each entry: the job's state, and how the service's answer is changed.
NO_END = {
    "the job is not there": ("InProgress", "absent", True),
    "the description cannot be read": ("Completed", "describe", "raise a timeout"),
    "the description is throttled": ("Failed", "describe", "raise a throttle"),
    "the job runs under another request": ("InProgress", "describe", OTHER_JOBS["another role"]),
    "the tag read of a completed job gives no list": ("Completed", "tags", tags_without_a_list),
    "a completed job carries one more tag": ("Completed", "tags", another_tag),
    "a failed job carries one more tag": ("Failed", "tags", another_tag),
    "the first tag read of a failed job fails": ("Failed", "tags", "fail the first tag read"),
    # A description of the run's own ended job that cannot be read in full shows nothing about its request.
    "the description of a completed job lacks its request fields": (
        "Completed",
        "describe",
        without_its_request_fields,
    ),
    "the description of a completed job lacks one request field": (
        "Completed",
        "describe",
        without_one_request_field,
    ),
    "the description of a completed job lacks the selected machine": (
        "Completed",
        "describe",
        without_the_selected_machine,
    ),
    "the description of a completed job lacks its ARN": ("Completed", "describe", without_its_arn),
    "the description of a failed job lacks one request field": (
        "Failed",
        "describe",
        without_one_request_field,
    ),
    # A value that the description only lacks, and a value in another form than the recorded one, are no
    # difference: such an answer is incomplete or cannot be read.
    "the description of a completed job gives an empty ARN": ("Completed", "describe", with_an_empty_arn),
    "the description of a completed job lacks a value inside a request field": (
        "Completed",
        "describe",
        without_a_value_inside_a_request_field,
    ),
    "the description of a completed job gives a request field in another form": (
        "Completed",
        "describe",
        with_a_request_field_in_another_form,
    ),
    "the description of a stopped job gives its environment in another form": (
        "Stopped",
        "describe",
        with_an_environment_in_another_form,
    ),
    # Names the run did not record beside values in another form: such a description cannot be read.
    "the description of a completed job holds other values beside values in another form": (
        "Completed",
        "describe",
        with_other_values_beside_values_in_another_form,
    ),
    # Every part is read before the answer: a value that differs does not hide one that cannot be read.
    "the description of a completed job gives another role beside a request field in another form": (
        "Completed",
        "describe",
        with_another_role_beside_a_request_field_in_another_form,
    ),
    # A value the run recorded that the description gives as an empty text or lacks, and a null or an empty
    # text under any name: such a description is incomplete, whatever else it holds.
    "the description of a completed job gives an empty role": ("Completed", "describe", with_an_empty_role),
    "the description of a completed job gives an empty text inside a request field": (
        "Completed",
        "describe",
        with_an_empty_text_inside_a_request_field,
    ),
    "the description of a completed job holds a null under one more name in a request field": (
        "Completed",
        "describe",
        with_a_null_under_one_more_name,
    ),
    "the description of a completed job holds another name in the place of a recorded value": (
        "Completed",
        "describe",
        with_another_name_in_the_place_of_a_recorded_value,
    ),
    "the description of a completed job lacks a value of a channel and holds one more name there": (
        "Completed",
        "describe",
        with_a_channel_that_lacks_a_value_and_holds_one_more_name,
    ),
    "the description of a failed job gives an empty role": ("Failed", "describe", with_an_empty_role),
    "the description of a completed job gives another role and a null option": (
        "Completed",
        "describe",
        with_another_role_and_a_null_option,
    ),
    "the description of a completed job gives another role and an empty text inside a request field": (
        "Completed",
        "describe",
        with_another_role_and_an_empty_text_inside_a_request_field,
    ),
    "the description of a completed job gives another run time limit beside a null under one more name": (
        "Completed",
        "describe",
        with_another_run_time_limit_beside_a_null_under_one_more_name,
    ),
    # A name or a list entry that the run did not record is no proof of another request by itself.
    "the description of a completed job holds a value under one more name in a request field": (
        "Completed",
        "describe",
        with_a_value_under_one_more_name,
    ),
    "the description of a completed job holds an environment value": (
        "Completed",
        "describe",
        with_an_environment_value,
    ),
    "the description of a stopped job holds a hyperparameter value": (
        "Stopped",
        "describe",
        with_a_hyperparameter_value,
    ),
    "the description of a completed job holds one more entry in a recorded list": (
        "Completed",
        "describe",
        with_one_more_entry_in_a_recorded_list,
    ),
}


def raising(kind):
    def describe(job):
        if kind == "raise a timeout":
            raise TimeoutError("neutral unreadable description")
        raise ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "neutral"}}, "DescribeTrainingJob"
        )

    return describe


@pytest.mark.parametrize("record", ["ACCEPTED", "AMBIGUOUS"])
def test_a_job_that_is_not_there_still_runs_or_cannot_be_read_is_no_end_and_a_later_resume_tries_again(
    monkeypatch, tmp_path, record
):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            run = await prepared_only_run(state, monkeypatch, record, first_report=False)
            stored_before = everything(state)
            for label, (native, where, change) in NO_END.items():
                state.native.states[run.job] = native
                if change == "fail the first tag read":
                    change = first_tag_read_fails()
                setattr(run.service, where, raising(change) if type(change) is str else change)

                events = await resume(run.run_id)

                assert events == [restoring(run.run_id), failed_at_the_promotion(run.run_id)], label
                assert everything(state) == stored_before, label + ": something was stored"
                assert await requested(run.report_request) == [unavailable_report(run.run_id)], label
                setattr(run.service, where, False if where == "absent" else None)

            # The same run, once the service shows its own completed job with its own tags: a later resume takes
            # the job and publishes the task checkpoint.
            state.native.states[run.job] = "InProgress"
            events = await resume(run.run_id)
            assert events[0] == restoring(run.run_id) and events[-1]["event"] == "prompt_run_status", events
            assert_task_published(state, run.key, run.before, run.prepared_raw)
            _row, now = journal_record(state, run.job)
            assert now.disposition == "ACCEPTED"
            assert await requested(run.report_request) == [unavailable_report(run.run_id)]
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


# One changed description each of the run's own completed job that proves no other request.
WITHOUT_PROOF = {
    "an empty role": with_an_empty_role,
    "an empty text inside a request field": with_an_empty_text_inside_a_request_field,
    "a null under one more name in a request field": with_a_null_under_one_more_name,
    "another name in the place of a recorded value": with_another_name_in_the_place_of_a_recorded_value,
    "a channel that lacks a value and holds one more name": (
        with_a_channel_that_lacks_a_value_and_holds_one_more_name
    ),
    "a value under one more name in a request field": with_a_value_under_one_more_name,
    "an environment value": with_an_environment_value,
    "a hyperparameter value": with_a_hyperparameter_value,
}
# The descriptions that lack a value or hold a null or an empty text, as a transient answer of the service can.
INCOMPLETE = tuple(WITHOUT_PROOF)[:5]


@pytest.mark.parametrize(
    ("record", "change"),
    [
        *[(record, change) for change in tuple(WITHOUT_PROOF)[:3] for record in ("ACCEPTED", "AMBIGUOUS")],
        ("ACCEPTED", "another name in the place of a recorded value"),
        ("AMBIGUOUS", "a channel that lacks a value and holds one more name"),
        ("ACCEPTED", "a value under one more name in a request field"),
        ("AMBIGUOUS", "an environment value"),
        ("ACCEPTED", "a hyperparameter value"),
    ],
)
def test_a_description_that_proves_no_other_request_ends_nothing_and_a_later_request_takes_the_job(
    monkeypatch, tmp_path, record, change
):
    """One request meets a changed description of the run's own completed job; a later one meets the full one.

    The first request answers as the failed promotion of a description that cannot be confirmed and stores
    nothing: no report says that the run ended. The later request, in a new process, takes the job and
    publishes the task checkpoint of the same run.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            run = await prepared_only_run(state, monkeypatch, record, first_report=False)
            state.native.states[run.job] = "Completed"
            run.service.describe = WITHOUT_PROOF[change]
            stored_before = everything(state)

            events = await resume(run.run_id)

            assert events == [restoring(run.run_id), failed_at_the_promotion(run.run_id)]
            assert everything(state) == stored_before, "something was stored"
            assert await requested(run.report_request) == [unavailable_report(run.run_id)]

            # The service answers in full.
            run.service.describe = None
            events = await resume(run.run_id)
            assert events[0] == restoring(run.run_id) and events[-1]["event"] == "prompt_run_status", events
            assert_task_published(state, run.key, run.before, run.prepared_raw)
            _row, now = journal_record(state, run.job)
            assert now.disposition == "ACCEPTED"
            assert await requested(run.report_request) == [unavailable_report(run.run_id)]
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def leaves(value, path=()):
    """Every value of a nested request that is no mapping and no list, with the path to it."""
    if type(value) is dict:
        for name in value:
            yield from leaves(value[name], (*path, name))
    elif type(value) is list:
        for index, item in enumerate(value):
            yield from leaves(item, (*path, index))
    else:
        yield path, value


def with_one_value(description, path, change):
    """A copy of the description in which `change` was applied to the holder of the value at `path`."""
    changed = copy.deepcopy(description)
    holder = changed
    for step in path[:-1]:
        holder = holder[step]
    change(holder, path[-1])
    return changed


def test_the_recorded_description_of_a_real_job_is_another_request_only_by_a_recorded_value_that_differs():
    """The reading of another request, on the recorded description of a real job and its stored request.

    The description reads as the run's own job. With one recorded value removed, emptied or made null it shows
    nothing, also beside a value that differs. With one recorded value changed it is another request. A name
    or a list entry that only the description holds changes none of these answers.
    """
    job = RECORDED["sft_job"]
    request, description = job["stored_request"], job["completed_describe"]
    arn = description["TrainingJobArn"]
    recorded = list(leaves({name: request[name] for name in sorted(normal._SFT_REQUEST_FIELDS)}))
    assert len(recorded) > 40 and all(value is not None and value != "" for _path, value in recorded)

    def other(changed):
        return normal._other_request(changed, request, arn)

    def removed(holder, last):
        holder.pop(last)

    def emptied(holder, last):
        holder[last] = ""

    def nulled(holder, last):
        holder[last] = None

    def another(holder, last):
        value = holder[last]
        holder[last] = (
            (not value) if type(value) is bool else value + 1 if type(value) is int else value + "x"
        )

    assert other(description) is False
    # The service's own additions stand in this description and are no difference.
    assert description["OutputDataConfig"]["KmsKeyId"] == "" and "KmsKeyId" not in request["OutputDataConfig"]
    assert set(description["ResourceConfig"]) - set(request["ResourceConfig"])
    role = {"RoleArn": description["RoleArn"] + "x"}
    for path, _value in recorded:
        for lack in (removed, emptied, nulled):
            lacking = with_one_value(description, path, lack)
            assert other(lacking) is False, path
            # Whatever else the description holds: a recorded value that differs beside the missing one.
            if path != ("RoleArn",):
                assert other({**lacking, **role}) is False, path
        assert other(with_one_value(description, path, another)) is True, path
    # Inside one field as well: a value that differs never hides a later one that is missing or in another form.
    output = description["OutputDataConfig"]
    names = list(request["OutputDataConfig"])
    first, last = names[0], names[-1]
    assert first != last and type(output[first]) is str
    differing = {**output, first: output[first] + "x"}
    assert other({**description, "OutputDataConfig": differing}) is True
    without_the_last = {name: value for name, value in differing.items() if name != last}
    assert other({**description, "OutputDataConfig": without_the_last}) is False
    assert other({**description, "OutputDataConfig": {**differing, last: 7}}) is False
    # The job's own identifier is a recorded value as well.
    assert other({**description, "TrainingJobArn": arn + "x"}) is True
    assert other({**description, "TrainingJobArn": ""}) is False
    assert other({name: value for name, value in description.items() if name != "TrainingJobArn"}) is False

    # A name or a list entry that the run did not record: no difference by itself, at any level that is read.
    more = [
        {"Environment": {"ORDINARY": "1"}},
        {"HyperParameters": {"ordinary": "1"}},
        {"VpcConfig": {"SecurityGroupIds": ["sg-ordinary"], "Subnets": ["subnet-ordinary"]}},
        {"StoppingCondition": {**description["StoppingCondition"], "MaxWaitTimeInSeconds": 5}},
        {"OutputDataConfig": {**description["OutputDataConfig"], "OrdinaryOption": {}}},
        {
            "AlgorithmSpecification": {
                **description["AlgorithmSpecification"],
                "ContainerArguments": [
                    *description["AlgorithmSpecification"]["ContainerArguments"],
                    "ordinary",
                ],
            }
        },
    ]
    for added in more:
        assert other({**description, **added}) is False, added
        # A recorded value that differs still counts beside it.
        assert other({**description, **added, **role}) is True, added
    # A null or an empty text under a name the run did not record makes the description incomplete, also
    # beside a recorded value that differs.
    for name, holder in (
        ("ProfilingStatus", None),
        ("OrdinaryOption", None),
        ("StoppingCondition", "MaxWaitTimeInSeconds"),
        ("OutputDataConfig", "OrdinaryOption"),
    ):
        for empty in (None, ""):
            added = {name: empty} if holder is None else {name: {**description[name], holder: empty}}
            assert other({**description, **added}) is False, (name, holder, empty)
            assert other({**description, **added, **role}) is False, (name, holder, empty)


@pytest.mark.parametrize("record", ["ACCEPTED", "AMBIGUOUS"])
@pytest.mark.parametrize("case", ["Failed", "Stopped", "another job ended"])
def test_a_run_whose_first_worker_left_a_report_keeps_that_report_and_answers_completed(
    monkeypatch, tmp_path, record, case
):
    """Each report pointer is written once: the first worker's report stays the run's report."""

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            run = await prepared_only_run(state, monkeypatch, record, first_report=True)
            first = await requested(run.report_request)
            assert first[0]["status"] == "available"
            assert first[0]["report"]["response"]["action"] == "input_admission_held"
            if case == "another job ended":
                state.native.states[run.job] = "Completed"
                run.service.describe = OTHER_JOBS["another run time limit"]
            else:
                state.native.states[run.job] = case
            stored_before, model_calls = everything(state), state.model.calls

            assert await resume(run.run_id) == [restoring(run.run_id), completed(run.run_id)]
            assert await resume(run.run_id, new_process=False) == [completed(run.run_id)]
            assert await resume(run.run_id) == [restoring(run.run_id), completed(run.run_id)]

            assert everything(state) == stored_before, "something was written"
            assert await requested(run.report_request) == first
            assert state.model.calls == model_calls and state.loaded == [] and state.invoked == []
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


# ------------------------------------------------------------------ no end report beside a worker that works


@pytest.mark.parametrize(
    "end", ["a failed job of the run's own", "an ended job whose description does not match"]
)
def test_no_end_report_is_stored_once_the_first_worker_has_published_its_task_checkpoint(
    monkeypatch, tmp_path, end
):
    """A first worker that is still at work saves its task checkpoint while a second process ends the run.

    The second process found only the prepared checkpoint and a job that ends the run: the run's own job that
    failed, or a completed job whose description does not match the recorded request. Before its report is
    written, the first worker's save lands. The report must be refused: the run's row is no longer the row of
    a run that has only its prepared checkpoint. The request fails and nothing of it is stored. For the failed
    job the next request takes the path of a run with a task checkpoint, which stores the one report of a
    failed job.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, policy, original, key, _before, prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            lose_the_first_worker(state, key)
            service = ServiceAnswers(monkeypatch, state, original.id)
            if end == "a failed job of the run's own":
                state.native.states[original.id] = "Failed"
            else:
                state.native.states[original.id] = "Completed"
                service.describe = OTHER_JOBS["another role"]
            prepared = json.loads(prepared_raw)
            report_request = {"action": "get_prompt_report", "run_id": context.run_id}
            actual_retain, landed = normal.retain_normal_prompt_report, []

            def retain(run_id, session_hash, report, **more):
                if not landed:
                    # The first worker's own save, with the bytes of its prepared checkpoint.
                    landed.append(more)
                    with activate_normal_run(context):
                        context.save_admitted_task(
                            copy.deepcopy(prepared["sdk_snapshot"]),
                            prepared["pending_tool_use_id"],
                            _task_causal_prefix(prepared),
                            original_job_name=original.id,
                            policy=policy,
                        )
                return actual_retain(run_id, session_hash, report, **more)

            monkeypatch.setattr(normal, "retain_normal_prompt_report", retain)
            events = await resume(context.run_id)

            assert landed == [{"prepared_only": True}]
            assert events[0] == restoring(context.run_id) and len(events) == 2
            assert events[1]["event"] == "resume_state" and events[1]["state"] == "failed", events
            assert events[1]["diagnostic"]["restore_stage"] == "report_retention"
            row = run_record(state, context.run_id)
            assert "task_checkpoint_ref" in row and "report_checkpoint_ref" not in row
            assert await requested(report_request) == [unavailable_report(context.run_id)]
            assert len(state.native.calls) == 1 and state.native.stops == []
            if end != "a failed job of the run's own":
                return

            # The next request restores the run from its task checkpoint and stores the report of a failed job.
            events = await resume(context.run_id)
            assert events == [restoring(context.run_id), completed(context.run_id)]
            report = await requested(report_request)
            assert report[0]["report"]["response"]["message"] == ended_message(
                original.id, "Failed", "unclassified"
            )
            assert len(state.native.calls) == 1 and state.native.stops == []
        finally:
            await close(state)

    asyncio.run(scenario())


def test_the_end_report_is_written_only_on_the_row_of_a_run_with_only_its_prepared_checkpoint():
    """The row check of the report publication, on rows written out by hand."""
    pointer = {
        "uri": "s3://ordinary/key",
        "version_id": "v",
        "sha256": "0" * 64,
        "byte_count": 1,
        "format": "json",
    }
    prepared = {"stage": "sft", "prepared_checkpoint_ref": pointer}
    admit = normal._report_row
    assert admit(("item", prepared), False, True) == ("item", prepared)
    assert admit(("item", {**prepared, "report_checkpoint_ref": pointer}), False, True)[1]["stage"] == "sft"
    for row in (
        {**prepared, "task_checkpoint_ref": pointer},
        {**prepared, "continuation": {}},
        {**prepared, "resumed_report_checkpoint_ref": pointer},
        {"stage": "sft"},
        {"stage": "enrolled", "prepared_checkpoint_ref": pointer},
    ):
        with pytest.raises(ValueError, match="only its prepared checkpoint"):
            admit(("item", row), False, True)
        # Every other report publication reads the row as before.
        assert admit(("item", row), False, False) == ("item", row)
        assert admit(("item", row), True, False) == ("item", row)
    for flag in (None, 1, "yes"):
        with pytest.raises(TypeError):
            admit(("item", prepared), False, flag)
    with pytest.raises(TypeError):
        admit(("item", prepared), True, True)


def test_the_report_flags_of_a_worker_that_took_over_and_of_the_row_condition_are_refused_together(
    monkeypatch,
):
    """The row condition belongs to the end report on the original pointer: the pair of flags is refused.

    Taken together the flags would publish on the pointer of a worker that took over, without the condition.
    """
    asked = []
    monkeypatch.setattr(normal, "retain_normal_prompt_report", lambda *values, **more: asked.append(more))
    with pytest.raises(TypeError, match="private report applicability must be source-owned bool DATA"):
        runtime._retain_prompt_report("0" * 32, {}, {}, None, _resumed=True, _prepared_only=True)
    assert asked == []


def test_only_the_exact_marked_refusal_ends_a_run():
    reader = normal._prepared_original_end
    end = normal._PreparedOriginalEnd("ordinary-job-1", "Failed", "fit_v1", confirmed=True)
    marked = ValueError("neutral")
    setattr(marked, normal._ORIGINAL_END, end)
    assert reader(marked) is end

    class OtherPromotionError(ValueError):
        pass

    forged = OtherPromotionError("neutral")
    setattr(forged, normal._ORIGINAL_END, end)
    other = ValueError("neutral")
    setattr(other, normal._ORIGINAL_END, {"job_name": "ordinary-job-1"})
    assert reader(forged) is None and reader(other) is None
    assert reader(ValueError("neutral")) is None and reader(None) is None
    try:
        raise RuntimeError("neutral") from marked
    except RuntimeError as wrapped:
        assert reader(wrapped) is None


# ------------------------------------------------------------------ what wakes such a run, and what does not


def test_a_wake_delivery_is_acknowledged_after_the_end_and_the_report_write_is_no_wake_record(
    monkeypatch, tmp_path
):
    """After the end, the answer to a resume request is one the callback function acknowledges.

    The callback function reads the first event of the answer and acknowledges `continuing` and `completed`.
    The process that ended the run answers `completed` first. The run's row changed only by the report pointer:
    the stream record of that write is not a record the callback function acts on, while the record of a task
    checkpoint is.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            run = await prepared_only_run(state, monkeypatch, "ACCEPTED", first_report=False)
            state.native.states[run.job] = "Failed"
            first = await resume(run.run_id)
            assert first == [restoring(run.run_id), completed(run.run_id)]
            # The first event of that request is not acknowledged; the first event of the next one is.
            states = [callback._resume_event_state(json.dumps(first[0]), run.run_id)]
            again = await resume(run.run_id, new_process=False)
            states.append(callback._resume_event_state(json.dumps(again[0]), run.run_id))
            assert states == ["restoring", "completed"]
            assert (
                states[0] not in callback._RESUME_ACKNOWLEDGED and states[1] in callback._RESUME_ACKNOWLEDGED
            )

            with state.ports.lock:
                after = copy.deepcopy(state.ports.items[run.key])
            arn = "arn:aws:dynamodb:us-west-2:" + "0" * 12 + ":table/ordinary/stream/2000-01-01T00:00:00.000"
            written = stream._stream_record("us-west-2", arn, run.before, after)
            assert callback._normal_readiness_candidate(written) is None
            # The same function selects the record of a task checkpoint written on the same row.
            with_task = copy.deepcopy(run.before)
            body = json.loads(with_task["record"]["S"])
            body["task_checkpoint_ref"] = body["prepared_checkpoint_ref"]
            raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
            with_task["record"] = {"S": raw}
            with_task["record_sha256"] = {"S": hashlib.sha256(raw.encode()).hexdigest()}
            assert callback._normal_readiness_candidate(
                stream._stream_record("us-west-2", arn, run.before, with_task)
            )
        finally:
            await close(state)

    asyncio.run(scenario())


# ------------------------------------------------------------------ the one automatic resume, and a later request


def test_a_resume_request_continues_the_run_after_the_one_automatic_resume_failed_before_the_task_checkpoint(
    monkeypatch, tmp_path
):
    """The held report says: one automatic attempt when the job ends; a resume request continues the run otherwise.

    The run has only its prepared checkpoint and a journal record without its outcome. Its job completed. The
    one resume request that the job's completion event sends meets a throttled read at the training service and
    fails before the task checkpoint is saved: the callback function does not acknowledge that answer, and
    nothing repeats the request. A later resume request, in a new process, makes the same check, takes the job,
    saves the task checkpoint and continues the run once to its final report.
    """
    monkeypatch.setenv("AMLAS_COLD_MODEL_VARIANT", "fit-only")

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, _policy, original, key, _before, _prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            run_id = context.run_id
            stored, unconfirmed = leave_unconfirmed(state, original.id, "AMBIGUOUS")
            state.original, state.run_id = original, run_id
            data = cloud_data(state, completed=True)  # installs the completed output of the fine-tuning job
            state.native.states[original.id] = "Completed"
            service = ServiceAnswers(monkeypatch, state, original.id)

            def throttled(_answer):
                raise ClientError(
                    {"Error": {"Code": "ThrottlingException", "Message": "neutral"}}, "ListTags"
                )

            # The one automatic attempt.
            service.tags = throttled
            stored_before, model_calls = everything(state), state.model.calls
            first = await resume(run_id)
            assert first == [restoring(run_id), failed_at_the_promotion(run_id)]
            for event in first:
                state_read = callback._resume_event_state(json.dumps(event), run_id)
                assert state_read not in callback._RESUME_ACKNOWLEDGED
            # Nothing was saved: no task checkpoint, the journal record as it was, no job, no model call.
            assert everything(state) == stored_before
            assert "task_checkpoint_ref" not in run_record(state, run_id)
            assert (
                state.model.calls == model_calls and len(state.native.calls) == 1 and state.native.stops == []
            )

            # A later resume request, in a new process that receives the stored records alone.
            data["stage_objects"] = [item for item in data["stage_objects"] if "/tasks/" not in item["key"]]
            first_row = json.loads(data["ddb"][key]["record"]["S"])
            assert "prepared_checkpoint_ref" in first_row and "task_checkpoint_ref" not in first_row
            answer = child(data, tmp_path / "later-request")

            closed = [
                {name: event.get(name) for name in ("event", "state", "status") if name in event}
                for event in answer["events"]
                if event.get("event") != "heartbeat"
            ]
            assert closed[:1] == [{"event": "resume_state", "state": "restoring"}]
            assert [value["event"] for value in closed[1:]] == ["run_started", "run_completed"], json.dumps(
                {"events": closed, "restore": answer["restore_diagnostic"]}, sort_keys=True
            )
            # One continuation: one snapshot was loaded and the agent was invoked once.
            assert len(answer["loaded"]) == 1 and len(answer["invoked"]) == 1
            # The same job is used: nothing is created, stopped or sent again.
            assert answer["new_training"] == answer["new_processing"] == answer["stops"] == []
            assert answer["ddb_after"][original.id] == {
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
            assert terminal["event"] == "run_completed" and terminal["run_id"] == run_id
            assert FIT_FINAL_TEXT in terminal["response"]["message"]
            after = json.loads(answer["ddb_after"][key]["record"]["S"])
            assert "task_checkpoint_ref" in after and "resumed_report_checkpoint_ref" in after
            assert after["continuation"]["invocation_state"] == "invoking"
            # The first worker's report is kept beside the final one.
            assert after.get("report_checkpoint_ref") == first_row.get("report_checkpoint_ref")
        finally:
            await close(state)

    asyncio.run(scenario())


def test_incomplete_descriptions_end_nothing_and_a_later_request_continues_the_run_to_its_final_report(
    monkeypatch, tmp_path
):
    """A transient answer of the training service must not end a run that a later request can continue.

    The run has only its prepared checkpoint, a journal record without its outcome and no report: its first
    worker was lost. Its job completed. Five resume requests in a row, each as a new process, meet a description
    of that job that lacks a recorded value or holds a null or an empty text. Each answers as a failed promotion
    and stores nothing. Then the service describes the job in full, and a later resume request in a new process
    takes the job and continues the run once to its final report, which is the run's one report.
    """
    monkeypatch.setenv("AMLAS_COLD_MODEL_VARIANT", "fit-only")

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            context, _policy, original, key, _before, _prepared_raw = await _fresh_unpromoted_original(
                state, monkeypatch
            )
            run_id = context.run_id
            stored, unconfirmed = leave_unconfirmed(state, original.id, "AMBIGUOUS")
            lose_the_first_worker(state, key)
            state.original, state.run_id = original, run_id
            data = cloud_data(state, completed=True)  # installs the completed output of the fine-tuning job
            state.native.states[original.id] = "Completed"
            service = ServiceAnswers(monkeypatch, state, original.id)
            report_request = {"action": "get_prompt_report", "run_id": run_id}

            stored_before, model_calls = everything(state), state.model.calls
            for change in INCOMPLETE:
                service.describe = WITHOUT_PROOF[change]
                events = await resume(run_id)
                assert events == [restoring(run_id), failed_at_the_promotion(run_id)], change
                assert everything(state) == stored_before, change + ": something was stored"
                assert await requested(report_request) == [unavailable_report(run_id)], change
            row = run_record(state, run_id)
            assert "report_checkpoint_ref" not in row and "task_checkpoint_ref" not in row
            assert (
                state.model.calls == model_calls and len(state.native.calls) == 1 and state.native.stops == []
            )

            # A later resume request, in a new process that receives the stored records alone.
            data["stage_objects"] = [item for item in data["stage_objects"] if "/tasks/" not in item["key"]]
            first_row = json.loads(data["ddb"][key]["record"]["S"])
            assert first_row == row
            answer = child(data, tmp_path / "later-request")

            closed = [
                {name: event.get(name) for name in ("event", "state", "status") if name in event}
                for event in answer["events"]
                if event.get("event") != "heartbeat"
            ]
            assert closed[:1] == [{"event": "resume_state", "state": "restoring"}]
            assert [value["event"] for value in closed[1:]] == ["run_started", "run_completed"], json.dumps(
                {"events": closed, "restore": answer["restore_diagnostic"]}, sort_keys=True
            )
            assert len(answer["loaded"]) == 1 and len(answer["invoked"]) == 1
            assert answer["new_training"] == answer["new_processing"] == answer["stops"] == []
            assert answer["ddb_after"][original.id] == {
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
            assert terminal["event"] == "run_completed" and terminal["run_id"] == run_id
            assert FIT_FINAL_TEXT in terminal["response"]["message"]
            after = json.loads(answer["ddb_after"][key]["record"]["S"])
            assert "task_checkpoint_ref" in after and "resumed_report_checkpoint_ref" in after
            # No report says that the run ended before it was continued.
            assert "report_checkpoint_ref" not in after
        finally:
            await close(state)

    asyncio.run(scenario())
