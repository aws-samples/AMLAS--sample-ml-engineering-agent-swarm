"""A first worker that is lost after its model received the fine-tune result, and the worker that follows it.

Without a worker stop the first worker waits for its fine-tune job, gives the result to its model and goes on in the
same conversation: it reloads the tuned adapter, generates and evaluates. It writes no continuation to the run row.
When that worker is lost in those later stages, the next resume request reaches a fresh process. These tests run that
second process on the transport DATA the first one left behind.

Component evidence only (the first worker runs in this process up to a named point and its transport DATA is copied
there; the second worker is a child process that receives only that DATA). Nothing here shows a session limit of a
hosting service, a deployed wake, a real model or a real job.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import os
import re
import sys
import threading
from pathlib import Path

import normal_sft_cold_fixture as fixture
import pytest
import test_normal_sft_cold_continuation as continuation
from model_acquisition_fixtures import ACCOUNT
from normal_run_status_answers import run_ended
from normal_sft_cold_fixture import (
    FINAL_TEXT,
    SFT_USE,
    FullGraphModel,
    close,
    cloud_data,
    original_precommit,
    payloads,
    publish_pair,
    setup,
)
from test_normal_run_sft_checkpoint import wire_decode, wire_encode
from test_normal_sft_cold_continuation import child, current_transport
from test_normal_unconfirmed_original_report import unclear_message
from test_normal_wake_linkage_run_row_fields import task_row as declared_task_row
from test_runtime_connected_warm_model import close_original_worker
from test_runtime_generation_originals import publish_generation
from test_runtime_prompt_entry import inert_runtime_setup
from test_runtime_sft_reload_originals import publish_reload

from amlas import app as runtime
from amlas.async_callback import lambda_handler as callback_source
from amlas.backends.ports import QwenSftBackend
from amlas.control_plane.sft_state import SessionSftStore
from amlas.tui.chat import recovery_notice
from amlas.tui.chat import tool_binding_backend as binding

pytest_plugins = ("test_runtime_prompt_entry",)
pytestmark = pytest.mark.usefixtures("inert_runtime_setup")
PATH = Path(__file__).resolve()
VARIANT = "reload-first"
# The same script in a second worker whose clock for unresolved observations moves in steps, so that the product's
# own wall-clock cap on them is reached in seconds; the cap itself is the product's.
CAPPED_VARIANT = VARIANT + "+stepped-unresolved-clock"
UNRESOLVED_CLOCK_STEP_SECONDS = 120.0
RELOAD_USE = "cold-original-reload"
# Upper bound for the first worker to reach its named point and for the second worker to end. A slow machine
# needs the room; a worker that never gets there still fails when the bound ends.
WORKER_WAIT_SECONDS = 600
# The three points at which the first worker is lost, each after its model received the fine-tune result.
GENERATION_CREATED = "generation-created"
EVALUATION_RUNNING = "evaluation-running"
RELOAD_BEING_PREPARED = "reload-being-prepared"
# The fixed sentence of every held report, written out by hand.
HELD_SENTENCE = "Model input was held at the admission boundary."
# The sentence the continuation adds after the held text of its turn, written out by hand.
CONTINUATION_HOLD_SENTENCE = (
    " This hold does not undo earlier actions, and any jobs already submitted may still be running."
)


def unsubmitted_reload_sentence(reload, fine_tune):
    """The sentence a held report adds for a reload whose record shows a create attempt and no job, by hand."""
    return (
        " The run's stored record shows a request to create the reload job "
        + reload
        + " and no such job; the runtime does not send that request again, so the tuned model from the"
        " fine-tuning job "
        + fine_tune
        + " was not reloaded, nothing was generated or evaluated, and the output of the fine-tuning job stays"
        " stored under that job."
    )


class ReloadFirstModel(FullGraphModel):
    """After the fine-tune result, reload the tuned adapter in its own message; then the unchanged script."""

    def post_sft_stage(self, known):
        reload = known.get(RELOAD_USE)
        if reload is None:
            return [(RELOAD_USE, "reload_qwen_sft", {"request_ref": known[SFT_USE]["request_ref"]})]
        assert (
            reload.get("event_type") == "original_reload_completed"
            and reload.get("status") == "verified_completed"
            and reload.get("data_only") is True
        ), "SDK saw a reload result that is not its admitted completed result"
        return None


def install_reload_script(monkeypatch):
    """Add the script above to the fixture's variants; every other variant stays as it is."""
    variants = fixture.model_for_variant
    monkeypatch.setattr(
        fixture,
        "model_for_variant",
        lambda variant: ReloadFirstModel() if variant in (VARIANT, CAPPED_VARIANT) else variants(variant),
    )


class Lines(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def stored(store):
    """The handles a store holds now; the worker thread may add one while this reads."""
    for _attempt in range(20):
        try:
            return tuple(store._records.values())
        except RuntimeError:
            continue
    raise AssertionError("the store changed during every read")


def complete_reload(state, handle):
    """Native completion output of one accepted reload job, once per job."""
    if (
        handle.extra.get("operation") != "reload"
        or handle.extra.get("submission_state") != "accepted"
        or type(handle.extra.get("staged_refs")) is not dict
        or state.native.states.get(handle.id) != "InProgress"
    ):
        return
    publish_reload(handle, state.objects)
    state.native.states[handle.id] = "Completed"


def complete_generation(state, handle):
    """Native completion output of one accepted generation job, once per job."""
    if (
        handle.extra.get("submission_state") != "accepted"
        or state.native.states.get(handle.id) != "InProgress"
    ):
        return
    ref = handle.extra["run_binding"]["prompts_ref"]
    uri = ref["uri"].split("/", 3)
    response = state.objects.get_object(
        Bucket=uri[2],
        Key=uri[3],
        VersionId=ref["version_id"],
        ExpectedBucketOwner=handle.extra["catalog"].account_id,
    )
    body = response["Body"]
    try:
        raw = body.read(ref["byte_count"] + 1)
    finally:
        body.close()
    assert len(raw) == ref["byte_count"] and hashlib.sha256(raw).hexdigest() == ref["sha256"]
    prompts = [json.loads(line) for line in raw.splitlines()]
    assert len(prompts) == 164
    publish_generation(state.objects, handle, prompts)
    state.native.states[handle.id] = "Completed"


def complete_evaluation(state, handle):
    """Native completion output of one accepted evaluation job, once per job."""
    if (
        handle.extra.get("submission_state") != "accepted"
        or state.native.states.get(handle.id) != "InProgress"
    ):
        return
    publish_pair(state, handle)


def complete_jobs(state, backend, *, evaluation=True):
    """Only native completion outputs for jobs the worker holds; every submit stays in the worker's tools."""
    for handle in stored(backend._sft_store):
        complete_reload(state, handle)
    for handle in stored(backend._generation_store):
        complete_generation(state, handle)
    if evaluation:
        for handle in stored(backend._pair_store):
            complete_evaluation(state, handle)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def first_request(state, name):
    """The create request the stand-in native service holds for a job: the one that created it."""
    if name in state.native.processing:
        return state.native.processing[name]
    return next(value for value in state.native.calls if value["TrainingJobName"] == name)


def run_row(transport):
    return json.loads(transport["ddb"]["PROMPT_RUN#" + transport["run_id"]]["record"]["S"])


def job_names(transport):
    return [value["TrainingJobName"] for value in transport["training_requests"]]


def stored_objects(transport):
    """Key, version and digest of the bytes of every object of both stores of a transport."""
    return {
        (
            value["key"],
            value["version"],
            hashlib.sha256(
                value["raw"] if type(value["raw"]) is bytes else value["raw"].encode("utf-8")
            ).hexdigest(),
        )
        for value in (*transport["checkpoint_objects"], *transport["stage_objects"])
    }


def stored_reports(before, after, pointer):
    """How many report objects the second worker stored; each must be the one its pointer names, bytes included."""
    new = sorted(entry for entry in stored_objects(after) - stored_objects(before) if "/reports/" in entry[0])
    assert all(
        pointer["uri"].endswith("/" + key)
        and pointer["version_id"] == version
        and pointer["sha256"] == digest
        for key, version, digest in new
    )
    return len(new)


def job_output(transport, name):
    """Key, version and digest of every stored object under the output path of one training job."""
    request = next(value for value in transport["training_requests"] if value["TrainingJobName"] == name)
    root = request["OutputDataConfig"]["S3OutputPath"].split("/", 3)[3] + "/"
    return {entry for entry in stored_objects(transport) if entry[0].startswith(root)}


def text_before_the_recovery_record(message, row):
    """The worker's own text of a final message that ends with the runtime recovery record of this run.

    The record is the last block of the message: its heading occurs once, after one blank line, and the last
    line of the message names the three ids of the started run row and ends with the last of them.
    """
    text, start, record = message.rpartition("\n\n" + recovery_notice.REPORT_HEADING + "\n")
    assert start and recovery_notice.REPORT_HEADING not in text, "the message holds no single recovery record"
    started = row["continuation"]
    ids = [
        recovery_notice.group_digest(value)
        for value in (
            started["operation_digest"],
            started["sdk_snapshot_sha256"],
            row["task_checkpoint_ref"]["sha256"],
        )
    ]
    last = record.split("\n")[-1]
    assert all(value in last for value in ids) and message.endswith(ids[-1] + "."), (
        "the message does not end with the recovery record: " + repr(message[-200:])
    )
    return text


async def lose_first_worker(state, monkeypatch, point):
    """Run the first worker past its fine-tune result to the named point; return the transport DATA at that point.

    The DATA is copied inside the worker's own call, as a loss at that line would leave it. The worker of this
    process is ended afterwards; nothing it does after the copy reaches the second worker.
    """
    await original_precommit(state, monkeypatch)
    left = {}
    once = threading.Lock()

    def copy_transport():
        # One copy, by the first call that reaches a cut. The interpreter's switch interval is raised for the
        # copy so that, as far as the interpreter allows, no other thread runs meanwhile and the copy is the
        # state at one instant. That is best effort and no lock: a thread that already waits for the
        # interpreter, or one that returns from a blocking call, can still run. A store that changes size
        # under the copy raises, and the copy is then taken again.
        with once:
            if left:
                return
            interval = sys.getswitchinterval()
            sys.setswitchinterval(1000.0)
            try:
                for _attempt in range(20):
                    try:
                        transport = cloud_data(state)
                        results = payloads(state.agent.messages)
                        break
                    except RuntimeError:
                        continue
                else:
                    raise AssertionError("the stores changed during every copy")
            finally:
                sys.setswitchinterval(interval)
            # The first worker's model has the result of this job; the copy helper marks it as running.
            transport["states"][transport["original_job"]] = "Completed"
            # The stand-in service records a created job in two steps; a job that exists is in progress.
            for value in transport["training_requests"]:
                transport["states"].setdefault(value["TrainingJobName"], "InProgress")
            left["cut"] = (transport, results)

    create_training = state.native.create_training_job
    create_processing = state.native.create_processing_job
    adapter = state.adapters[QwenSftBackend]
    stage_create = adapter._stage_create

    def created_training(**values):
        result = create_training(**values)
        if point == GENERATION_CREATED and "-gen-" in values["TrainingJobName"]:
            copy_transport()
        return result

    def created_processing(**values):
        result = create_processing(**values)
        if point == EVALUATION_RUNNING and "-pair-" in values["ProcessingJobName"]:
            copy_transport()
        return result

    def staging(**values):
        # The reload's record holds its create attempt; nothing is staged and no job exists yet.
        if point == RELOAD_BEING_PREPARED and values["operation"] == "reload":
            copy_transport()
        return stage_create(**values)

    monkeypatch.setattr(state.native, "create_training_job", created_training)
    monkeypatch.setattr(state.native, "create_processing_job", created_processing)
    monkeypatch.setattr(adapter, "_stage_create", staging)
    cloud_data(state, completed=True)  # installs the completed output of the fine-tune job
    state.native.states[state.original.id] = "Completed"
    deadline = asyncio.get_running_loop().time() + WORKER_WAIT_SECONDS
    while not left:
        assert not state.reader.done(), "the first worker ended before " + point
        assert asyncio.get_running_loop().time() < deadline, "the first worker did not reach " + point
        complete_jobs(state, state.backend, evaluation=False)
        await asyncio.sleep(0.005)
    await close_original_worker(state.work, state.reader)
    return left["cut"]


def second_worker(monkeypatch, transport, directory, *, read_report=False, variant=VARIANT):
    """A fresh process that receives only the transport DATA and runs this file's entry point."""
    monkeypatch.setattr(continuation, "PATH", PATH)
    monkeypatch.setenv("AMLAS_COLD_MODEL_VARIANT", variant)
    return child(transport, directory, read_report=read_report)


def closed(events):
    return [
        {key: event[key] for key in ("event", "state", "status", "found") if key in event} for event in events
    ]


def acknowledged(event, run_id):
    """The wake function's own parser and acknowledgement set decide whether this first event ends its retries."""
    state = callback_source._resume_event_state(json.dumps(event, separators=(",", ":")), run_id)
    return state in callback_source._RESUME_ACKNOWLEDGED


@pytest.mark.parametrize("point", [GENERATION_CREATED, EVALUATION_RUNNING])
def test_second_worker_finishes_the_run_after_the_first_worker_was_lost_in_a_later_stage(
    monkeypatch, tmp_path, point
):
    async def scenario():
        install_reload_script(monkeypatch)
        state = setup(monkeypatch, tmp_path, variant=VARIANT)
        try:
            transport, results = await lose_first_worker(state, monkeypatch, point)
            run_id, fine_tune = transport["run_id"], transport["original_job"]
            row = run_row(transport)
            assert results[SFT_USE]["event_type"] == "original_sft_completed"
            assert results[RELOAD_USE]["event_type"] == "original_reload_completed"
            assert "task_checkpoint_ref" in row and "continuation" not in row, (
                "the first worker wrote a continuation: " + repr(sorted(row))
            )
            assert not [name for name in row if "report" in name]
            # The made-up row of the wake linkage tests carries the fields of this real row at its task checkpoint.
            assert set(row) == set(declared_task_row())
            before = job_names(transport)
            reloads = [name for name in before if name != fine_tune and "-gen-" not in name]
            generations = [name for name in before if "-gen-" in name]
            evaluations = [name for name in transport["processing_requests"] if "-pair-" in name]
            assert (
                len(before) == len(set(before))
                and len(reloads) == 1
                and transport["states"][reloads[0]] == "Completed"
            )
            if point == GENERATION_CREATED:
                assert 1 <= len(generations) <= 2 and not evaluations
                assert all(transport["states"][name] == "InProgress" for name in generations)
            else:
                assert len(generations) == 2 and len(evaluations) == 1
                assert all(transport["states"][name] == "Completed" for name in generations)
                assert transport["states"][evaluations[0]] == "InProgress"

            answer = second_worker(monkeypatch, transport, tmp_path / "second-worker")
            events = closed(answer["events"])
            assert events[0] == {"event": "resume_state", "state": "restoring"}, events
            assert [value["event"] for value in events[1:]] == ["run_started", "run_completed"], events
            assert not acknowledged(answer["events"][0], run_id), (
                "a restoring worker must keep the record retrying"
            )
            # One restore, one claim, one start.
            assert answer["loaded"] == 1 and answer["invoked"] == 1
            restored = [
                line for line in answer["restore_lines"] if line.startswith("normal_restore_completed")
            ]
            assert len(restored) == 1, answer["restore_lines"]
            after = answer["run_row"]
            assert (
                after["continuation"]["invocation_state"] == "invoking"
                and after["continuation"]["epoch"] == 2
            )
            assert after["task_checkpoint_ref"] == row["task_checkpoint_ref"]
            # A resume request that arrives while the second worker works starts nothing and ends the retries.
            assert closed(answer["busy_resume"]) == [{"event": "resume_state", "state": "continuing"}]
            assert acknowledged(answer["busy_resume"][0], run_id)
            # No second job of any family: jobs that existed are met again, the others are created once.
            names = answer["training"]
            assert len(names) == len(set(names)) == 4, "a second native job was created: " + repr(names)
            assert set(before) <= set(names) and names.count(fine_tune) == 1
            assert len([name for name in names if "-gen-" in name]) == 2
            assert [name for name in names if name != fine_tune and "-gen-" not in name] == reloads
            pairs = [name for name in answer["processing"] if "-pair-" in name]
            assert len(pairs) == 1 and set(evaluations) <= set(pairs)
            assert len(answer["new_training"]) == 2 - len(generations)
            assert len(answer["new_processing"]) == 1 - len(evaluations)
            # Only a generation or evaluation job that existed is asked for again, once, and it is adopted. The
            # fine-tune and the reload are answered from their records: no create call names them.
            assert sorted(answer["refused_creates"]) == sorted(generations + evaluations)
            assert sorted(answer["adopted"]) == sorted(generations + evaluations)
            # A job that is met again is the job of the same request: the create request the second worker
            # sent for it equals the one that created it.
            assert answer["adopted_with_another_request"] == []
            assert answer["stops"] == 0
            assert answer["reload_answers"] == [
                {"status": "submitted", "accepted": True, "job_name": reloads[0]}
            ]
            seen = answer["results"]
            assert seen[SFT_USE]["request_ref"] == results[SFT_USE]["request_ref"]
            assert seen[RELOAD_USE]["request_ref"] == results[RELOAD_USE]["request_ref"]
            for use in (
                RELOAD_USE,
                "cold-original-generation-base",
                "cold-original-generation-tuned",
                "cold-original-pair",
            ):
                assert seen[use]["status"] == "verified_completed", (use, seen[use])
            # A report is stored: the second worker's own pointer, readable by the next fresh process.
            terminal = answer["events"][-1]
            assert terminal["worker_finished"] is True and FINAL_TEXT in terminal["response"]["message"]
            # The final text comes first; the message ends with the runtime recovery record of this run.
            assert FINAL_TEXT in text_before_the_recovery_record(terminal["response"]["message"], after)
            assert "resumed_report_checkpoint_ref" in after and "report_checkpoint_ref" not in after
            assert stored_reports(transport, answer["transport"], after["resumed_report_checkpoint_ref"]) == 1
            # Nothing the second worker wrote to the run row changed what the run's wake record is bound to.
            assert callback_source._normal_stream_linkage(after) == callback_source._normal_stream_linkage(
                row
            )
            expected = [
                {
                    "event": "prompt_report",
                    "status": "available",
                    "run_id": run_id,
                    "found": True,
                    "report": terminal,
                }
            ]
            assert answer["report"] == expected
            # A later resume request in the second worker's process starts nothing and ends the retries.
            assert answer["later_resume"] == [
                {"event": "resume_state", "state": "completed", "run_id": run_id}
            ]
            assert acknowledged(answer["later_resume"][0], run_id)
            assert answer["after_later_resume"] == {
                "model_calls": answer["model_calls"],
                "training": names,
                "processing": answer["processing"],
                "restore_lines": answer["restore_lines"],
            }
            reader = second_worker(
                monkeypatch, answer["transport"], tmp_path / "report-reader", read_report=True
            )
            assert reader["report"] == expected, "the next fresh process lost the stored report"
            assert reader["training"] == names and reader["model_calls"] == 0
        finally:
            await close(state)

    asyncio.run(scenario())


def test_known_limit_first_worker_lost_while_the_reload_was_being_prepared_ends_held_without_evaluation(
    monkeypatch, tmp_path
):
    """Pins a known limit; it is not the wanted behaviour.

    The reload's record holds a create attempt and no submission, and no reload job exists. The second worker's
    reload request is answered from that record as ambiguous: after an unclear attempt the product never submits a
    reload again. The reload stays unobservable, the wait on it closes at the product's wall-clock cap for
    unresolved observations, and the run ends with the held report: the fine-tune is kept, nothing is generated or
    evaluated. The stored report names that cause in one fixed sentence after the held sentence and before the
    runtime recovery record, with only the reload job's and the fine-tuning job's names filled in, and the run's
    status reads as ended. When a reload after an unclear attempt can be settled, this test becomes the recovery
    test (the run reloads, generates, evaluates and reports).
    """

    async def scenario():
        install_reload_script(monkeypatch)
        state = setup(monkeypatch, tmp_path, variant=VARIANT)
        try:
            transport, results = await lose_first_worker(state, monkeypatch, RELOAD_BEING_PREPARED)
            run_id, fine_tune = transport["run_id"], transport["original_job"]
            row = run_row(transport)
            assert results[SFT_USE]["event_type"] == "original_sft_completed" and RELOAD_USE not in results
            assert "task_checkpoint_ref" in row and "continuation" not in row
            assert not [name for name in row if "report" in name]
            assert job_names(transport) == [fine_tune], "a job beside the fine-tune existed at the cut"
            journal = {
                key: item
                for key, item in transport["ddb"].items()
                if item.get("record_kind") == {"S": "amlas-private-sft-operation-v1"} and key != fine_tune
            }
            assert len(journal) == 1, sorted(journal)
            reload_name, attempted = next(iter(journal.items()))
            assert attempted["record_revision"] == {"N": "1"}
            assert attempted["record_state"] == {"S": "CREATE_ATTEMPTED"}

            answer = second_worker(monkeypatch, transport, tmp_path / "second-worker", variant=CAPPED_VARIANT)
            events = closed(answer["events"])
            assert events[0] == {"event": "resume_state", "state": "restoring"}, events
            assert [value["event"] for value in events[1:]] == ["run_started", "run_completed"], events
            assert answer["loaded"] == 1 and answer["invoked"] == 1
            restored = [
                line for line in answer["restore_lines"] if line.startswith("normal_restore_completed")
            ]
            assert len(restored) == 1, answer["restore_lines"]
            # The reload is answered from its record and is never submitted again: no create call, no second job.
            assert answer["reload_answers"] == [
                {"status": "ambiguous", "accepted": False, "job_name": reload_name}
            ]
            assert answer["refused_creates"] == [] and answer["stops"] == 0
            assert (
                answer["training"] == [fine_tune] and answer["new_training"] == answer["new_processing"] == []
            )
            assert not [name for name in answer["processing"] if "-pair-" in name]
            assert answer["transport"]["ddb"][reload_name] == attempted, "the reload's record changed"
            # Every observation of the reload is unresolved; the wait closes at the product's cap.
            assert {key for key in answer["observed"] if key.startswith("reload:")} == {"reload:UNKNOWN"}
            polls = [line for line in answer["wait_lines"] if line.startswith("normal_unknown_poll")]
            last = re.fullmatch(
                r"normal_unknown_poll run_id=" + run_id + r" operation=RELOAD polls=\d+ elapsed_s=(\d+) "
                r"limit_s=(\d+) outcome=closed",
                polls[-1],
            )
            assert last is not None, polls[-3:]
            assert int(last[1]) >= int(last[2]) == int(binding._PRECOMMIT_UNKNOWN_WALL_CLOCK_SECONDS)
            assert len(polls) >= 2 and all(line.endswith("outcome=waiting") for line in polls[:-1])
            # The model received no reload result; the run ends with the held report and no evaluation.
            assert RELOAD_USE not in answer["results"] and answer["model_calls"] == 1
            terminal = answer["events"][-1]
            assert terminal["worker_finished"] is True
            assert terminal["response"]["action"] == "input_admission_held"
            assert FINAL_TEXT not in terminal["response"]["message"]
            # One report, the second worker's own; the fine-tune's record and the run's wake linkage are as they were.
            after = answer["run_row"]
            # The held message ends with the runtime recovery record of this run.
            assert text_before_the_recovery_record(terminal["response"]["message"], after).strip()
            assert "resumed_report_checkpoint_ref" in after and "report_checkpoint_ref" not in after
            assert stored_reports(transport, answer["transport"], after["resumed_report_checkpoint_ref"]) == 1
            assert (
                after["continuation"]["invocation_state"] == "invoking"
                and after["continuation"]["epoch"] == 2
            )
            assert answer["transport"]["ddb"][fine_tune] == transport["ddb"][fine_tune]
            # The output of the fine-tuning job stays stored under that job, bytes included.
            kept = job_output(transport, fine_tune)
            assert kept and kept <= job_output(answer["transport"], fine_tune), (
                "the stored output of the fine-tuning job changed"
            )
            # The stored report's message names the cause: one fixed sentence right after the held sentence and
            # before the runtime recovery record, with only the two job names filled in.
            stored_text = text_before_the_recovery_record(
                answer["report"][0]["report"]["response"]["message"], after
            )
            cause = unsubmitted_reload_sentence(reload_name, fine_tune)
            # The whole text before the record, so that no other identifier can stand in it.
            assert stored_text == HELD_SENTENCE + cause + CONTINUATION_HOLD_SENTENCE, stored_text
            assert stored_text.count(cause) == 1 and run_id not in stored_text
            # The run's status reads as ended, with the action of its held report.
            assert answer["status"] == [
                run_ended(run_id, after["sft"]["native_job_arn"], "input_admission_held")
            ]
            assert callback_source._normal_stream_linkage(after) == callback_source._normal_stream_linkage(
                row
            )
            assert answer["report"] == [
                {
                    "event": "prompt_report",
                    "status": "available",
                    "run_id": run_id,
                    "found": True,
                    "report": terminal,
                }
            ]
            assert answer["later_resume"] == [
                {"event": "resume_state", "state": "completed", "run_id": run_id}
            ]
        finally:
            await close(state)

    asyncio.run(scenario())


class HeldBackend:
    """The values the held text and the close of an unresolved wait read of a backend."""

    def __init__(self, cycle):
        self._input_cycle = cycle
        self._warm_capture_lock = threading.Lock()
        self._precommit_unresolved = {}
        self._warm_closed = None
        self._warm_closed_diagnostic = None

    note = binding.ToolBindingBackend._note_precommit_unresolved


def reload_waited(
    reload, fine_tune, *, kind="reload", operation="reload", state="CREATE_ATTEMPTED", snapshot=None
):
    """A pending reload as the second worker holds it: its handle carries the stored record of its create."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Checkpoint:
        producer_job_arn: str

    @dataclass(frozen=True)
    class Intent:
        operation: str
        checkpoint: Checkpoint

    @dataclass(frozen=True)
    class Record:
        intent: Intent
        native_job_name: str
        disposition: str
        revision: int
        submission_snapshot: object

    arn = "arn:aws:sagemaker:us-west-2:" + ACCOUNT + ":training-job/"
    record = Record(Intent(operation, Checkpoint(arn + fine_tune)), reload, state, 1, snapshot)
    handle = binding.JobHandle(
        reload,
        "qwen_sft",
        arn + reload,
        {"operation": operation, "submission_state": "ambiguous", "campaign_reservation": record},
    )
    return binding._PendingOriginalProducer(
        kind, "use-1", "sft_" + "a" * 32, None, handle, None, None, (), None, os.getpid()
    )


def closed_wait(monkeypatch, backend, pending):
    """Unresolved observations of one pending until the product's wall-clock cap closes the wait."""
    steps = itertools.count()
    monkeypatch.setattr(
        binding, "_precommit_unknown_clock", lambda: next(steps) * UNRESOLVED_CLOCK_STEP_SECONDS
    )
    with pytest.raises(binding._InputAdmissionHeldError):
        for _poll in range(100):
            backend.note(pending)
    assert backend._warm_closed == "submission_unresolved"


def test_held_report_names_a_reload_that_has_a_create_attempt_and_no_job(monkeypatch):
    """Only a closed wait on a reload whose record shows a create attempt and no job adds the cause sentence.

    Every other hold, a later turn and a job name that is not plain get the held text as before, byte for byte.
    """
    reload, fine_tune = "ordinary-sft-" + "1" * 40, "ordinary-sft-" + "2" * 40
    held = binding._held_text
    backend = HeldBackend("turn-1")
    assert held(backend) == HELD_SENTENCE
    closed_wait(monkeypatch, backend, reload_waited(reload, fine_tune))
    assert held(backend) == HELD_SENTENCE + unsubmitted_reload_sentence(reload, fine_tune)
    # A later turn of the same backend gets the fixed sentence alone.
    backend._input_cycle = "turn-2"
    assert held(backend) == HELD_SENTENCE
    # The first fine-tune hold keeps its own sentences; a note of one cause does not change the other.
    other = HeldBackend("turn-1")
    other._unconfirmed_sft = ("turn-1", fine_tune)
    assert held(other) == unclear_message(fine_tune)
    # An unconfirmed-SFT note of this turn decides the text alone, also when its name is not a plain job name.
    closed_wait(monkeypatch, other, reload_waited(reload, fine_tune))
    assert held(other) == unclear_message(fine_tune)
    other._unconfirmed_sft = ("turn-1", "-" + fine_tune)
    assert held(other) == HELD_SENTENCE
    # Any other closed wait: another operation, a reload record in another state or with a submission, a record
    # of another operation, and names that are not plain job names.
    for pending in (
        *(
            reload_waited(reload, fine_tune, kind=kind)
            for kind in ("data", "case", "preparation", "sft", "generation", "pair")
        ),
        reload_waited(reload, fine_tune, kind="sft", operation="train"),
        reload_waited(reload, fine_tune, state="AMBIGUOUS"),
        reload_waited(reload, fine_tune, state="ACCEPTED"),
        reload_waited(reload, fine_tune, state="RESERVED"),
        reload_waited(reload, fine_tune, snapshot=object()),
        reload_waited(reload, fine_tune, operation="train"),
        *(
            reload_waited(name, fine_tune)
            for name in ("", "-" + reload, reload + " and more", reload + "\n", "a" * 64, "arn:aws:ordinary")
        ),
        *(reload_waited(reload, name) for name in ("", "-" + fine_tune, fine_tune + "/x", "b" * 64)),
    ):
        backend = HeldBackend("turn-1")
        closed_wait(monkeypatch, backend, pending)
        assert held(backend) == HELD_SENTENCE, pending
    # A wait that has not reached its cap notes nothing.
    backend = HeldBackend("turn-1")
    monkeypatch.setattr(binding, "_precommit_unknown_clock", lambda: 0.0)
    backend.note(reload_waited(reload, fine_tune))
    assert backend._warm_closed is None and held(backend) == HELD_SENTENCE
    # A record that cannot be read leaves the close of the wait as it was and adds nothing.

    class Unreadable:
        @property
        def intent(self):
            raise RuntimeError("unreadable record")

        disposition, submission_snapshot, native_job_name = "CREATE_ATTEMPTED", None, reload

    broken = reload_waited(reload, fine_tune)
    broken.record.extra["campaign_reservation"] = Unreadable()
    backend = HeldBackend("turn-1")
    closed_wait(monkeypatch, backend, broken)
    assert held(backend) == HELD_SENTENCE
    # The longest plain names are shown.
    backend = HeldBackend("turn-1")
    closed_wait(monkeypatch, backend, reload_waited("a" * 63, "b" * 63))
    assert held(backend) == HELD_SENTENCE + unsubmitted_reload_sentence("a" * 63, "b" * 63)


async def run_second_worker(data, directory, read_report, variant):
    """The second worker: one resume request in this fresh process, the native outputs of its jobs, its evidence."""
    monkeypatch = pytest.MonkeyPatch()
    inert_runtime_setup.__wrapped__(monkeypatch)
    install_reload_script(monkeypatch)
    state = setup(monkeypatch, directory, captured=data, variant=variant)
    if variant == CAPPED_VARIANT:
        steps = itertools.count()
        monkeypatch.setattr(
            binding, "_precommit_unknown_clock", lambda: next(steps) * UNRESOLVED_CLOCK_STEP_SECONDS
        )
    lines = Lines()
    logging.getLogger().addHandler(lines)
    run_id = data["run_id"]
    training_before, processing_before = len(state.native.calls), len(state.native.processing)
    reload_answers, observed = [], {}
    reload, observe = SessionSftStore.reload, SessionSftStore.observe

    def noted_reload(store, ref):
        result = reload(store, ref)
        reload_answers.append({key: result.get(key) for key in ("status", "accepted", "job_name")})
        return result

    def noted_observe(store, ref):
        result = observe(store, ref)
        key = str(result.get("operation")) + ":" + str(result.get("status"))
        observed[key] = observed.get(key, 0) + 1
        return result

    monkeypatch.setattr(SessionSftStore, "reload", noted_reload)
    monkeypatch.setattr(SessionSftStore, "observe", noted_observe)

    async def request(action):
        return [
            event
            async for event in runtime.agent_invocation({"action": action, "run_id": run_id})
            if event.get("event") != "heartbeat"
        ]

    def facts():
        return {
            "model_calls": state.model.calls,
            "training": [value["TrainingJobName"] for value in state.native.calls],
            "processing": list(state.native.processing),
            "restore_lines": [line for line in lines.messages if line.startswith("normal_restore_")],
        }

    events = []

    async def read():
        async for event in runtime.agent_invocation({"action": "resume_prompt_run", "run_id": run_id}):
            if event.get("event") != "heartbeat":
                events.append(event)

    try:
        if read_report:
            return {"pid": os.getpid(), "report": await request("get_prompt_report"), **facts()}
        reader = asyncio.create_task(read())
        state.reader, state.events = reader, events
        deadline = asyncio.get_running_loop().time() + WORKER_WAIT_SECONDS
        busy = None
        while not reader.done() and asyncio.get_running_loop().time() < deadline:
            # The resume stream starts the run only after the claim; before that the worker holds no job.
            if any(event.get("event") == "run_started" for event in events):
                if busy is None:
                    busy = await asyncio.wait_for(request("resume_prompt_run"), 60)
                complete_jobs(state, state.work.engines[-1].tool_backend)
            await asyncio.sleep(0.005)
        ended = reader.done()
        if ended:
            await reader
        report = await request("get_prompt_report")
        status = await request("get_prompt_run_status") if ended else None
        before_later = facts()
        later = await request("resume_prompt_run") if ended else None
        backend = state.work.engines[-1].tool_backend if state.work.engines else None
        seen = payloads(state.model.messages_seen[-1]) if state.model.messages_seen else {}
        return {
            "pid": os.getpid(),
            "ended": ended,
            "events": events,
            "busy_resume": busy,
            "report": report,
            "status": status,
            "later_resume": later,
            "after_later_resume": facts(),
            **before_later,
            "loaded": len(state.loaded),
            "invoked": len(state.invoked),
            "new_training": [value["TrainingJobName"] for value in state.native.calls[training_before:]],
            "new_processing": list(state.native.processing)[processing_before:],
            "refused_creates": list(state.native.duplicates),
            "stops": len(state.native.stops),
            "adopted": sorted(
                handle.id
                for store in ((backend._generation_store, backend._pair_store) if backend is not None else ())
                for handle in stored(store)
                if handle.extra.get("adopted_existing") is True
            ),
            "adopted_with_another_request": sorted(
                handle.id
                for store in ((backend._generation_store, backend._pair_store) if backend is not None else ())
                for handle in stored(store)
                if handle.extra.get("adopted_existing") is True
                and canonical(handle.extra["request"]) != canonical(first_request(state, handle.id))
            ),
            "reload_answers": reload_answers,
            "observed": observed,
            "results": {
                use: {
                    key: value.get(key)
                    for key in ("event_type", "status", "request_ref", "success", "accepted")
                }
                for use, value in seen.items()
                if use == SFT_USE
                or use == RELOAD_USE
                or use.startswith(("cold-original-generation-", "cold-original-pair"))
            },
            "wait_lines": [
                line
                for line in lines.messages
                if line.startswith(("normal_unknown_poll", "AMLAS_INPUT_HOLD"))
            ],
            "run_row": json.loads(state.ports.items["PROMPT_RUN#" + run_id]["record"]["S"]),
            "transport": current_transport(state, data),
        }
    finally:
        logging.getLogger().removeHandler(lines)
        await close(state)
        monkeypatch.undo()


if __name__ == "__main__":
    assert sys.argv[1] == "--cold-component" and sys.argv[3] in ("current", "report")
    raw = sys.stdin.buffer.read()
    assert hashlib.sha256(raw).hexdigest() == sys.argv[4]
    evidence = asyncio.run(
        run_second_worker(
            wire_decode(json.loads(raw)),
            Path(sys.argv[2]),
            sys.argv[3] == "report",
            os.environ["AMLAS_COLD_MODEL_VARIANT"],
        )
    )
    print(json.dumps(wire_encode(evidence), sort_keys=True, separators=(",", ":")))
