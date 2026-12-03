"""An error that is not a hold in the worker that took over a run after its fine-tuning job.

The first worker of a normal run saved its checkpoint and ended while the fine-tuning job ran. The job completed
and a resume request restored the run in a replacement worker, which started its one invocation of the agent. That
invocation then ended with an error and without an input hold: a model call that failed, a model call that still
failed after its retries, a fence that refused a call after one failed qualification, or a failure after the
model's last answer.

The tests pin what a client gets. The run ends with one report that the runtime writes itself. The report names
the fine-tuning job, says that it completed and that its output stays stored under that job, gives the stage and the
closed class of the error, and says what the user can do next. It is stored as the report of the resumed run, beside
the first worker's report, and a report request returns it. The resume request ends with that report, a later resume
request in the same process answers ``completed``, and no later request writes a second report, submits a job or
asks the model. The report, the events and the product's log lines never hold the text of the error. A status
request then says that the run has ended: it repeats the report's action, its message names no final response, it
reads the same in a process that keeps no resume record of the run, and it writes nothing.

One run takes no error end. A first worker that waited for its fine-tuning job can finish the run itself and
store the agent's final report, and a late resume request that reaches a new process then continues the run once
more. When that continuation fails, the request ends with the closed ``failed`` answer, nothing is stored, and a
report request still returns the first worker's final report. The same holds when that continuation ends with a
hold or a guardrail intervention. A run without a first report and a first report
that is a hold, a guardrail intervention or a report of the runtime itself keep the error end as it is. So does
a first report that holds a text of the product in the place of an answer: the text of a turn whose model call
failed, in its two forms, the waiting text of a paused turn, and the three fixed texts of a turn whose original
work is closed, still pending or left without a known outcome. Such a report has the action of an ordinary turn,
and the backend reads it with the definitions it writes the texts with; cases pin that tie on the turns that the
backend really returns. Beside such a report a hold or a guardrail intervention of the take-over is stored as
well, as in earlier releases. A stored
report that cannot be read or verified counts as a final report for the error end, because storing nothing can
never hide one. A hold or a guardrail intervention of the take-over is still stored beside such a report, as it
was before the error end existed: it is withheld only for a final report that the read returned.

The error end is taken only with the checks of the held end: a replaced backend, agent, claim or snapshot, a changed
system prompt, a removed approval, a changed continuation token and a refused qualification each leave the closed
``failed`` answer and no report. Controls pin what stays as it was: an error before the invocation started and an
error of the restore store nothing and leave the run resumable, a restore that the input check held is held and not
ended, a transient model error and a transient restore error are retried, a hold inside the invocation and a failed
held end never take the error end, a fence refusal after a hold, of a model call or of the backend's before-tool
check, ends with the held report while the run record still names this worker's invocation and stores none when it
names another, a worker that loses the start write to another
worker and a second worker that is refused at the claim store no report, a refused report retention is not
completed, and the report of a fine-tuning job that ended ``Failed`` or ``Stopped`` keeps its content.

Scripted models and strict neutral native ports only. The fixtures establish source behaviour, not a model
service, native storage or a deployed run.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import inspect
import json
import logging
import textwrap
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import normal_sft_cold_fixture as cold
import pytest
import test_normal_resumed_run_held as held
from botocore.exceptions import EndpointConnectionError, ReadTimeoutError
from normal_run_status_answers import job_ended, run_ended, unavailable
from normal_sft_cold_fixture import FIT_FINAL_TEXT, close, cloud_data, original_precommit, setup
from sdk_scripted_model import ScriptedModel
from strands.hooks import BeforeModelCallEvent
from test_runtime_busy_ownership import managed_report_context as managed_report_context
from test_runtime_connected_warm_model import close_original_worker
from test_runtime_prompt_entry import inert_runtime_setup as inert_runtime_setup

from amlas import app as runtime
from amlas.config import bedrock_creds
from amlas.config.settings import Settings
from amlas.control_plane import normal_run_checkpoint as checkpoint
from amlas.tui.chat import engine as chat_engine
from amlas.tui.chat import recovery_notice, tool_binding_backend
from amlas.tui.chat.engine import ChatEngine, _RestoreAdmissionHeldError
from amlas.tui.chat.models import ChatResponse
from amlas.tui.chat.tool_binding_backend import AgentTurn, ToolBindingBackend, render_agent_turn

pytest_plugins = ("test_runtime_prompt_entry",)
pytestmark = pytest.mark.usefixtures("inert_runtime_setup")

WAIT = held.WAIT
RESUMED_POINTER = held.RESUMED_POINTER
# A text that stands only in the scripted errors: no answer and no product log line may hold it.
TOKEN = "declared-error-text-" + hashlib.sha256(b"error end of a resumed run").hexdigest()[:24]
ENDPOINT = "https://declared.invalid"
FAILED_CONTINUATION = {"restore_stage": "continuation", "exception_class": "ValueError"}
FAILED_LINE = "normal_restore_unavailable reason=final restore_stage=continuation exception_class="
CLOSING_HOLD_LINE = "AMLAS_INPUT_HOLD phase=completion_run reason=completion_refused"
FENCE_HOLD_LINE = "AMLAS_INPUT_HOLD phase=completion_fence reason=fence_refused"
# The whole message of the status once the report of the error end is stored, written out by hand.
ENDED_STATUS_MESSAGE = (
    "This run has ended. The final report is kept: read it with the runtime action get_prompt_report and this"
    " run_id. The run cannot be resumed. To try again, send a prompt; a new run starts from the beginning."
)
# What the runtime knows of the verified original fine-tuning job when it builds the report.
ORIGINAL = {
    "job_name": "declared-original-job",
    "recipe_id": "full_v1",
    "trained": True,
    "full_training_complete": True,
}


def end_message(job_name, exception_class="ValueError"):
    """The fixed sentences of the report, before the runtime recovery record."""
    return (
        "Fine-tuning finished. The SFT training job "
        + job_name
        + " ended Completed. Its output stays stored under that job. The worker that took over after fine-tuning"
        " stopped with an error while it continued the run (stage: continuation, error class: "
        + exception_class
        + "), and no final report of the agent was stored. This end does not undo earlier actions, and any jobs"
        " already submitted may still be running. The runtime did not run the continuation again and did not"
        " submit the SFT training job again. The run has ended and cannot be resumed. To try again, send a"
        " prompt; a new run starts from the beginning."
    )


def end_data(job_name, recipe_id, exception_class="ValueError"):
    return {
        "original_sft": {
            "job_name": job_name,
            "native_status": "Completed",
            "recipe_id": recipe_id,
            "checkpoint": True,
        },
        "diagnostic": {"restore_stage": "continuation", "exception_class": exception_class},
        "data_only": True,
        "quality_success": False,
    }


def stored(state):
    """Every row of the fixture and the sha256 of every stored object in its two object stores, by key and version."""
    objects = dict(state.ports.objects)
    objects.update({key: raw for key, raw in state.objects.objects.items() if type(key) is tuple})
    return (
        copy.deepcopy(state.ports.items),
        {key: hashlib.sha256(raw).hexdigest() for key, raw in objects.items()},
    )


def effects(state, seen):
    return (seen.calls, len(state.native.calls), len(state.native.processing), len(state.work.engines))


def later_clock(monkeypatch):
    """A resume clock the test can move past the pause that follows a failed answer."""
    ahead = SimpleNamespace(seconds=0.0)
    monkeypatch.setattr(runtime, "_resume_clock", lambda: time.monotonic() + ahead.seconds)
    return ahead


def without_run_started(events):
    """The events of a resume request without ``run_started``: a request that fails fast may end before it."""
    return [pair for pair in held.shape(events) if pair != ("run_started", None)]


def taken_over(
    monkeypatch,
    tmp_path,
    caplog,
    *,
    fail_at=(1,),
    error=None,
    inside=None,
    prepare=None,
    drive=None,
    after=None,
):
    """One run up to its submitted fine-tuning job; the first worker ends, the job completes, one resume request.

    The model calls of the replacement are counted from 1. A call whose number is in ``fail_at`` raises
    ``error()``, by default a plain error whose text holds ``TOKEN``; every other call answers from the script,
    which reads the job once and then gives its final text. ``inside(state, engine)`` runs inside a failing call
    before it raises. ``prepare(state, seen)`` runs right before the resume request. ``drive(state, seen)`` sends
    that request and returns its events, by default all of them. ``after(state, seen)`` runs in the same event
    loop once the request has ended.
    """
    seen = SimpleNamespace(armed=False, calls=0, state=None, after=None)
    scripted = cold.FullGraphModel.stream

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        if seen.armed:
            seen.calls += 1
            if seen.calls in fail_at:
                if inside is not None:
                    inside(seen.state, seen.state.work.engines[-1])
                raise error() if error is not None else RuntimeError("declared model failure " + TOKEN)
        async for event in scripted(self, messages, tool_specs, system_prompt, **kwargs):
            yield event

    # The fixture keeps the model's stream as it is at setup, so the switch sits on the class before the setup.
    monkeypatch.setattr(cold.FullGraphModel, "stream", stream)

    async def no_sleep(delay):
        return None

    # A retried model call does not wait in a test.
    monkeypatch.setattr(tool_binding_backend, "_model_retry_sleep", no_sleep)

    async def scenario():
        state = seen.state = setup(monkeypatch, tmp_path, variant="fit-only")
        try:
            await original_precommit(state, monkeypatch)
            await close_original_worker(state.work, state.reader)
            cloud_data(state, completed=True)  # installs the completed output of the fine-tuning job
            state.native.states[state.original.id] = "Completed"
            seen.report_request = {"action": "get_prompt_report", "run_id": state.run_id}
            seen.resume_request = {"action": "resume_prompt_run", "run_id": state.run_id}
            seen.report_before = await held.requested(seen.report_request)
            seen.first_report = held.record_of(state).get("report_checkpoint_ref")
            seen.record_before = held.record_of(state)
            training, processing = len(state.native.calls), len(state.native.processing)
            if prepare is not None:
                prepare(state, seen)
            caplog.clear()  # the lines read below are those of the resume request
            seen.armed = True
            with caplog.at_level(logging.WARNING):
                if drive is None:
                    seen.resume = await asyncio.wait_for(held.requested(seen.resume_request), WAIT)
                else:
                    seen.resume = await asyncio.wait_for(drive(state, seen), WAIT)
            seen.record = held.record_of(state)
            seen.new_training = len(state.native.calls) - training
            seen.new_processing = len(state.native.processing) - processing
            # The lines of the product's own loggers; the agent SDK may log an error of its model as it likes.
            seen.lines = [
                record.getMessage() for record in caplog.records if record.name.split(".", 1)[0] == "amlas"
            ]
            seen.report_after = await held.requested(seen.report_request)
            if after is not None:
                seen.after = await after(state, seen)
        finally:
            await close(state)

    asyncio.run(scenario())
    return seen


def assert_error_end(run, *, exception_class="ValueError", hold_line=CLOSING_HOLD_LINE):
    """The resume request ends with the source-written report of the resumed run; returns that final event."""
    assert held.shape(run.resume) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("run_completed", None),
    ]
    terminal = run.resume[-1]
    assert terminal["status"] == "response_received" and terminal["worker_finished"] is True
    response = terminal["response"]
    job_name = run.state.original.id
    assert response["action"] == "original_sft_ended" and response["suggestions"] == []
    assert response["data"] == end_data(job_name, "fit_v1", exception_class)
    head, heading, block = response["message"].partition(held.RECORD_HEADING)
    # The fixed sentences with the job and the closed diagnostic, then the runtime recovery record.
    assert head == end_message(job_name, exception_class)
    assert heading and block.splitlines()[-1].startswith("Records: ")
    # The text of the error is in no answer and in no line of the product's log, and the model's text is not copied.
    shown = json.dumps(run.resume) + "\n".join(run.lines)
    assert TOKEN not in shown and "declared.invalid" not in shown and FIT_FINAL_TEXT not in shown
    # The log lines of the request are those of every failed continuation: the restore line of the started
    # invocation, one hold line (of the closing handler, or of the fence that refused), and the one final
    # line with the stage and the class.
    assert [line for line in run.lines if line.startswith("AMLAS_INPUT_HOLD")] == [hold_line]
    restore_lines = [line for line in run.lines if line.startswith("normal_restore")]
    assert [line.split(" ", 1)[0] for line in restore_lines] == [
        "normal_restore_completed",
        "normal_restore_unavailable",
    ]
    assert restore_lines[1] == FAILED_LINE + exception_class
    assert not [line for line in run.lines if line.startswith("PROMPT_REPORT_PERSISTENCE_FAILED")]
    # The report is stored as the report of the resumed run, beside the first worker's report, and is what a
    # report request returns. Nothing else of the run record changed but the started invocation.
    assert type(run.record.get(RESUMED_POINTER)) is dict and run.record["stage"] == "sft"
    assert type(run.first_report) is dict and run.record["report_checkpoint_ref"] == run.first_report
    assert run.record["continuation"]["invocation_state"] == "invoking"
    assert {
        key: value for key, value in run.record.items() if key not in (RESUMED_POINTER, "continuation")
    } == (run.record_before)
    assert run.report_after == [
        {
            "event": "prompt_report",
            "status": "available",
            "run_id": run.state.run_id,
            "found": True,
            "report": terminal,
        }
    ]
    # No fine-tuning job and no other job was submitted.
    assert run.new_training == run.new_processing == 0
    return terminal


def assert_failed_without_a_report(run, diagnostic=None):
    """The resume request failed closed: no response, no report of the resumed run, no new job."""
    assert without_run_started(run.resume) == [("resume_state", "restoring"), ("resume_state", "failed")]
    assert run.resume[-1]["diagnostic"] == (FAILED_CONTINUATION if diagnostic is None else diagnostic)
    assert all("response" not in event for event in run.resume)
    assert RESUMED_POINTER not in run.record and run.report_after == run.report_before
    assert run.new_training == run.new_processing == 0


async def later_requests(state, seen):
    """A report and two resume requests of the same process after the run ended."""
    before, kept = effects(state, seen), stored(state)
    again = await held.requested(seen.resume_request)
    report = await held.requested(seen.report_request)
    once_more = await held.requested(seen.resume_request)
    return SimpleNamespace(
        again=again,
        once_more=once_more,
        report=report,
        started_nothing=effects(state, seen) == before,
        wrote_nothing=stored(state) == kept,
    )


# ------------------------------------------------------------------ the error end through the runtime entry


def test_a_failed_model_call_of_the_take_over_ends_the_run_with_a_stored_report(
    monkeypatch, tmp_path, caplog
):
    run = taken_over(monkeypatch, tmp_path, caplog, after=later_requests)
    assert_error_end(run)
    # The replacement asked the model once, and the failed call was not repeated.
    assert run.calls == 1
    # A later resume request of the process that ended the run answers completed, a report request returns the
    # same report, and neither starts or writes anything.
    completed = [{"event": "resume_state", "state": "completed", "run_id": run.state.run_id}]
    assert run.after.again == completed and run.after.once_more == completed
    assert run.after.report == run.report_after
    assert run.after.started_nothing and run.after.wrote_nothing


def test_a_failed_model_call_after_a_tool_cycle_ends_the_same_way(monkeypatch, tmp_path, caplog):
    """The first call of the replacement reads the job; the call after that tool result fails."""
    run = taken_over(monkeypatch, tmp_path, caplog, fail_at=(2,))
    terminal = assert_error_end(run)
    assert run.calls == 2
    # The report names no tool of the cycle; its fixed sentence says that earlier actions stand.
    assert set(terminal["response"]["data"]) == {"original_sft", "diagnostic", "data_only", "quality_success"}
    assert "does not undo earlier actions" in terminal["response"]["message"]


def test_a_fence_refusal_that_no_hold_preceded_ends_the_run_with_the_report_and_no_model_call(
    monkeypatch, tmp_path, caplog
):
    """One qualification fails at the fence before the first model call of the replacement."""
    continuation = ChatEngine.continue_normal_completion
    qualify = checkpoint.NormalRunContext.qualify_completion
    armed, refused = [], []

    def qualify_or_refuse_once(self, token, **kwargs):
        if armed:
            armed.clear()
            refused.append(True)
            raise ValueError("declared refusal of one qualification " + TOKEN)
        return qualify(self, token, **kwargs)

    def continue_with_one_refused_fence(self):
        # Registered before the fences of the continuation: the refusal meets the fence of the first call.
        self._normal_agent.hooks.add_callback(BeforeModelCallEvent, lambda event: armed.append(True))
        return continuation(self)

    monkeypatch.setattr(checkpoint.NormalRunContext, "qualify_completion", qualify_or_refuse_once)
    monkeypatch.setattr(ChatEngine, "continue_normal_completion", continue_with_one_refused_fence)
    run = taken_over(monkeypatch, tmp_path, caplog, fail_at=())
    # The fence refused the first model call, so the model was never asked. No hold preceded the refusal,
    # and the qualification passed again when the run was ended: the report is stored.
    assert refused == [True] and run.calls == 0
    assert_error_end(run, hold_line=FENCE_HOLD_LINE)


@pytest.mark.parametrize("failing", [(1,), (1, 2, 3, 4)], ids=["heals", "exhausted"])
def test_a_transient_model_error_is_retried_as_before_and_ends_the_run_only_when_the_retries_end(
    monkeypatch, tmp_path, caplog, failing
):
    run = taken_over(
        monkeypatch,
        tmp_path,
        caplog,
        fail_at=failing,
        error=lambda: ReadTimeoutError(endpoint_url=ENDPOINT),
    )
    retries = [line for line in run.lines if line.startswith("model_call_retry")]
    if failing == (1,):
        # One retry heals the call: the run continues to the model's final text, as before.
        assert len(retries) == 1 and run.calls == 3
        terminal = run.resume[-1]
        assert terminal["event"] == "run_completed" and terminal["status"] == "response_received"
        assert terminal["response"]["action"] == "tool_agent_turn"
        assert FIT_FINAL_TEXT in terminal["response"]["message"]
        assert not [line for line in run.lines if line.startswith("normal_restore_unavailable")]
    else:
        # The call and its three retries fail: the run ends with the report, where the resume had answered failed.
        assert len(retries) == 3 and run.calls == 4
        terminal = assert_error_end(run)
        # The call was retried, so the fixed sentences of the report must not say that nothing was retried.
        fixed = terminal["response"]["message"].partition(held.RECORD_HEADING)[0]
        assert "retr" not in fixed.replace(run.state.original.id, "")


def test_an_error_after_the_last_answer_of_the_model_ends_the_run_with_the_report(
    monkeypatch, tmp_path, caplog
):
    """The model gave its final text; the step that turns it into the response fails."""
    respond = ChatEngine._agent_turn_response
    armed = {}

    def refuse_the_answer(self, turn, message=""):
        if armed:
            raise RuntimeError("declared failure after the answer " + TOKEN)
        return respond(self, turn, message)

    monkeypatch.setattr(ChatEngine, "_agent_turn_response", refuse_the_answer)
    run = taken_over(
        monkeypatch, tmp_path, caplog, fail_at=(), prepare=lambda state, seen: armed.setdefault("on", True)
    )
    # The class of the error is one of the closed categories; the model's own text is not in the report.
    assert_error_end(run, exception_class="RuntimeError")
    assert run.calls == 2


def test_a_request_in_a_process_without_resume_memory_writes_no_second_report(monkeypatch, tmp_path, caplog):
    async def without_memory(state, seen):
        runtime._RESUME_WORKERS.clear()
        before, kept = effects(state, seen)[:3], stored(state)
        again = await held.requested(seen.resume_request)
        return SimpleNamespace(
            again=again,
            report=await held.requested(seen.report_request),
            started_nothing=effects(state, seen)[:3] == before,
            wrote_nothing=stored(state) == kept,
        )

    run = taken_over(monkeypatch, tmp_path, caplog, after=without_memory)
    assert_error_end(run)
    # The continuation of the run has an owner. A new process answers as after every ended take-over: it asks no
    # model, submits no job, and the refused restore writes neither a second report nor anything else.
    assert held.shape(run.after.again) == [("resume_state", "restoring"), ("resume_state", "failed")]
    assert run.after.again[-1]["diagnostic"] == {
        "restore_stage": "snapshot_load",
        "exception_class": "ValueError",
    }
    assert run.after.started_nothing and run.after.wrote_nothing
    assert run.after.report == run.report_after


def test_the_status_after_the_error_end_repeats_the_action_of_the_report_and_names_no_final_response(
    monkeypatch, tmp_path, caplog
):
    """The stored report is the runtime's own, so the status must not call it a final response."""

    async def status_and_report(state, seen):
        status_request = {"action": "get_prompt_run_status", "run_id": state.run_id}
        before, kept = effects(state, seen), stored(state)
        status = await held.requested(status_request)
        report = await held.requested(seen.report_request)
        # A process that keeps no resume record of the run reads the same stored record and report.
        runtime._RESUME_WORKERS.clear()
        without_memory = await held.requested(status_request)
        # While a worker of this process is busy with the run, a poll adds no ended key and finds no report.
        with runtime._PROMPT_REPORT_LOCK:
            runtime._ACTIVE_PROMPT_REPORTS.add(state.run_id)
        try:
            busy = await held.requested(status_request)
            busy_report = await held.requested(seen.report_request)
        finally:
            with runtime._PROMPT_REPORT_LOCK:
                runtime._ACTIVE_PROMPT_REPORTS.discard(state.run_id)
        return SimpleNamespace(
            status=status,
            report=report,
            without_memory=without_memory,
            busy=busy,
            busy_report=busy_report,
            started_nothing=effects(state, seen) == before,
            wrote_nothing=stored(state) == kept,
        )

    run = taken_over(monkeypatch, tmp_path, caplog, after=status_and_report)
    terminal = assert_error_end(run)
    run_id = run.state.run_id
    # The whole answer, as written out by hand for a stored final report with the action of the runtime's report.
    ended = run_ended(run_id, run.record["sft"]["native_job_arn"], "original_sft_ended")
    assert run.after.status == [ended]
    # The same, spelled out: the report's own action, the plain sentence of an ended run, no final response.
    answer = run.after.status[0]
    assert (answer["status"], answer["found"], answer["run_state"]) == ("available", True, "ended")
    assert answer["ended_action"] == terminal["response"]["action"] == "original_sft_ended"
    assert answer["message"] == ENDED_STATUS_MESSAGE and "final response" not in answer["message"]
    assert (answer["progress"]["state"], answer["progress"]["report"]) == ("final_report_stored", "resumed")
    # The report that the message points to is the report of the error end.
    assert run.after.report == run.report_after and run.after.report[0]["report"] == terminal
    # A process without a resume record of the run answers the same.
    assert run.after.without_memory == [ended]
    # Under the busy mark the poll keeps the stored facts without an ended key, and the report read finds nothing.
    assert run.after.busy == [{key: ended[key] for key in ("event", "status", "run_id", "found", "progress")}]
    assert run.after.busy_report == [
        {"event": "prompt_report", "status": "unavailable", "run_id": run_id, "found": False}
    ]
    # None of these requests asked the model, submitted a job, built an engine or wrote anything.
    assert run.after.started_nothing and run.after.wrote_nothing


def test_an_abandoned_resume_request_still_leaves_the_report(monkeypatch, tmp_path, caplog):
    """The caller closes the stream after its first event; the worker ends the run on its own."""

    async def abandon(state, seen):
        stream = runtime.agent_invocation(seen.resume_request)
        first = await stream.__anext__()
        await stream.aclose()
        deadline = asyncio.get_running_loop().time() + WAIT
        while True:
            with runtime._PROMPT_REPORT_LOCK:
                busy = state.run_id in runtime._ACTIVE_PROMPT_REPORTS
            if not busy:
                return [first]
            assert asyncio.get_running_loop().time() < deadline, (
                "the worker of the abandoned request never ended"
            )
            await asyncio.sleep(0.005)

    run = taken_over(monkeypatch, tmp_path, caplog, drive=abandon)
    assert run.resume == [{"event": "resume_state", "state": "restoring", "run_id": run.state.run_id}]
    assert type(run.record.get(RESUMED_POINTER)) is dict
    report = run.report_after[0]
    assert report["status"] == "available" and report["report"]["status"] == "response_received"
    response = report["report"]["response"]
    assert response["action"] == "original_sft_ended"
    assert response["data"] == end_data(run.state.original.id, "fit_v1")
    assert TOKEN not in json.dumps(run.report_after)


# ------------------------------------------------------------------ each check of the error end fails closed


def replace_backend(state, engine):
    engine.tool_backend = copy.copy(engine.tool_backend)


def replace_agent(state, engine):
    engine._normal_agent = SimpleNamespace(system_prompt=engine._normal_agent.system_prompt)


def replace_claim(state, engine):
    engine._normal_completion = (*engine._normal_completion,)


def replace_snapshot(state, engine):
    engine._normal_completion_snapshot = engine._normal_completion_snapshot + " "


def change_prompt(state, engine):
    engine._normal_agent.system_prompt = engine._normal_agent.system_prompt + " Changed after the notice."


def remove_approval(state, engine):
    engine.tool_backend.approval_policy.allowlist.remove("qwen_sft_flow")


def change_token(state, engine):
    held.rewrite_record(state, held.another_token)


@pytest.mark.parametrize(
    "change",
    [
        replace_backend,
        replace_agent,
        replace_claim,
        replace_snapshot,
        change_prompt,
        remove_approval,
        change_token,
    ],
    ids=["backend", "agent", "claim", "snapshot", "prompt", "approval", "token"],
)
def test_a_change_during_the_failed_call_leaves_the_failed_answer_and_no_report(
    monkeypatch, tmp_path, caplog, change
):
    run = taken_over(monkeypatch, tmp_path, caplog, inside=change)
    assert run.calls == 1
    assert_failed_without_a_report(run)
    assert TOKEN not in json.dumps(run.resume) + "\n".join(run.lines)


def test_a_refused_report_retention_is_not_completed(monkeypatch, tmp_path, caplog):
    retain = checkpoint.retain_normal_prompt_report

    def refuse_resumed(run_id, session_hash, report, *, resumed=False):
        if resumed:
            raise ValueError("declared refusal of the resumed report")
        return retain(run_id, session_hash, report)

    monkeypatch.setattr(checkpoint, "retain_normal_prompt_report", refuse_resumed)
    run = taken_over(monkeypatch, tmp_path, caplog, after=later_requests)
    answers = [*run.resume, *run.after.again]
    assert not any(event.get("state") == "completed" for event in answers)
    assert not any(event.get("status") == "response_received" for event in answers)
    assert held.shape(run.after.again) == [("resume_state", "failed")]
    assert RESUMED_POINTER not in run.record and run.report_after == run.report_before
    assert run.after.started_nothing


# ------------------------------------------------------------------ what stays as it was, through the runtime entry


def assert_continued_to_the_final_text(state, events):
    assert held.shape(events) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("run_completed", None),
    ]
    terminal = events[-1]
    assert terminal["status"] == "response_received" and terminal["response"]["action"] == "tool_agent_turn"
    assert FIT_FINAL_TEXT in terminal["response"]["message"]
    assert type(held.record_of(state).get(RESUMED_POINTER)) is dict


def test_an_error_before_the_invocation_started_stores_nothing_and_the_next_resume_continues(
    monkeypatch, tmp_path, caplog
):
    """The continuation refuses before its start write: the run is not ended, and a later resume continues it."""
    ahead = later_clock(monkeypatch)
    ready = recovery_notice.check_recovery_notice_ready
    refused = []

    def refuse_once(agent, context):
        if not refused:
            refused.append(True)
            raise ValueError("declared refusal before the start write " + TOKEN)
        return ready(agent, context)

    monkeypatch.setattr(recovery_notice, "check_recovery_notice_ready", refuse_once)

    async def resume_again(state, seen):
        claim = held.record_of(state)["continuation"]
        ahead.seconds += runtime._RESUME_FAILED_COOLDOWN_SECONDS + 1
        return SimpleNamespace(
            claim=claim, events=await asyncio.wait_for(held.requested(seen.resume_request), WAIT)
        )

    run = taken_over(monkeypatch, tmp_path, caplog, fail_at=(), after=resume_again)
    assert refused == [True] and run.calls == 2
    assert_failed_without_a_report(run)
    # The claim had started nothing, and the next restore took it and continued the run to the model's final text.
    assert run.after.claim["invocation_state"] == "ready"
    assert_continued_to_the_final_text(run.state, run.after.events)


@pytest.mark.parametrize("kind", ["permanent", "transient", "held"])
def test_an_error_of_the_restore_stores_nothing_and_the_run_stays_resumable(
    monkeypatch, tmp_path, caplog, kind
):
    """The restore fails once before the continuation: a plain refusal, a transient error, or an input hold."""
    ahead = later_clock(monkeypatch)
    claim = ChatEngine.claim_normal_completion
    hold = {
        "schema_version": 1,
        "data_only": True,
        "boundary": "HISTORY_TEXT",
        "message_position": 1,
        "message_count": 2,
        "message_role": "user",
        "message_blocks": ["text"],
        "outcome": "BLOCKED",
        "reason": "NATIVE_BLOCKED",
    }
    errors = {
        "permanent": lambda: ValueError("declared refusal of the restore " + TOKEN),
        "transient": lambda: EndpointConnectionError(endpoint_url=ENDPOINT),
        "held": lambda: _RestoreAdmissionHeldError(copy.deepcopy(hold)),
    }
    refused, pauses = [], []

    def refuse_once(self, context, task):
        if not refused:
            refused.append(True)
            raise errors[kind]()
        return claim(self, context, task)

    monkeypatch.setattr(ChatEngine, "claim_normal_completion", refuse_once)
    monkeypatch.setattr(runtime, "_restore_pause", pauses.append)

    async def resume_again(state, seen):
        if kind == "transient":
            return None
        ahead.seconds += runtime._RESUME_FAILED_COOLDOWN_SECONDS + 1
        return await asyncio.wait_for(held.requested(seen.resume_request), WAIT)

    run = taken_over(monkeypatch, tmp_path, caplog, fail_at=(), after=resume_again)
    assert refused == [True]
    if kind == "transient":
        # The restore attempt is repeated inside the same request, and the run continues.
        assert len(pauses) == 1
        assert_continued_to_the_final_text(run.state, run.resume)
        return
    assert pauses == []
    diagnostic = {
        "restore_stage": "snapshot_load",
        "exception_class": "ValueError" if kind == "permanent" else "Exception",
    }
    assert run.resume[1] == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run.state.run_id,
        "diagnostic": diagnostic,
    }
    if kind == "held":
        # A restore that the input check held is held, with its cause, and not ended.
        assert held.shape(run.resume) == [
            ("resume_state", "restoring"),
            ("resume_state", "failed"),
            ("prompt_run_status", None),
        ]
        assert run.resume[2]["run_state"] == "restore_held" and run.resume[2]["restore_hold"] == hold
    else:
        assert held.shape(run.resume) == [("resume_state", "restoring"), ("resume_state", "failed")]
    assert RESUMED_POINTER not in run.record and run.report_after == run.report_before
    assert_continued_to_the_final_text(run.state, run.after)


OTHER_TOKEN = "f" * 32


def other_worker_started(record):
    """The run record as it reads after another worker won the single-use start write."""
    continuation = record["continuation"]
    continuation["epoch"] = 2
    continuation["invocation_state"] = "invoking"
    continuation["invocation_token"] = OTHER_TOKEN


SFT_CAPTURE_HOLD_LINE = "AMLAS_INPUT_HOLD phase=sft_capture reason=callback_refused"


def hold_before_a_fence(monkeypatch, call, *, then=None):
    """Set the input hold in the take-over right before a fence of the continuation, and record every fence.

    With ``call`` ``"model"`` a callback registered before the fences sets the hold at each model call without
    raising. With ``call`` ``"tool"`` the backend's own before-tool check holds: the SFT capture that it calls
    raises at the first tool call of the take-over, so the check sets the hold and cancels the tool. ``then()``
    runs at the hold, before the fence of the same event. Each fence is recorded as the class of its event,
    whether the hold was set when it ran, and whether it refused. Returns what the patches saw.
    """
    continuation = ChatEngine.continue_normal_completion
    capture = ToolBindingBackend._capture_normal_sft_call
    seen = SimpleNamespace(armed=False, held=[], fences=[])

    def capture_or_refuse(self, event, **kwargs):
        if seen.armed and not seen.held:
            seen.held.append(type(event).__name__)
            if then is not None:
                then()
            raise ValueError("declared refusal of the SFT capture")
        return capture(self, event, **kwargs)

    def continue_with_a_hold_before_the_fence(self):
        backend, hooks = self.tool_backend, self._normal_agent.hooks
        add = hooks.add_callback

        def recorded(fence):
            def fence_of_the_continuation(event):
                hold = backend._input_hold
                try:
                    fence(event)
                except BaseException:
                    seen.fences.append((type(event).__name__, hold, "refused"))
                    raise
                seen.fences.append((type(event).__name__, hold, "passed"))

            return fence_of_the_continuation

        def add_recording_the_fences(event_type, callback, **kwargs):
            if getattr(callback, "__name__", None) == "fence":
                callback = recorded(callback)
            return add(event_type, callback, **kwargs)

        if call == "model":

            def hold(event):
                with backend._input_lock:
                    backend._input_hold = True
                seen.held.append(type(event).__name__)
                if then is not None:
                    then()

            # Registered before the fences of the continuation: the hold precedes the fence of the first model call.
            add(BeforeModelCallEvent, hold)
        else:
            seen.armed = True
        monkeypatch.setattr(hooks, "add_callback", add_recording_the_fences)
        return continuation(self)

    monkeypatch.setattr(ChatEngine, "continue_normal_completion", continue_with_a_hold_before_the_fence)
    monkeypatch.setattr(ToolBindingBackend, "_capture_normal_sft_call", capture_or_refuse)
    return seen


# The fences that ran in each variant: (event class, hold set when the fence ran, outcome).
FENCES_OF = {
    "model": [("BeforeModelCallEvent", True, "refused")],
    "tool": [("BeforeModelCallEvent", False, "passed"), ("BeforeToolCallEvent", True, "refused")],
}


def assert_reached_the_hold_before_the_fence(run, seen, call):
    """The hold was set at the first call of its kind, and the fence of that same event refused."""
    assert seen.held == ["BeforeModelCallEvent" if call == "model" else "BeforeToolCallEvent"]
    assert seen.fences == FENCES_OF[call]
    # No model call after the hold: the model-call variant was held before its first call, the tool-call
    # variant after the one call that chose the tool.
    assert run.calls == (0 if call == "model" else 1)


async def status_then_resume(state, seen):
    """A status and a resume request of the same process after the run ended."""
    before = effects(state, seen)
    status = await held.requested({"action": "get_prompt_run_status", "run_id": state.run_id})
    again = await held.requested(seen.resume_request)
    return SimpleNamespace(status=status, again=again, started_nothing=effects(state, seen) == before)


def assert_held_report(run, hold_lines):
    """The resume request ends with the held report of the resumed run, and the run has ended with it."""
    assert held.shape(run.resume) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("run_completed", None),
    ]
    terminal = run.resume[-1]
    assert terminal["status"] == "response_received" and terminal["worker_finished"] is True
    response = terminal["response"]
    assert response["action"] == "input_admission_held"
    head, heading, block = response["message"].partition(held.RECORD_HEADING)
    # The fixed held message with the sentence about earlier actions, then the runtime recovery record.
    assert head == held.HELD_TEXT
    assert heading and block.splitlines()[-1].startswith("Records: ")
    assert response["data"]["tools_used"] == []
    assert [line for line in run.lines if line.startswith("AMLAS_INPUT_HOLD")] == hold_lines
    # The restore is not reported as failed.
    assert [line.split(" ", 1)[0] for line in run.lines if line.startswith("normal_restore")] == [
        "normal_restore_completed"
    ]
    # The report is stored as the report of the resumed run, beside the first worker's report, and is what a
    # report request returns.
    assert type(run.record.get(RESUMED_POINTER)) is dict
    assert type(run.first_report) is dict and run.record["report_checkpoint_ref"] == run.first_report
    assert run.report_after == [
        {
            "event": "prompt_report",
            "status": "available",
            "run_id": run.state.run_id,
            "found": True,
            "report": terminal,
        }
    ]
    # The status says that the run has ended with the held report, a later resume of the same process answers
    # completed, and nothing was submitted again.
    assert run.after.status == [
        run_ended(run.state.run_id, run.record["sft"]["native_job_arn"], "input_admission_held")
    ]
    assert run.after.again == [{"event": "resume_state", "state": "completed", "run_id": run.state.run_id}]
    assert run.new_training == run.new_processing == 0
    assert run.after.started_nothing
    return terminal


def test_a_fence_refusal_after_a_hold_of_a_model_call_ends_the_run_with_the_held_report(
    monkeypatch, tmp_path, caplog
):
    """A callback sets the input hold before the fence of the first model call; the fence then refuses."""
    seen = hold_before_a_fence(monkeypatch, "model")
    run = taken_over(monkeypatch, tmp_path, caplog, fail_at=(), after=status_then_resume)
    assert_reached_the_hold_before_the_fence(run, seen, "model")
    # The hold was set before the fence refused and the run record still names this worker's invocation.
    # The callback of the test logs no hold line, and the fence logs none for a hold that was already set.
    assert_held_report(run, [])


def test_a_fence_refusal_after_a_hold_of_the_before_tool_check_ends_the_run_with_the_held_report(
    monkeypatch, tmp_path, caplog
):
    """The backend's before-tool check sets the hold and cancels the tool; the fence of that event refuses."""
    seen = hold_before_a_fence(monkeypatch, "tool")
    run = taken_over(monkeypatch, tmp_path, caplog, fail_at=(), after=status_then_resume)
    assert_reached_the_hold_before_the_fence(run, seen, "tool")
    assert_held_report(run, [SFT_CAPTURE_HOLD_LINE])


@pytest.mark.parametrize("call", ["model", "tool"])
def test_a_fence_refusal_after_a_hold_while_the_record_names_another_invocation_stores_no_report(
    monkeypatch, tmp_path, caplog, call
):
    """The same hold and fence refusal, while another worker's start write replaced this worker's invocation."""
    box = {}
    seen = hold_before_a_fence(
        monkeypatch, call, then=lambda: held.rewrite_record(box["state"], other_worker_started)
    )
    run = taken_over(
        monkeypatch, tmp_path, caplog, fail_at=(), prepare=lambda state, seen: box.update(state=state)
    )
    assert_reached_the_hold_before_the_fence(run, seen, call)
    # The run record names the other worker's invocation, so the held end refuses and nothing is stored.
    assert_failed_without_a_report(run)
    assert run.record["continuation"]["invocation_token"] == OTHER_TOKEN


@pytest.mark.parametrize("record", ["this", "another"])
def test_a_fence_refusal_after_a_hold_and_a_changed_research_binding_term_ends_as_the_record_says(
    monkeypatch, tmp_path, caplog, record
):
    """The hold is set before the fence of the first model call, the warm state closes with it, the fence refuses.

    The closed warm state is a term of the research binding qualification. The fence refuses on the hold term of
    its check first, and the research binding qualification also refuses on the hold first, so the changed term
    adds no refusal of its own. The run record decides the end: the held report while it names this worker's
    invocation, ``failed`` and no report when another worker's start replaced it.
    """
    box, premise = {}, {}

    def close_the_warm_state_with_the_hold():
        backend = box["state"].work.engines[-1].tool_backend
        with backend._warm_capture_lock:
            backend._warm_closed = "refused"
        premise.update(
            research_binding=backend._research_binding is not None, warm_closed=backend._warm_closed
        )
        if record == "another":
            held.rewrite_record(box["state"], other_worker_started)

    seen = hold_before_a_fence(monkeypatch, "model", then=close_the_warm_state_with_the_hold)
    run = taken_over(
        monkeypatch,
        tmp_path,
        caplog,
        fail_at=(),
        prepare=lambda state, seen: box.update(state=state),
        after=status_then_resume if record == "this" else None,
    )
    # The premise of the case: a bound research binding whose warm state closed at the hold.
    assert premise == {"research_binding": True, "warm_closed": "refused"}
    assert_reached_the_hold_before_the_fence(run, seen, "model")
    if record == "this":
        assert_held_report(run, [])
    else:
        assert_failed_without_a_report(run)
        assert run.record["continuation"]["invocation_token"] == OTHER_TOKEN


def test_a_worker_that_loses_the_start_write_stores_no_report(monkeypatch, tmp_path, caplog):
    """Another worker wins the single-use start write just before this worker's own start write."""
    begin = checkpoint.NormalRunContext.begin_completion_invocation
    box = {"lost": 0}

    def begin_after_another_start(self, token, **kwargs):
        held.rewrite_record(box["state"], other_worker_started)
        box["lost"] += 1
        return begin(self, token, **kwargs)

    monkeypatch.setattr(checkpoint.NormalRunContext, "begin_completion_invocation", begin_after_another_start)
    run = taken_over(
        monkeypatch, tmp_path, caplog, fail_at=(), prepare=lambda state, seen: box.update(state=state)
    )
    # This worker started nothing: it asks no model and writes neither the restore line of a started invocation
    # nor a report, and the run record still names the invocation of the other worker.
    assert box["lost"] == 1 and run.calls == 0
    assert_failed_without_a_report(run)
    assert run.record["continuation"]["invocation_token"] == OTHER_TOKEN
    assert not [line for line in run.lines if line.startswith("normal_restore_completed")]


def test_a_second_worker_that_is_refused_at_the_claim_stores_no_report(monkeypatch, tmp_path, caplog):
    """Another worker started the invocation and no report exists; a process without resume memory is asked."""
    ahead = later_clock(monkeypatch)
    ready = recovery_notice.check_recovery_notice_ready
    refused = []

    def refuse_once(agent, context):
        if not refused:
            refused.append(True)
            raise ValueError("declared refusal before the start write " + TOKEN)
        return ready(agent, context)

    monkeypatch.setattr(recovery_notice, "check_recovery_notice_ready", refuse_once)

    async def second_worker(state, seen):
        # Meanwhile another worker won the start write and has stored nothing; this process has no memory.
        held.rewrite_record(state, other_worker_started)
        runtime._RESUME_WORKERS.clear()
        ahead.seconds += runtime._RESUME_FAILED_COOLDOWN_SECONDS + 1
        before, kept = effects(state, seen)[:3], stored(state)
        events = await asyncio.wait_for(held.requested(seen.resume_request), WAIT)
        return SimpleNamespace(
            events=events,
            record=held.record_of(state),
            started_nothing=effects(state, seen)[:3] == before,
            wrote_nothing=stored(state) == kept,
            report=await held.requested(seen.report_request),
        )

    run = taken_over(monkeypatch, tmp_path, caplog, fail_at=(), after=second_worker)
    assert refused == [True]
    assert_failed_without_a_report(run)
    # The claim refuses the second worker: it asks no model, submits no job and writes nothing, also no report.
    assert held.shape(run.after.events) == [("resume_state", "restoring"), ("resume_state", "failed")]
    assert run.after.events[-1]["diagnostic"] == {
        "restore_stage": "snapshot_load",
        "exception_class": "ValueError",
    }
    assert RESUMED_POINTER not in run.after.record
    assert run.after.record["continuation"]["invocation_token"] == OTHER_TOKEN
    assert run.after.started_nothing and run.after.wrote_nothing
    assert run.after.report == run.report_before


# ------------------------------------------------------------------ a final report of the first worker is kept


def finished_then_resumed_late(
    monkeypatch, tmp_path, caplog, *, stop=None, after=None, first_failure=None, first_stop=None
):
    """One run that its first worker ends itself; then one resume request in a process without resume memory.

    The first worker waits for its fine-tuning job, receives the result, gives its final text and stores its
    final report: nothing is left to continue. The resume request then reaches a runtime process that keeps no
    resume record of the run, as a new process does. That process restores the run from the checkpoint saved at
    the job's submission and starts the continuation, whose first model call raises a plain error whose text
    holds ``TOKEN``. With ``stop``, a guardrail trace, that call is the replayed guardrail stop with that trace
    instead. ``after(state, seen)`` runs in the same event loop once the request has ended.

    With ``first_failure``, an error, the model call of the first worker that receives the result of the job
    raises it, so the first worker ends on the text that the backend writes for a failed call. With
    ``first_stop``, a guardrail trace, that call is the replayed guardrail stop with that trace.
    """
    seen = SimpleNamespace(
        armed=False, calls=0, state=None, after=None, first_failure=None, first_bedrock=None
    )
    scripted = cold.FullGraphModel.stream

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        if seen.armed:
            seen.calls += 1
            if seen.bedrock is None:
                raise RuntimeError("declared model failure " + TOKEN)
            self.calls += 1
            async for event in seen.bedrock.stream(messages, tool_specs, system_prompt, **kwargs):
                yield event
            return
        if seen.first_failure is not None:
            failure, seen.first_failure = seen.first_failure, None
            raise failure
        if seen.first_bedrock is not None:
            bedrock, seen.first_bedrock = seen.first_bedrock, None
            self.calls += 1
            async for event in bedrock.stream(messages, tool_specs, system_prompt, **kwargs):
                yield event
            return
        async for event in scripted(self, messages, tool_specs, system_prompt, **kwargs):
            yield event

    # The fixture keeps the model's stream as it is at setup, so the switch sits on the class before the setup.
    monkeypatch.setattr(cold.FullGraphModel, "stream", stream)

    async def no_sleep(delay):
        return None

    # A retried model call does not wait in a test.
    monkeypatch.setattr(tool_binding_backend, "_model_retry_sleep", no_sleep)

    async def scenario():
        state = seen.state = setup(monkeypatch, tmp_path, variant="fit-only")
        try:
            await original_precommit(state, monkeypatch)
            # The next model call of the first worker is the one that receives the result of the job.
            seen.first_failure = first_failure
            if first_stop is not None:
                seen.first_bedrock, _client = held.g.bound_model(
                    monkeypatch, trace=first_stop, trace_mode="enabled"
                )
            cloud_data(state, completed=True)  # installs the completed output of the fine-tuning job
            state.native.states[state.original.id] = "Completed"
            first = await asyncio.wait_for(state.reader, WAIT)
            seen.first = [event for event in first if event.get("event") != "heartbeat"][-1]
            seen.report_request = {"action": "get_prompt_report", "run_id": state.run_id}
            seen.resume_request = {"action": "resume_prompt_run", "run_id": state.run_id}
            seen.report_before = await held.requested(seen.report_request)
            seen.record_before = held.record_of(state)
            seen.first_report = seen.record_before.get("report_checkpoint_ref")
            seen.stored_before = stored(state)
            training, processing = len(state.native.calls), len(state.native.processing)
            seen.bedrock, seen.client = None, None
            if stop is not None:
                seen.bedrock, seen.client = held.g.bound_model(monkeypatch, trace=stop, trace_mode="enabled")
            # The process that finished the run remembers that; a new runtime process keeps no such record.
            runtime._RESUME_WORKERS.clear()
            caplog.clear()  # the lines read below are those of the resume request
            seen.armed = True
            with caplog.at_level(logging.WARNING):
                seen.resume = await asyncio.wait_for(held.requested(seen.resume_request), WAIT)
            seen.record = held.record_of(state)
            seen.stored_after = stored(state)
            seen.new_training = len(state.native.calls) - training
            seen.new_processing = len(state.native.processing) - processing
            seen.lines = [
                record.getMessage() for record in caplog.records if record.name.split(".", 1)[0] == "amlas"
            ]
            seen.hold_lines = [line for line in seen.lines if line.startswith("AMLAS_INPUT_HOLD")]
            seen.restore_lines = [
                line.split(" ", 1)[0] for line in seen.lines if line.startswith("normal_restore")
            ]
            seen.report_after = await held.requested(seen.report_request)
            seen.status_after = await held.requested(
                {"action": "get_prompt_run_status", "run_id": state.run_id}
            )
            if after is not None:
                seen.after = await after(state, seen)
        finally:
            await close(state)

    asyncio.run(scenario())
    return seen


async def later_requests_with_and_without_memory(state, seen):
    """A resume request of the same process, then a resume and a report request of a process without memory."""
    before, kept = effects(state, seen)[:3], stored(state)
    same = await held.requested(seen.resume_request)
    runtime._RESUME_WORKERS.clear()
    fresh = await asyncio.wait_for(held.requested(seen.resume_request), WAIT)
    return SimpleNamespace(
        same=same,
        fresh=fresh,
        report=await held.requested(seen.report_request),
        started_nothing=effects(state, seen)[:3] == before,
        wrote_nothing=stored(state) == kept,
    )


def test_a_failed_late_continuation_stores_nothing_over_the_final_report_of_the_first_worker(
    monkeypatch, tmp_path, caplog
):
    run = finished_then_resumed_late(
        monkeypatch, tmp_path, caplog, after=later_requests_with_and_without_memory
    )
    run_id = run.state.run_id
    # The first worker finished the run: its report is the agent's own final answer, and a report request
    # returns it.
    assert run.first["event"] == "run_completed" and run.first["status"] == "response_received"
    assert run.first["response"]["action"] == "tool_agent_turn"
    assert FIT_FINAL_TEXT in run.first["response"]["message"]
    available = [
        {
            "event": "prompt_report",
            "status": "available",
            "run_id": run_id,
            "found": True,
            "report": run.first,
        }
    ]
    assert run.report_before == available
    # The late continuation asked the model once, and that call failed. No report of the resumed run is stored
    # over the first worker's final report.
    assert run.calls == 1
    assert RESUMED_POINTER not in run.record, (
        "an end report was stored over the final report of the first worker"
    )
    # The request ends as a failed continuation ended before the runtime wrote a report for it.
    assert held.shape(run.resume) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("resume_state", "failed"),
    ]
    assert run.resume[-1] == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": FAILED_CONTINUATION,
    }
    assert all("response" not in event for event in run.resume)
    # No object was stored: both object stores hold what they held, and they held the first worker's report.
    (rows_before, objects_before), (rows_after, objects_after) = run.stored_before, run.stored_after
    assert objects_before and objects_after == objects_before
    # No pointer was written: the run's row differs only by the take-over that the restore recorded, and every
    # other row is as it was.
    row = "PROMPT_RUN#" + run_id
    assert {key: value for key, value in rows_after.items() if key != row} == {
        key: value for key, value in rows_before.items() if key != row
    }
    assert "continuation" not in run.record_before
    assert {key: value for key, value in run.record.items() if key != "continuation"} == run.record_before
    assert run.record["continuation"]["invocation_state"] == "invoking"
    # A report request still returns the first worker's final report, the same event in every key and value.
    assert run.report_after == available
    assert json.dumps(run.report_after, sort_keys=True) == json.dumps(run.report_before, sort_keys=True)
    # The status reads the stored facts. It names the first worker's report and the recorded start of the
    # take-over, and it neither says that the run has ended nor repeats the action of a report of the runtime.
    job_arn = run.record["sft"]["native_job_arn"]
    assert run.status_after == [job_ended(run_id, job_arn, "Completed", "continuation_invoking", "original")]
    assert not {"run_state", "ended_action", "message"} & set(run.status_after[0])
    # The request is logged as every failed continuation, and the text of the error is in no answer and no line.
    assert [line for line in run.lines if line.startswith("AMLAS_INPUT_HOLD")] == [CLOSING_HOLD_LINE]
    restore_lines = [line for line in run.lines if line.startswith("normal_restore")]
    assert [line.split(" ", 1)[0] for line in restore_lines] == [
        "normal_restore_completed",
        "normal_restore_unavailable",
    ]
    assert restore_lines[1] == FAILED_LINE + "ValueError"
    assert not [line for line in run.lines if line.startswith("PROMPT_REPORT_PERSISTENCE_FAILED")]
    assert TOKEN not in json.dumps(run.resume) + "\n".join(run.lines)
    # No fine-tuning job and no other job was submitted.
    assert run.new_training == run.new_processing == 0
    # Later requests change nothing. The same process repeats its failed answer. A process without resume
    # memory finds the started take-over and is refused. A report request returns the same report.
    assert run.after.same == [run.resume[-1]]
    assert held.shape(run.after.fresh) == [("resume_state", "restoring"), ("resume_state", "failed")]
    assert run.after.fresh[-1]["diagnostic"] == {
        "restore_stage": "snapshot_load",
        "exception_class": "ValueError",
    }
    assert run.after.report == available
    assert run.after.started_nothing and run.after.wrote_nothing


@pytest.mark.parametrize(
    ("trace", "hold_lines"),
    [(held.g.BLOCKED_TRACE, [held.g.HOLD_LINE]), (held.g.MASKED_TRACE, [])],
    ids=["held", "intervened"],
)
def test_a_late_continuation_that_a_guardrail_stops_stores_nothing_over_the_final_report_of_the_first_worker(
    monkeypatch, tmp_path, caplog, trace, hold_lines
):
    """A hold and a guardrail intervention are no final answer of the agent and take no place of one."""
    run = finished_then_resumed_late(monkeypatch, tmp_path, caplog, stop=trace)
    run_id = run.state.run_id
    available = [
        {
            "event": "prompt_report",
            "status": "available",
            "run_id": run_id,
            "found": True,
            "report": run.first,
        }
    ]
    assert run.first["response"]["action"] == "tool_agent_turn" and run.report_before == available
    # The late continuation asked the model once, and the guardrail stopped that call. With a trace that names a
    # blocked policy the call is held; with a trace that names none it ends as an intervention without a hold.
    assert run.calls == 1 and len(run.client.requests) == 1
    assert [line for line in run.lines if line.startswith("AMLAS_INPUT_HOLD")] == hold_lines
    assert RESUMED_POINTER not in run.record, "a report was stored over the final report of the first worker"
    # The request ends as a failed continuation, with the one final line of every failed continuation.
    assert held.shape(run.resume) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("resume_state", "failed"),
    ]
    assert run.resume[-1] == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": FAILED_CONTINUATION,
    }
    assert all("response" not in event for event in run.resume)
    restore_lines = [line for line in run.lines if line.startswith("normal_restore")]
    assert [line.split(" ", 1)[0] for line in restore_lines] == [
        "normal_restore_completed",
        "normal_restore_unavailable",
    ]
    assert restore_lines[1] == FAILED_LINE + "ValueError"
    # No object was stored and no pointer was written: the run's row differs only by the recorded take-over.
    (_rows_before, objects_before), (_rows_after, objects_after) = run.stored_before, run.stored_after
    assert objects_before and objects_after == objects_before
    assert {key: value for key, value in run.record.items() if key != "continuation"} == run.record_before
    assert run.record["continuation"]["invocation_state"] == "invoking"
    # A report request still returns the first worker's final report, and the status names it and no end.
    assert run.report_after == available
    job_arn = run.record["sft"]["native_job_arn"]
    assert run.status_after == [job_ended(run_id, job_arn, "Completed", "continuation_invoking", "original")]
    assert run.new_training == run.new_processing == 0


def drop_the_first_report(state, seen):
    """The run record as a first worker leaves it that was lost without a report: no first report pointer."""
    held.rewrite_record(state, lambda record: record.pop("report_checkpoint_ref"))


def test_the_error_end_is_stored_for_a_run_whose_first_worker_left_no_report(monkeypatch, tmp_path, caplog):
    async def status(state, seen):
        return await held.requested({"action": "get_prompt_run_status", "run_id": state.run_id})

    run = taken_over(monkeypatch, tmp_path, caplog, prepare=drop_the_first_report, after=status)
    run_id, job_name = run.state.run_id, run.state.original.id
    assert held.shape(run.resume) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("run_completed", None),
    ]
    terminal = run.resume[-1]
    assert terminal["status"] == "response_received" and terminal["worker_finished"] is True
    response = terminal["response"]
    assert response["action"] == "original_sft_ended" and response["data"] == end_data(job_name, "fit_v1")
    assert response["message"].partition(held.RECORD_HEADING)[0] == end_message(job_name)
    # The report of the error end is the run's only report, and a report request returns it.
    assert "report_checkpoint_ref" not in run.record and type(run.record.get(RESUMED_POINTER)) is dict
    assert run.report_after == [
        {"event": "prompt_report", "status": "available", "run_id": run_id, "found": True, "report": terminal}
    ]
    assert run.after == [run_ended(run_id, run.record["sft"]["native_job_arn"], "original_sft_ended")]
    assert run.calls == 1 and run.new_training == run.new_processing == 0


def test_the_error_end_is_stored_beside_a_first_report_that_is_a_hold(monkeypatch, tmp_path, caplog):
    run = taken_over(monkeypatch, tmp_path, caplog)
    # The first worker of this fixture ended held while its job ran. Its report is a hold and no final answer of
    # the agent, so the report of the error end is stored beside it as before.
    first = run.report_before[0]["report"]["response"]
    assert first["action"] == "input_admission_held" and FIT_FINAL_TEXT not in first["message"]
    assert_error_end(run)


OTHER_CONTENT = hashlib.sha256(b"declared other content").hexdigest()


def name_other_content(state, seen):
    """The first report pointer names another content hash, so the verified read refuses the stored report."""

    def change(record):
        record["report_checkpoint_ref"]["sha256"] = OTHER_CONTENT

    held.rewrite_record(state, change)


async def status_request(state, seen):
    return await held.requested({"action": "get_prompt_run_status", "run_id": state.run_id})


def stopped_take_over(monkeypatch, tmp_path, caplog, *, trace, change):
    """The stopped replacement of ``test_normal_resumed_run_held`` on a run record that ``change`` rewrote.

    ``change(state, None)`` runs right after the completed output of the fine-tuning job is installed, before
    that helper reads the report and the first report pointer and sends its one resume request. The first model
    call of the replacement is the replayed guardrail stop with ``trace``. The status is read once the request
    has ended.
    """
    install = held.cloud_data

    def install_and_change(state, completed=False):
        installed = install(state, completed=completed)
        change(state, None)
        return installed

    monkeypatch.setattr(held, "cloud_data", install_and_change)
    return held.stopped_replacement(monkeypatch, tmp_path, caplog, trace=trace, after=status_request)


def assert_stop_stored(run, action, hold_lines):
    """The resume request ends with the report of the guardrail stop, stored as the report of the resumed run."""
    run_id = run.state.run_id
    # The replacement asked the model once and the guardrail stopped that call.
    assert run.calls == 1 and len(run.client.requests) == 1
    assert run.hold_lines == hold_lines
    assert type(run.record.get(RESUMED_POINTER)) is dict, "the report of the guardrail stop was not stored"
    assert held.shape(run.resume) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("run_completed", None),
    ]
    terminal = run.resume[-1]
    assert terminal["status"] == "response_received" and terminal["worker_finished"] is True
    assert terminal["response"]["action"] == action
    # The restore is not reported as failed.
    assert run.restore_lines == ["normal_restore_completed"]
    # The first report pointer is as it was before the request, and a report request returns the stored report.
    assert run.record.get("report_checkpoint_ref") == run.first_report
    assert run.report_after == [
        {"event": "prompt_report", "status": "available", "run_id": run_id, "found": True, "report": terminal}
    ]
    # The status says that the run has ended and repeats the action of the stored report.
    assert run.after == [run_ended(run_id, run.record["sft"]["native_job_arn"], action)]
    assert run.new_training == run.new_processing == 0
    return terminal


GUARDRAIL_STOPS = pytest.mark.parametrize(
    ("trace", "action", "hold_lines"),
    [
        (held.g.BLOCKED_TRACE, "input_admission_held", [held.g.HOLD_LINE]),
        (held.g.MASKED_TRACE, "guardrail_intervened", []),
    ],
    ids=["held", "intervened"],
)


@GUARDRAIL_STOPS
def test_a_guardrail_stop_of_the_take_over_is_stored_beside_a_first_report_that_cannot_be_verified(
    monkeypatch, tmp_path, caplog, trace, action, hold_lines
):
    """A hold is withheld only for a final report that the read returned; in doubt it is stored as before."""
    run = stopped_take_over(monkeypatch, tmp_path, caplog, trace=trace, change=name_other_content)
    # The run's row names a first report, and the verified read of the report request refuses it.
    assert type(run.first_report) is dict and run.first_report["sha256"] == OTHER_CONTENT
    assert run.report_before == [
        {"event": "prompt_report", "status": "unavailable", "run_id": run.state.run_id, "found": False}
    ]
    assert_stop_stored(run, action, hold_lines)


@GUARDRAIL_STOPS
def test_a_guardrail_stop_of_the_take_over_is_stored_for_a_run_whose_first_worker_left_no_report(
    monkeypatch, tmp_path, caplog, trace, action, hold_lines
):
    """A first worker that was lost leaves no report: the stop of the take-over is then the run's only report."""
    run = stopped_take_over(monkeypatch, tmp_path, caplog, trace=trace, change=drop_the_first_report)
    # The run's row names no first report, before the request and after it, and a report request found none.
    assert run.first_report is None and "report_checkpoint_ref" not in run.record
    assert run.report_before == [
        {"event": "prompt_report", "status": "unavailable", "run_id": run.state.run_id, "found": False}
    ]
    assert_stop_stored(run, action, hold_lines)


def test_the_error_end_is_not_stored_beside_a_first_report_that_cannot_be_verified(
    monkeypatch, tmp_path, caplog
):
    """The error end is new in the product, so in doubt it stores nothing: it can then hide no stored report."""
    run = taken_over(monkeypatch, tmp_path, caplog, prepare=name_other_content, after=status_request)
    run_id = run.state.run_id
    # The take-over asked the model once, and that call failed. No report of the resumed run is stored.
    assert run.calls == 1
    assert RESUMED_POINTER not in run.record
    assert held.shape(run.resume) == [
        ("resume_state", "restoring"),
        ("run_started", None),
        ("resume_state", "failed"),
    ]
    assert run.resume[-1] == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": FAILED_CONTINUATION,
    }
    assert all("response" not in event for event in run.resume)
    # The run's row differs from the row before the request only by the other content hash that the test wrote
    # and by the take-over that the restore recorded.
    changed = copy.deepcopy(run.record_before)
    changed["report_checkpoint_ref"]["sha256"] = OTHER_CONTENT
    assert {key: value for key, value in run.record.items() if key != "continuation"} == changed
    assert run.record["continuation"]["invocation_state"] == "invoking"
    # The request is logged as every failed continuation, and the text of the error is in no answer and no line.
    assert [line for line in run.lines if line.startswith("AMLAS_INPUT_HOLD")] == [CLOSING_HOLD_LINE]
    restore_lines = [line for line in run.lines if line.startswith("normal_restore")]
    assert [line.split(" ", 1)[0] for line in restore_lines] == [
        "normal_restore_completed",
        "normal_restore_unavailable",
    ]
    assert restore_lines[1] == FAILED_LINE + "ValueError"
    assert TOKEN not in json.dumps(run.resume) + "\n".join(run.lines)
    # The report that the row names stays unreadable, for the report request and for the status alike.
    assert run.report_after == [
        {"event": "prompt_report", "status": "unavailable", "run_id": run_id, "found": False}
    ]
    assert run.after == [unavailable(run_id)]
    assert run.new_training == run.new_processing == 0


# ------------------------------------------------------------------ a first report that is no answer of the agent

# The texts of the product are written out here by hand, so a changed text fails the cases below.
ERROR_PREFIX = "⚠️ Tool-agent error: "
CREDENTIAL_PREFIX = "🔐 **AWS credentials for `"
WAITING_TEXT = "Waiting for original native operations to complete."
CLOSED_TEXT = "The original model continuation is closed."
PENDING_TEXT = "The original model acquisition is still pending."
UNKNOWN_CASE_TEXT = "The original native CASE outcome remains UNKNOWN."
TOOL_LINE = "🔧 used: declared_tool\n\n"
# The text of the error that the model call of the first worker raises in these cases.
FIRST_FAILURE = "declared failure of the first worker's model call"
# What each stop of the take-over's model call gives: its trace, the response action and the hold lines.
STOP_OF = {
    "held": (held.g.BLOCKED_TRACE, "input_admission_held", [held.g.HOLD_LINE]),
    "intervened": (held.g.MASKED_TRACE, "guardrail_intervened", []),
}
LATE_ENDS = pytest.mark.parametrize("end", ["error", "held", "intervened"])


def available_report(run_id, report):
    return [
        {"event": "prompt_report", "status": "available", "run_id": run_id, "found": True, "report": report}
    ]


def assert_end_stored(run, end, status):
    """The end of the continuation is stored as the report of the resumed run; returns its final event.

    For an error it is the report that the runtime writes itself, for a guardrail stop the held report or the
    intervention. ``status`` is the status answer after the request: it says that the run has ended and
    repeats the action of the stored report.
    """
    assert type(run.record.get(RESUMED_POINTER)) is dict, (
        "nothing was stored for the end of the continuation: the first worker's text stays the run's report"
    )
    if end == "error":
        terminal, action = assert_error_end(run), "original_sft_ended"
        # The continuation asked the model once, and the failed call was not repeated.
        assert run.calls == 1
    else:
        _trace, action, hold_lines = STOP_OF[end]
        terminal = assert_stop_stored(run, action, hold_lines)
    assert status == [run_ended(run.state.run_id, run.record["sft"]["native_job_arn"], action)]
    return terminal


def assert_first_report_kept_beside_the_new_one(run):
    """The first worker's report stays stored under its own pointer, and one object was added: the new report."""
    (_rows_before, objects_before), (_rows_after, objects_after) = run.stored_before, run.stored_after
    assert objects_before and all(objects_after.get(key) == digest for key, digest in objects_before.items())
    assert len(set(objects_after) - set(objects_before)) == 1


@LATE_ENDS
def test_an_end_of_a_late_continuation_is_stored_beside_the_error_text_of_the_first_worker(
    monkeypatch, tmp_path, caplog, end
):
    """A first worker whose own model call failed stored the text of that failure, which is no answer of the agent."""
    run = finished_then_resumed_late(
        monkeypatch,
        tmp_path,
        caplog,
        first_failure=RuntimeError(FIRST_FAILURE),
        stop=STOP_OF[end][0] if end in STOP_OF else None,
        after=status_request,
    )
    run_id = run.state.run_id
    # The model call that received the result of the job failed in the first worker. Its report holds the text of
    # that error behind the fixed prefix, with the action of an ordinary turn and without a tool.
    first = run.first["response"]
    assert run.first["event"] == "run_completed" and run.first["status"] == "response_received"
    assert first["action"] == "tool_agent_turn" and first["message"] == ERROR_PREFIX + FIRST_FAILURE
    assert first["data"]["tools_used"] == [] and FIT_FINAL_TEXT not in first["message"]
    assert run.report_before == available_report(run_id, run.first)
    # The end of the late continuation is stored, and its report says the truth: no final report of the agent
    # was stored for this run.
    terminal = assert_end_stored(run, end, run.after)
    assert_first_report_kept_beside_the_new_one(run)
    assert run.report_after == available_report(run_id, terminal)


def test_the_error_end_is_stored_beside_the_credential_text_of_the_first_worker(
    monkeypatch, tmp_path, caplog
):
    """The failed call reads as a credential failure: the first report is the fixed message for that."""
    run = finished_then_resumed_late(
        monkeypatch,
        tmp_path,
        caplog,
        first_failure=RuntimeError("ExpiredTokenException: " + FIRST_FAILURE),
        after=status_request,
    )
    first = run.first["response"]
    assert first["action"] == "tool_agent_turn" and first["data"]["tools_used"] == []
    assert first["message"].startswith(CREDENTIAL_PREFIX)
    # The message names the class of the error on its last line and never holds the text of the error.
    assert first["message"].splitlines()[-1].startswith("_(Underlying error: ")
    assert FIRST_FAILURE not in first["message"]
    assert run.report_before == available_report(run.state.run_id, run.first)
    assert_end_stored(run, "error", run.after)
    assert_first_report_kept_beside_the_new_one(run)


def waiting_response(message, tools=(), **more):
    """The response of a report that holds the waiting text of a paused turn, written out by hand."""
    return {
        "message": message,
        "action": "tool_agent_turn",
        "data": {"tools_used": list(tools), "pending_confirmation": [], "tool_summary": "", **more},
        "suggestions": [],
    }


WAITING_RESPONSES = {
    # A wait that closed without a result leaves the waiting text, with the closed word of the wait in its data.
    "closed_wait": waiting_response(WAITING_TEXT, warm_model_continuation={"disposition": "terminal_failed"}),
    # A turn that paused after a tool shows the tool line above the waiting text and carries no word of a wait.
    "after_a_tool": waiting_response(TOOL_LINE + WAITING_TEXT, tools=["declared_tool"]),
}


def store_as_the_first_report(response):
    """Replace the first report of the run with ``response``, stored through the runtime's own retention.

    The first worker of the fixture ended held. Its report pointer is single assignment, so the pointer is
    dropped from the run record as another writer would change it, and the runtime then stores ``response``
    under it.
    """

    def change(state, seen):
        record = held.record_of(state)
        held.rewrite_record(state, lambda row: row.pop("report_checkpoint_ref"))
        runtime._retain_prompt_report(
            state.run_id,
            runtime._resume_envelope(state.run_id),
            copy.deepcopy(response),
            record["session_sha256"],
        )
        if seen is not None:
            # The comparisons of the error end start from the run record as it stands now.
            seen.record_before = held.record_of(state)
            seen.first_report = seen.record_before["report_checkpoint_ref"]

    return change


@pytest.mark.parametrize(
    ("end", "form"),
    [("error", "closed_wait"), ("held", "after_a_tool"), ("intervened", "closed_wait")],
    ids=["error", "held", "intervened"],
)
def test_an_end_of_the_take_over_is_stored_beside_the_waiting_text_of_the_first_worker(
    monkeypatch, tmp_path, caplog, end, form
):
    """A first report that holds the waiting text of a paused turn is no answer of the agent either."""
    response = WAITING_RESPONSES[form]
    change = store_as_the_first_report(response)
    if end == "error":
        run = taken_over(monkeypatch, tmp_path, caplog, prepare=change, after=status_request)
    else:
        run = stopped_take_over(monkeypatch, tmp_path, caplog, trace=STOP_OF[end][0], change=change)
        # A report request before the resume returned the waiting text.
        assert run.report_before[0]["status"] == "available"
        assert run.report_before[0]["report"]["response"] == response
    assert type(run.first_report) is dict
    assert_end_stored(run, end, run.after)


# Three more texts that the backend writes in the place of an answer, each as the response of a stored report.
FIXED_TEXT_RESPONSES = {
    # A further message to a backend whose original continuation has closed.
    "closed_continuation": waiting_response(CLOSED_TEXT),
    # A further message to a backend whose model acquisition is still pending.
    "pending_acquisition": waiting_response(PENDING_TEXT),
    # A wait for an evaluation case that closed after its observations kept failing.
    "unknown_case": waiting_response(
        UNKNOWN_CASE_TEXT, warm_model_continuation={"disposition": "submission_unresolved"}
    ),
}


@LATE_ENDS
@pytest.mark.parametrize("form", sorted(FIXED_TEXT_RESPONSES))
def test_an_end_of_the_take_over_is_stored_beside_a_fixed_text_of_the_first_worker(
    monkeypatch, tmp_path, caplog, form, end
):
    """A first report that holds a fixed text of a closed, pending or unknown original is no answer of the agent."""
    response = FIXED_TEXT_RESPONSES[form]
    change = store_as_the_first_report(response)
    if end == "error":
        run = taken_over(monkeypatch, tmp_path, caplog, prepare=change, after=status_request)
    else:
        run = stopped_take_over(monkeypatch, tmp_path, caplog, trace=STOP_OF[end][0], change=change)
        # A report request before the resume returned the text.
        assert run.report_before[0]["status"] == "available"
        assert run.report_before[0]["report"]["response"] == response
    assert type(run.first_report) is dict
    assert_end_stored(run, end, run.after)


@pytest.mark.parametrize("end", ["error", "held"])
def test_an_end_of_a_late_continuation_is_stored_beside_a_first_report_that_is_an_intervention(
    monkeypatch, tmp_path, caplog, end
):
    """Control: a guardrail intervention on the first worker's last call is no final answer and keeps nothing."""
    run = finished_then_resumed_late(
        monkeypatch,
        tmp_path,
        caplog,
        first_stop=held.g.MASKED_TRACE,
        stop=STOP_OF[end][0] if end in STOP_OF else None,
        after=status_request,
    )
    assert run.first["response"]["action"] == "guardrail_intervened"
    assert run.report_before == available_report(run.state.run_id, run.first)
    assert_end_stored(run, end, run.after)
    assert_first_report_kept_beside_the_new_one(run)


# ------------------------------------------------------------------ the engine alone, declared seams


def declared_failure(monkeypatch, *, admission=None, before_model=None):
    """The declared continuation of ``test_normal_resumed_run_held`` with the facts of a completed original."""
    run = held.declared_continuation(monkeypatch, admission=admission, before_model=before_model)
    run.backend._normal_original_result = copy.deepcopy(ORIGINAL)
    run.context = run.engine._normal_completion[0]
    return run


def refuse_qualifications(run, *, times=1, after=0, error=None):
    """Let ``after`` qualifications of the declared context pass, then make ``times`` of them fail."""
    qualify = run.context.qualify_completion
    left = {"skip": after, "fail": times}

    def qualified(*args, **kwargs):
        if left["skip"] > 0:
            left["skip"] -= 1
        elif left["fail"] > 0:
            left["fail"] -= 1
            raise error() if error is not None else ValueError("declared refusal of the qualification")
        return qualify(*args, **kwargs)

    run.context.qualify_completion = qualified


def responder(calls):
    def respond(original):
        calls.append("respond")
        assert original == ORIGINAL
        original["changed by the builder"] = (
            True  # the builder gets a copy: the engine's facts stay as they are
        )
        return ChatResponse(message="declared end", action="original_sft_ended", data={"declared": True})

    return respond


def fail_the_answer(backend, calls):
    calls.append("failure")
    raise RuntimeError("declared failure without a hold " + TOKEN)


def failed_continuation(monkeypatch):
    """A declared continuation whose one invocation failed without a hold after the model answered."""
    run = declared_failure(monkeypatch, admission=fail_the_answer)
    with pytest.raises(ValueError, match=held.CLOSED_ERROR):
        run.engine.continue_normal_completion()
    assert run.calls[-1] == "failure"
    return run


def test_the_error_end_runs_qualification_then_response_then_record_then_qualification(monkeypatch):
    run = failed_continuation(monkeypatch)
    mark = len(run.calls)
    response = run.engine.end_started_normal_completion(responder(run.calls))
    assert run.calls[mark:] == ["qualify", "respond", "record", "qualify"]
    head, heading, block = response.message.partition(held.RECORD_HEADING)
    assert head == "declared end" and heading and block.splitlines()[-1].startswith("Records: ")
    assert response.action == "original_sft_ended" and response.data == {"declared": True}
    assert run.backend._normal_original_result == ORIGINAL, "the builder changed only its own copy"
    assert len(run.model.system_prompts) == 1, "nothing was invoked again"
    # A returned end spends the facts of the failed invocation: a second request builds nothing.
    with pytest.raises(ValueError, match="no started invocation"):
        run.engine.end_started_normal_completion(responder(run.calls))
    assert run.calls[mark:] == ["qualify", "respond", "record", "qualify"]


def test_a_refused_error_end_can_be_asked_again(monkeypatch):
    run = failed_continuation(monkeypatch)
    refuse_qualifications(run)
    mark = len(run.calls)
    with pytest.raises(ValueError, match="declared refusal of the qualification"):
        run.engine.end_started_normal_completion(responder(run.calls))
    assert run.calls[mark:] == [], "a refused first qualification builds nothing"
    response = run.engine.end_started_normal_completion(responder(run.calls))
    assert run.calls[mark:] == ["qualify", "respond", "record", "qualify"]
    assert response.message.startswith("declared end")


def test_a_fence_refusal_that_no_hold_preceded_takes_the_error_end(monkeypatch):
    """A fence of the continuation refuses the model call because one qualification fails; no hold was set."""
    box = {}

    def refuse_the_fence(agent, backend, calls):
        refuse_qualifications(box["run"])

    run = box["run"] = declared_failure(monkeypatch, before_model=refuse_the_fence)
    with pytest.raises(ValueError, match=held.CLOSED_ERROR):
        run.engine.continue_normal_completion()
    assert run.model.system_prompts == [], "the fence refused before the model was asked"
    mark = len(run.calls)
    response = run.engine.end_started_normal_completion(responder(run.calls))
    assert run.calls[mark:] == ["qualify", "respond", "record", "qualify"]
    assert response.message.startswith("declared end") and run.model.system_prompts == []


def interrupt_the_answer(backend, calls):
    calls.append("interrupt")
    raise held.WorkerInterrupt("declared interrupt of the worker")


def hold_and_refuse_the_held_end(run):
    def admission(backend, calls):
        refuse_qualifications(run["run"])
        held.hold_the_answer(backend, calls)

    return admission


def no_error_end_cases():
    """(case id, how the continuation is built, what it raises or None) for every end that takes no error end."""
    return [
        ("never_invoked", {}, "skip"),
        ("returned_its_response", {}, None),
        ("held_end", {"admission": held.hold_the_answer}, None),
        ("failed_held_end", {"admission": "hold_and_refuse_the_held_end"}, ValueError),
        ("hold_seen_after_the_return", {"admission": held.hold_without_failing}, ValueError),
        ("fence_refusal_after_a_hold", {"before_model": held.hold_without_refusing}, None),
        ("interrupt", {"admission": interrupt_the_answer}, held.WorkerInterrupt),
        ("refused_before_the_start", {"start": "refused"}, ValueError),
    ]


@pytest.mark.parametrize(
    ("build", "raised"),
    [case[1:] for case in no_error_end_cases()],
    ids=[case[0] for case in no_error_end_cases()],
)
def test_an_end_that_is_no_error_end_leaves_nothing_to_take(monkeypatch, build, raised):
    """A hold, a failed held end, an interrupt, a refusal before the start and a returned response take no error end."""
    box = {}
    build = dict(build)
    if build.get("admission") == "hold_and_refuse_the_held_end":
        build["admission"] = hold_and_refuse_the_held_end(box)
    start = build.pop("start", None)
    run = box["run"] = declared_failure(monkeypatch, **build)
    if start == "refused":
        # The start write is refused: the continuation of the declared row already has an owner.
        run.context.row["state"] = "invoking"
    if raised is None:
        run.engine.continue_normal_completion()
    elif raised != "skip":
        with pytest.raises(raised):
            run.engine.continue_normal_completion()
    mark = len(run.calls)
    with pytest.raises(ValueError, match="no started invocation"):
        run.engine.end_started_normal_completion(responder(run.calls))
    assert run.calls[mark:] == [], "nothing was qualified and no response was built"


def replaced_backend(run):
    run.engine.tool_backend = copy.copy(run.engine.tool_backend)


def replaced_agent(run):
    run.engine._normal_agent = SimpleNamespace(system_prompt=run.agent.system_prompt)


def replaced_claim(run):
    run.engine._normal_completion = (*run.engine._normal_completion,)


def replaced_snapshot(run):
    run.engine._normal_completion_snapshot = run.engine._normal_completion_snapshot + " "


def changed_prompt(run):
    run.agent.system_prompt = run.agent.system_prompt + " Changed after the notice."


def refused_second_qualification(run):
    refuse_qualifications(run, after=1)


@pytest.mark.parametrize(
    ("change", "built"),
    [
        (replaced_backend, []),
        (replaced_agent, []),
        (replaced_claim, []),
        (replaced_snapshot, []),
        (changed_prompt, []),
        (refuse_qualifications, []),
        (refused_second_qualification, ["qualify", "respond", "record"]),
    ],
    ids=["backend", "agent", "claim", "snapshot", "prompt", "first_qualification", "second_qualification"],
)
def test_each_check_of_the_error_end_refuses(monkeypatch, change, built):
    run = failed_continuation(monkeypatch)
    change(run)
    mark = len(run.calls)
    with pytest.raises(ValueError):
        run.engine.end_started_normal_completion(responder(run.calls))
    # A refusal before the response builds nothing; a refusal of the second qualification returns nothing.
    assert run.calls[mark:] == built
    assert len(run.model.system_prompts) == 1


def test_the_error_end_returns_only_a_typed_response(monkeypatch):
    run = failed_continuation(monkeypatch)
    with pytest.raises(TypeError):
        run.engine.end_started_normal_completion(lambda original: {"message": "declared end"})


def test_a_later_call_that_starts_no_invocation_leaves_nothing_to_take(monkeypatch):
    """The kept facts are those of the call that just ended: a second call on the same engine drops them."""
    run = failed_continuation(monkeypatch)
    mark = len(run.calls)
    # The first call left its hold, so the second call is refused by its first check, before any start write.
    with pytest.raises(ValueError, match=held.NORMAL_PATH_REFUSAL):
        run.engine.continue_normal_completion()
    assert len(run.model.system_prompts) == 1, "the second call invoked nothing"
    with pytest.raises(ValueError, match="no started invocation"):
        run.engine.end_started_normal_completion(responder(run.calls))
    assert "respond" not in run.calls[mark:] and "record" not in run.calls[mark:]


def test_the_fence_stores_its_reading_of_the_hold_under_the_input_lock():
    """When two fences refuse at once, the reading of the one that took the lock first is kept."""
    source = textwrap.dedent(inspect.getsource(ChatEngine.continue_normal_completion))
    fence = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "fence"
    )
    locked = [
        node
        for node in ast.walk(fence)
        if isinstance(node, ast.With) and ast.unparse(node.items[0].context_expr) == "backend._input_lock"
    ]
    stored = [
        node
        for node in ast.walk(fence)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "notice_state.setdefault"
    ]
    assert len(locked) == 1 and len(stored) == 1
    assert ast.literal_eval(stored[0].args[0]) == "fence_hold"
    assert any(node is stored[0] for node in ast.walk(locked[0])), "stored after the lock was released"


# ------------------------------------------------------------------ the report alone


class DeclaredEngine:
    """An engine that answers the request for its error end from a list: a result to respond to, or an error."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.asked = 0

    def end_started_normal_completion(self, respond):
        self.asked += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return respond(outcome)


def test_the_report_is_built_from_closed_facts_alone():
    engine = DeclaredEngine(copy.deepcopy(ORIGINAL))
    response = runtime._continuation_error_end(engine, dict(FAILED_CONTINUATION))
    assert type(response) is ChatResponse and engine.asked == 1
    assert response.message == end_message("declared-original-job")
    assert response.action == "original_sft_ended" and response.suggestions == []
    assert response.data == end_data("declared-original-job", "full_v1")
    # A recipe outside the two known ones is not copied.
    other = runtime._continuation_error_end(
        DeclaredEngine({**ORIGINAL, "recipe_id": "declared " + TOKEN, "full_training_complete": True}),
        {"restore_stage": "continuation", "exception_class": "Exception"},
    )
    assert (
        other.data["original_sft"]["recipe_id"] is None
        and TOKEN not in json.dumps(other.data) + other.message
    )
    assert other.data["diagnostic"] == {"restore_stage": "continuation", "exception_class": "Exception"}


@pytest.mark.parametrize(
    "original",
    [
        {**ORIGINAL, "job_name": "declared job " + TOKEN},
        {**ORIGINAL, "job_name": ""},
        {**ORIGINAL, "job_name": 7},
        {**ORIGINAL, "job_name": "-" + ORIGINAL["job_name"]},
        {**ORIGINAL, "job_name": "j" * 64},
        {**ORIGINAL, "job_name": "declared-j\u00f6b"},
        {**ORIGINAL, "trained": False},
        {**ORIGINAL, "full_training_complete": False},
        None,
    ],
    ids=[
        "text",
        "empty",
        "number",
        "leading_hyphen",
        "too_long",
        "other_alphabet",
        "untrained",
        "incomplete",
        "absent",
    ],
)
def test_no_report_without_the_facts_of_a_completed_job(original):
    # The builder refuses with its own error, whatever is wrong with the facts.
    with pytest.raises(ValueError, match="original SFT completion facts unavailable"):
        runtime._continuation_error_response(original, dict(FAILED_CONTINUATION))
    engine = DeclaredEngine(original)
    assert runtime._continuation_error_end(engine, dict(FAILED_CONTINUATION)) is None
    assert engine.asked == 1


def test_the_longest_plain_job_name_is_reported():
    name = "j" + "-0" * 31
    assert len(name) == 63
    response = runtime._continuation_error_response({**ORIGINAL, "job_name": name}, dict(FAILED_CONTINUATION))
    assert response.data["original_sft"]["job_name"] == name and response.message == end_message(name)


@pytest.mark.parametrize(
    "diagnostic",
    [
        {"restore_stage": "snapshot_load", "exception_class": "ValueError"},
        {"restore_stage": "continuation", "exception_class": "declared " + TOKEN},
        {"restore_stage": "continuation"},
        {"restore_stage": "continuation", "exception_class": "ValueError", "detail": TOKEN},
        None,
    ],
    ids=["other_stage", "open_class", "missing_class", "extra_key", "absent"],
)
def test_no_report_for_a_diagnostic_outside_the_closed_values(diagnostic):
    engine = DeclaredEngine(copy.deepcopy(ORIGINAL))
    assert runtime._continuation_error_end(engine, diagnostic) is None
    assert engine.asked == 0


def test_an_engine_without_an_error_end_gives_no_report_and_is_never_asked(monkeypatch):
    def asked(error):
        raise AssertionError("an engine without an error end was asked for one")

    # Every refusal of an engine is classified before the answer; without an end there is no refusal to classify.
    monkeypatch.setattr(runtime, "_restore_error_is_transient", asked)
    assert runtime._continuation_error_end(None, dict(FAILED_CONTINUATION)) is None
    assert runtime._continuation_error_end(SimpleNamespace(), dict(FAILED_CONTINUATION)) is None
    assert (
        runtime._continuation_error_end(
            SimpleNamespace(end_started_normal_completion="declared"), dict(FAILED_CONTINUATION)
        )
        is None
    )


@pytest.mark.parametrize(
    ("outcomes", "asked", "paused", "reported"),
    [
        (("refusal", "facts"), 1, 0, False),
        (("transient", "facts"), 2, 1, True),
        (("transient", "transient", "facts"), 3, 2, True),
        (("transient", "transient", "transient", "facts"), 3, 2, False),
    ],
    ids=["refusal", "one_transient", "two_transient", "three_transient"],
)
def test_a_refused_end_is_asked_again_only_for_a_transient_error_and_at_most_three_times(
    monkeypatch, outcomes, asked, paused, reported
):
    pauses = []
    monkeypatch.setattr(runtime, "_restore_pause", pauses.append)
    made = {
        "refusal": lambda: ValueError("declared refusal " + TOKEN),
        "transient": lambda: EndpointConnectionError(endpoint_url=ENDPOINT),
        "facts": lambda: copy.deepcopy(ORIGINAL),
    }
    engine = DeclaredEngine(*(made[kind]() for kind in outcomes))
    response = runtime._continuation_error_end(engine, dict(FAILED_CONTINUATION))
    assert (response is not None) is reported
    assert engine.asked == asked and len(pauses) == paused


def resume_body(monkeypatch, sdk_context, ended, returned=None):
    """The resume body over declared seams: the restore passes, the continuation fails, the engine gives ``ended``.

    ``ended`` is the original result that the engine hands to the response builder, or the error with which the
    engine refuses the end. With ``returned``, the continuation returns that response instead of failing. Returns
    the run id, how often the engine was asked for its end, and the body's answer.
    """
    run_id = "2" * 32
    sdk_context.set_request_context(
        "declared-error-end-request", "declared-error-end-sdk-transport-session-0123456789"
    )
    policy, task, asked = object(), {"component": "declared input"}, []

    class DeclaredContext:
        def has_task_checkpoint(self, *, policy):
            return True

        def load_qualified_task(self, *, policy):
            return task, (), None, None

    context = DeclaredContext()

    @contextmanager
    def declared_scope(value):
        assert value is context
        yield

    class FailingEngine:
        def __init__(self, *, approval_policy, normal_restore):
            self.tool_backend = SimpleNamespace(_normal_original_result=copy.deepcopy(ORIGINAL))

        def claim_normal_completion(self, value, checkpoint_task):
            return object()

        def continue_normal_completion(self):
            if returned is not None:
                return returned
            raise ValueError("declared failure of the continuation " + TOKEN)

        def end_started_normal_completion(self, respond):
            asked.append(True)
            if isinstance(ended, BaseException):
                raise ended
            return respond(copy.deepcopy(ended))

    monkeypatch.setattr(runtime, "_runtime_prompt_policy", lambda: policy)
    monkeypatch.setattr(
        checkpoint, "prepare_normal_run", lambda value, session_hash, *, transport_session_id: context
    )
    monkeypatch.setattr(checkpoint, "activate_normal_run", declared_scope)
    monkeypatch.setattr(chat_engine, "ChatEngine", FailingEngine)
    answer = runtime._resume_normal_prompt_body({"action": "resume_prompt_run", "run_id": run_id})
    return run_id, asked, answer


def test_the_resume_body_returns_the_error_end_of_its_engine_after_the_one_final_line(
    monkeypatch, caplog, managed_report_context
):
    caplog.set_level(logging.WARNING, logger="amlas.app")
    _run_id, asked, answer = resume_body(monkeypatch, managed_report_context, ORIGINAL)
    assert asked == [True] and type(answer) is ChatResponse
    assert answer.message == end_message("declared-original-job")
    assert answer.action == "original_sft_ended"
    assert answer.data == end_data("declared-original-job", "full_v1")
    # The failed continuation is logged as before: one final line with the stage and the class, no error text.
    assert [record.getMessage() for record in caplog.records if record.name == "amlas.app"] == [
        FAILED_LINE + "ValueError"
    ]
    assert TOKEN not in caplog.text + answer.message + json.dumps(answer.data)


def test_the_resume_body_keeps_the_failed_answer_when_its_engine_refuses_the_end(
    monkeypatch, caplog, managed_report_context
):
    caplog.set_level(logging.WARNING, logger="amlas.app")
    refusal = ValueError("declared refusal of the end " + TOKEN)
    run_id, asked, answer = resume_body(monkeypatch, managed_report_context, refusal)
    assert asked == [True]
    assert answer == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": FAILED_CONTINUATION,
    }
    assert [record.getMessage() for record in caplog.records if record.name == "amlas.app"] == [
        FAILED_LINE + "ValueError"
    ]


def test_the_resume_body_keeps_the_failed_answer_when_a_final_report_of_the_first_worker_is_kept(
    monkeypatch, caplog, managed_report_context
):
    caplog.set_level(logging.WARNING, logger="amlas.app")
    read = []

    def kept(run_id, session_hash):
        read.append((run_id, session_hash))
        return True

    monkeypatch.setattr(runtime, "_original_final_report_kept", kept)
    run_id, asked, answer = resume_body(monkeypatch, managed_report_context, ORIGINAL)
    assert answer == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": FAILED_CONTINUATION,
    }
    # The engine gave its end first. The stored report was then read once, for this run and its session.
    session_hash = hashlib.sha256(b"declared-error-end-sdk-transport-session-0123456789").hexdigest()
    assert asked == [True] and read == [(run_id, session_hash)]
    assert [record.getMessage() for record in caplog.records if record.name == "amlas.app"] == [
        FAILED_LINE + "ValueError"
    ]


def test_the_resume_body_reads_no_stored_report_when_its_engine_refuses_the_end(
    monkeypatch, managed_report_context
):
    def never(run_id, session_hash):
        raise AssertionError("the stored report was read although the engine gave no end")

    monkeypatch.setattr(runtime, "_original_final_report_kept", never)
    refusal = ValueError("declared refusal of the end " + TOKEN)
    run_id, asked, answer = resume_body(monkeypatch, managed_report_context, refusal)
    assert asked == [True]
    assert answer == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": FAILED_CONTINUATION,
    }


# ------------------------------------------------------------------ the kept final report alone, declared seams

KEPT_RUN = "3" * 32
KEPT_SESSION = hashlib.sha256(b"declared session of the kept report").hexdigest()


def declared_report(action):
    """A stored report as the verified read returns it, with the given response action."""
    return {
        "event": "run_completed",
        "status": "response_received",
        "response": {"message": "Declared report text.", "action": action, "data": {}, "suggestions": []},
        "worker_finished": True,
        "mode": "prompt",
        "run_id": KEPT_RUN,
        "response_kind": "conversation",
        "state_scope": "single_invocation",
        "durable_resume": False,
        "approval_policy_source": "default_noninteractive",
        "lifecycle_verified": False,
        "quality_success": False,
    }


def refusal():
    return ValueError("declared refusal of the read " + TOKEN)


def unreachable():
    return EndpointConnectionError(endpoint_url=ENDPOINT)


def kept_final_report(monkeypatch, reads, present=(), *, row=True, in_doubt=None):
    """``_original_final_report_kept`` over declared seams; returns its answer and what it read.

    ``reads`` holds the outcomes of the verified report read, one per call: a report, None or an error to raise.
    ``present`` holds the outcomes of the presence read of the run's row, one per call: a bool or an error to
    raise. Without ``row`` the run has no selected native storage when its row is asked for. With ``in_doubt``
    the function is called with that answer for a doubt; without it, with its default.
    """
    reads, present = list(reads), list(present)
    seen = SimpleNamespace(reads=0, rows=0, presence=0, pauses=[], policies=[])
    policy = object()

    def read_report(run_id, session_hash):
        assert (run_id, session_hash) == (KEPT_RUN, KEPT_SESSION)
        seen.reads += 1
        outcome = reads.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return copy.deepcopy(outcome)

    class DeclaredRow:
        def has_retained_report(self, *, policy):
            seen.presence += 1
            seen.policies.append(policy)
            outcome = present.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    def prepare(run_id, session_hash):
        assert (run_id, session_hash) == (KEPT_RUN, KEPT_SESSION)
        seen.rows += 1
        return DeclaredRow() if row else None

    monkeypatch.setattr(checkpoint, "read_normal_prompt_report", read_report)
    monkeypatch.setattr(checkpoint, "prepare_normal_run", prepare)
    monkeypatch.setattr(runtime, "_runtime_prompt_policy", lambda: policy)
    monkeypatch.setattr(runtime, "_restore_pause", seen.pauses.append)
    if in_doubt is None:
        seen.kept = runtime._original_final_report_kept(KEPT_RUN, KEPT_SESSION)
    else:
        seen.kept = runtime._original_final_report_kept(KEPT_RUN, KEPT_SESSION, in_doubt=in_doubt)
    # Every declared outcome was used, and the presence read ran under the deployment's policy.
    assert reads == [] and present == [] and all(value is policy for value in seen.policies)
    return seen


@pytest.mark.parametrize(
    ("action", "kept"),
    [
        ("tool_agent_turn", True),
        # Three closed words are read as something else. Another action is a final response unless the message
        # is a text of the product (the cases further down).
        ("declared_other_action", True),
        ("input_admission_held", False),
        ("guardrail_intervened", False),
        ("original_sft_ended", False),
    ],
)
def test_only_a_stored_final_response_of_the_agent_is_kept(monkeypatch, action, kept):
    seen = kept_final_report(monkeypatch, [declared_report(action)])
    assert seen.kept is kept
    # The one verified read decides: the row is not asked, and nothing waits.
    assert (seen.reads, seen.presence, seen.pauses) == (1, 0, [])


def test_the_reading_of_a_final_response_follows_the_closed_actions_of_the_status():
    """The status's own table decides what reads as a final response, so its words are written out here.

    ``_reads_as_final_response`` asks the status's reading of a stored report. A word added to that table would
    change what the resume body keeps and what it withholds without any other test failing.
    """
    closed = sorted(checkpoint._ENDED_TEXT)
    assert closed == [
        "guardrail_intervened",
        "input_admission_held",
        "original_sft_ended",
        "response_received",
    ]
    not_final = [action for action in closed if not runtime._reads_as_final_response(action)]
    assert not_final == ["guardrail_intervened", "input_admission_held", "original_sft_ended"]


def test_a_run_without_a_stored_report_keeps_nothing(monkeypatch):
    # Native storage that is not selected holds no report of the run.
    seen = kept_final_report(monkeypatch, [None])
    assert seen.kept is False and (seen.reads, seen.presence) == (1, 0)
    # The verified read refuses a row without a report pointer; the row's own presence read then says so.
    seen = kept_final_report(monkeypatch, [refusal()], [False])
    assert seen.kept is False and (seen.reads, seen.presence, seen.pauses) == (1, 1, [])


@pytest.mark.parametrize("presence", ["present", "refused", "no_row"])
def test_a_stored_report_that_cannot_be_read_or_verified_counts_as_kept(monkeypatch, presence):
    """Storing nothing can never hide a report, so every doubt keeps the stored one."""
    if presence == "no_row":
        seen = kept_final_report(monkeypatch, [refusal()], row=False)
        assert seen.kept is True and (seen.reads, seen.presence, seen.pauses) == (1, 0, [])
    else:
        seen = kept_final_report(monkeypatch, [refusal()], [True if presence == "present" else refusal()])
        assert seen.kept is True and (seen.reads, seen.presence, seen.pauses) == (1, 1, [])


@pytest.mark.parametrize(
    ("reads", "present", "kept", "counts"),
    [
        # (outcomes of the verified read, outcomes of the presence read, the answer, (reads, presence reads, pauses))
        (("unreachable", "hold"), (), False, (2, 0, 1)),
        (("unreachable", "unreachable", "final"), (), True, (3, 0, 2)),
        (("unreachable", "unreachable", "unreachable"), (), True, (3, 0, 2)),
        (("refusal", "refusal"), ("unreachable", False), False, (2, 2, 1)),
        (("refusal", "refusal", "refusal"), ("unreachable", "unreachable", "unreachable"), True, (3, 3, 2)),
    ],
    ids=[
        "one_transient",
        "two_transient",
        "three_transient",
        "presence_transient",
        "presence_three_transient",
    ],
)
def test_a_transient_refusal_of_the_stored_report_read_is_asked_again_at_most_three_times(
    monkeypatch, reads, present, kept, counts
):
    made = {
        "unreachable": unreachable,
        "refusal": refusal,
        "hold": lambda: declared_report("input_admission_held"),
        "final": lambda: declared_report("tool_agent_turn"),
    }
    seen = kept_final_report(
        monkeypatch,
        [made[kind]() for kind in reads],
        [made[kind]() if type(kind) is str else kind for kind in present],
    )
    assert seen.kept is kept
    assert (seen.reads, seen.presence, len(seen.pauses)) == counts


@pytest.mark.parametrize(
    ("reads", "kept", "counts"),
    [
        # (outcomes of the verified read, the answer, (reads, pauses))
        (("final",), True, (1, 0)),
        (("hold",), False, (1, 0)),
        (("none",), False, (1, 0)),
        (("refusal",), False, (1, 0)),
        (("unreachable", "final"), True, (2, 1)),
        (("unreachable", "unreachable", "unreachable"), False, (3, 2)),
    ],
    ids=["final", "hold", "no_native_storage", "refused", "one_transient", "three_transient"],
)
def test_only_a_final_response_that_the_read_returned_is_kept_when_a_doubt_keeps_nothing(
    monkeypatch, reads, kept, counts
):
    """The caller that has a hold or an intervention to store: such a response was stored before this check."""
    made = {
        "unreachable": unreachable,
        "refusal": refusal,
        "none": lambda: None,
        "hold": lambda: declared_report("input_admission_held"),
        "final": lambda: declared_report("tool_agent_turn"),
    }
    seen = kept_final_report(monkeypatch, [made[kind]() for kind in reads], in_doubt=False)
    assert seen.kept is kept
    # The run's row is never asked: a report that cannot be verified and a missing report give the same answer.
    assert (seen.reads, seen.rows, seen.presence, len(seen.pauses)) == (counts[0], 0, 0, counts[1])


@pytest.mark.parametrize(
    ("in_doubt", "kept"), [(None, True), (False, False)], ids=["default", "keeps_nothing"]
)
def test_a_returned_report_without_a_readable_action_is_a_doubt(monkeypatch, in_doubt, kept):
    report = declared_report("tool_agent_turn")
    del report["response"]
    seen = kept_final_report(monkeypatch, [report], in_doubt=in_doubt)
    assert seen.kept is kept and (seen.reads, seen.rows, seen.presence, seen.pauses) == (1, 0, 0, [])


def turn_report(message, action="tool_agent_turn", **more):
    """A stored report of a turn as the verified read returns it, with the given message."""
    report = declared_report(action)
    report["response"]["message"] = message
    report["response"]["data"] = {"tools_used": [], "pending_confirmation": [], "tool_summary": "", **more}
    return report


WAIT_FAILED = {"warm_model_continuation": {"disposition": "terminal_failed"}}
# Messages that the backend writes in the place of an answer, each with further data of its report.
TEXTS_OF_THE_PRODUCT = {
    "error_text": (ERROR_PREFIX + "declared error", {}),
    "error_text_with_an_empty_error": (ERROR_PREFIX, {}),
    "error_text_of_two_lines": (ERROR_PREFIX + "declared error\nwith a second line", {}),
    "error_text_after_a_refused_wait": (
        ERROR_PREFIX + "declared error",
        {"warm_model_continuation": {"disposition": "refused"}},
    ),
    "credential_text": (
        CREDENTIAL_PREFIX + "declared-profile` are missing or expired.**\nDeclared rest.",
        {},
    ),
    "waiting_text": (WAITING_TEXT, {}),
    "waiting_text_after_a_failed_wait": (WAITING_TEXT, WAIT_FAILED),
    "waiting_text_under_a_tool_line": (TOOL_LINE + WAITING_TEXT, {}),
    "waiting_text_under_a_tool_line_after_a_failed_wait": (TOOL_LINE + WAITING_TEXT, WAIT_FAILED),
    "waiting_text_of_a_turn_that_shows_no_tool_line": ("\n" + WAITING_TEXT, {}),
    "closed_continuation_text": (CLOSED_TEXT, {}),
    "pending_acquisition_text": (PENDING_TEXT, {}),
    "unknown_case_text": (UNKNOWN_CASE_TEXT, {}),
    "unknown_case_text_after_its_wait_closed": (
        UNKNOWN_CASE_TEXT,
        {"warm_model_continuation": {"disposition": "submission_unresolved"}},
    ),
}
# Answers of the agent that the reading takes for a text of the product. Each falls to the side on which
# nothing is kept, which is what the runtime did before a final report was kept.
MISREAD_ANSWERS = {
    "answer_without_a_tool_that_begins_with_the_error_prefix": ERROR_PREFIX
    + "is the line that the log showed.",
    "answer_without_a_tool_that_begins_like_the_credential_text": CREDENTIAL_PREFIX
    + "declared` are in order.",
    "answer_whose_last_paragraph_is_the_waiting_text": "Declared answer. The log ended with:\n\n"
    + WAITING_TEXT,
    "answer_that_is_the_waiting_text": WAITING_TEXT,
    "answer_that_is_the_text_of_a_closed_continuation": CLOSED_TEXT,
}
# Answers of the agent that only name a text of the product.
ANSWERS_OF_THE_AGENT = {
    "answer": ("Declared final answer.", {}),
    "answer_after_a_wait_that_continued": (
        "Declared final answer.",
        {"warm_model_continuation": {"disposition": "continued_original"}},
    ),
    "answer_after_a_failed_wait": ("Declared final answer.", WAIT_FAILED),
    "answer_that_quotes_the_error_prefix": (
        "The log showed " + ERROR_PREFIX + "declared error. Declared answer.",
        {},
    ),
    "answer_under_a_tool_line_that_begins_with_the_error_prefix": (
        TOOL_LINE + ERROR_PREFIX + "is the line that the log showed.",
        {},
    ),
    "answer_that_quotes_the_credential_prefix": ("The log showed " + CREDENTIAL_PREFIX + "declared`.", {}),
    "answer_that_quotes_the_waiting_text": ("The log showed: " + WAITING_TEXT + " Declared answer.", {}),
    "answer_that_begins_with_the_waiting_text": (
        WAITING_TEXT + " That was its last line. Declared answer.",
        {},
    ),
    "answer_whose_last_line_is_the_waiting_text": ("Declared answer. Its last line:\n" + WAITING_TEXT, {}),
    "answer_that_quotes_the_text_of_a_closed_continuation": (
        "The log showed: " + CLOSED_TEXT + " Declared answer.",
        {},
    ),
    "answer_that_begins_with_the_text_of_a_pending_acquisition": (
        PENDING_TEXT + " That was its last line. Declared answer.",
        {},
    ),
    "answer_whose_last_paragraph_is_the_text_of_an_unknown_case": (
        "Declared answer. The log ended with:\n\n" + UNKNOWN_CASE_TEXT,
        {},
    ),
    "answer_under_a_tool_line_that_is_the_text_of_a_closed_continuation": (TOOL_LINE + CLOSED_TEXT, {}),
}
BOTH_CALLERS = pytest.mark.parametrize("in_doubt", [None, False], ids=["error_end", "returned_stop"])


@BOTH_CALLERS
@pytest.mark.parametrize("form", sorted(TEXTS_OF_THE_PRODUCT))
def test_a_first_report_that_holds_a_text_of_the_product_keeps_nothing(monkeypatch, form, in_doubt):
    """The action of an ordinary turn alone never makes a text of the product a final response of the agent."""
    message, more = TEXTS_OF_THE_PRODUCT[form]
    seen = kept_final_report(monkeypatch, [turn_report(message, **more)], in_doubt=in_doubt)
    assert seen.kept is False
    # The one verified read decides: the row is not asked, and nothing waits.
    assert (seen.reads, seen.rows, seen.presence, seen.pauses) == (1, 0, 0, [])


@BOTH_CALLERS
@pytest.mark.parametrize("form", sorted(ANSWERS_OF_THE_AGENT))
def test_an_answer_of_the_agent_that_names_a_text_of_the_product_is_kept(monkeypatch, form, in_doubt):
    """An answer that quotes a text, or that carries the word of a wait in its data, is still a final response."""
    message, more = ANSWERS_OF_THE_AGENT[form]
    seen = kept_final_report(monkeypatch, [turn_report(message, **more)], in_doubt=in_doubt)
    assert seen.kept is True
    assert (seen.reads, seen.rows, seen.presence, seen.pauses) == (1, 0, 0, [])


@BOTH_CALLERS
@pytest.mark.parametrize("form", sorted(MISREAD_ANSWERS))
def test_an_answer_that_reads_like_a_text_of_the_product_is_not_kept(monkeypatch, form, in_doubt):
    """The misreadings of the rule, written out: each stores what earlier releases stored and keeps nothing."""
    seen = kept_final_report(monkeypatch, [turn_report(MISREAD_ANSWERS[form])], in_doubt=in_doubt)
    assert seen.kept is False and (seen.reads, seen.rows, seen.presence, seen.pauses) == (1, 0, 0, [])


@pytest.mark.parametrize(
    "message",
    [ERROR_PREFIX + "declared error", WAITING_TEXT, CLOSED_TEXT, PENDING_TEXT, UNKNOWN_CASE_TEXT],
    ids=["error", "waiting", "closed", "pending", "unknown_case"],
)
def test_a_text_of_the_product_is_no_final_response_under_any_action(monkeypatch, message):
    seen = kept_final_report(monkeypatch, [turn_report(message, action="declared_other_action")])
    assert seen.kept is False and (seen.reads, seen.presence) == (1, 0)
    # A closed action decides alone, as before: the message of such a report is not read.
    report = turn_report(message, action="input_admission_held")
    report["response"]["message"] = None
    seen = kept_final_report(monkeypatch, [report])
    assert seen.kept is False and (seen.reads, seen.presence) == (1, 0)


@pytest.mark.parametrize(
    ("in_doubt", "kept"), [(None, True), (False, False)], ids=["default", "keeps_nothing"]
)
@pytest.mark.parametrize("message", ["absent", None, 7], ids=["absent", "none", "number"])
def test_a_returned_report_without_a_readable_message_is_a_doubt(monkeypatch, message, in_doubt, kept):
    report = turn_report("Declared final answer.")
    if message == "absent":
        del report["response"]["message"]
    else:
        report["response"]["message"] = message
    seen = kept_final_report(monkeypatch, [report], in_doubt=in_doubt)
    assert seen.kept is kept and (seen.reads, seen.rows, seen.presence, seen.pauses) == (1, 0, 0, [])


def written_turn(monkeypatch, script, *, paused=False):
    """The turn that the backend's own chat path returns for a scripted model, as a first worker gets it."""
    monkeypatch.setattr(tool_binding_backend, "get_safe_llm_tools", lambda: [])
    backend = ToolBindingBackend(Settings())
    backend._model = ScriptedModel(script)
    build = backend.build_agent

    def quiet_agent(*args, **kwargs):
        agent = build(*args, **kwargs)
        agent.callback_handler = lambda *a, **k: None
        return agent

    monkeypatch.setattr(backend, "build_agent", quiet_agent)
    if paused:
        # The pause itself is declared: the backend then takes the branch that writes the waiting text.
        monkeypatch.setattr(backend, "_pending_pause_result", lambda agent, result: True)
    return backend._chat_with_tools_once("declared prompt")


@pytest.mark.parametrize(
    ("script", "paused", "text"),
    [
        (
            [RuntimeError("declared failure of the call")],
            False,
            ERROR_PREFIX + "declared failure of the call",
        ),
        ([RuntimeError("")], False, ERROR_PREFIX),
        ([("text", "declared answer")], True, WAITING_TEXT),
    ],
    ids=["failed_call", "failed_call_with_an_empty_error", "paused_turn"],
)
def test_the_backend_reads_the_text_that_it_writes_in_the_place_of_an_answer(
    monkeypatch, script, paused, text
):
    """The tie of writer and reader, on the turn that the backend really returns; the text is written out here."""
    turn = written_turn(monkeypatch, script, paused=paused)
    assert type(turn) is AgentTurn and turn.final_text == text
    message = render_agent_turn(turn)
    assert ToolBindingBackend.stands_in_for_an_answer(message) is True
    assert runtime._is_agents_final_response({"action": "tool_agent_turn", "message": message}) is False
    assert kept_final_report(monkeypatch, [turn_report(message)]).kept is False


def test_the_backend_reads_the_credential_text_that_a_failed_call_writes(monkeypatch):
    turn = written_turn(monkeypatch, [RuntimeError("ExpiredTokenException: declared failure of the call")])
    assert type(turn) is AgentTurn and turn.executions == []
    assert turn.final_text.startswith(CREDENTIAL_PREFIX) and "declared failure" not in turn.final_text
    assert ToolBindingBackend.stands_in_for_an_answer(render_agent_turn(turn)) is True
    assert kept_final_report(monkeypatch, [turn_report(render_agent_turn(turn))]).kept is False
    # The message itself, with and without a profile; its first line is written out here.
    named = bedrock_creds.diagnose_aws_error(RuntimeError("ExpiredTokenException"), "declared-profile")
    assert named.split("\n")[0] == CREDENTIAL_PREFIX + "declared-profile` are missing or expired.**"
    default = bedrock_creds.diagnose_aws_error(RuntimeError("ExpiredTokenException"), None)
    assert default.split("\n")[0] == CREDENTIAL_PREFIX + "your default AWS profile` are missing or expired.**"
    assert ToolBindingBackend.stands_in_for_an_answer(named) and ToolBindingBackend.stands_in_for_an_answer(
        default
    )


def assert_read_as_a_text_of_the_product(monkeypatch, turn, text):
    """The turn carries the hand-written text alone, and the reader and both callers take it for no answer."""
    assert type(turn) is AgentTurn and turn.final_text == text and turn.executions == []
    message = render_agent_turn(turn)
    assert message == text
    assert ToolBindingBackend.stands_in_for_an_answer(message) is True
    assert runtime._is_agents_final_response({"action": "tool_agent_turn", "message": message}) is False
    assert kept_final_report(monkeypatch, [turn_report(message)]).kept is False
    assert kept_final_report(monkeypatch, [turn_report(message)], in_doubt=False).kept is False


@pytest.mark.parametrize(
    ("state", "text"), [("closed", CLOSED_TEXT), ("pending", PENDING_TEXT)], ids=["closed", "pending"]
)
def test_the_backend_reads_the_text_that_its_chat_entry_writes_for_a_closed_or_pending_original(
    monkeypatch, state, text
):
    """The turn that the chat entry returns, without asking the model, on a backend in that state."""
    monkeypatch.setattr(tool_binding_backend, "get_safe_llm_tools", lambda: [])
    backend = ToolBindingBackend(Settings())
    asked = []
    monkeypatch.setattr(backend, "_chat_with_tools_once", lambda *values, **more: asked.append(values))
    assert backend._warm_closed is None and backend._warm_pending is None
    if state == "closed":
        backend._warm_closed = "refused"
    else:
        backend._warm_pending = object()
    turn = backend.chat_with_tools("declared prompt")
    assert asked == []
    assert_read_as_a_text_of_the_product(monkeypatch, turn, text)


def test_the_backend_reads_the_text_that_it_writes_for_an_evaluation_case_without_a_known_outcome(
    monkeypatch,
):
    """The turn of the wait that closes at the last failed observation of a pending evaluation case.

    The qualification of the pending producer and its key are declared. The count, the closing of the wait and
    the turn are the backend's own.
    """
    monkeypatch.setattr(tool_binding_backend, "get_safe_llm_tools", lambda: [])
    backend = ToolBindingBackend(Settings())
    pending = SimpleNamespace(kind="case")
    monkeypatch.setattr(backend, "_qualify_warm_producer", lambda original: None)
    monkeypatch.setattr(backend, "_producer_key", lambda original: "declared-key")
    backend._warm_pending_producers["declared-key"] = pending
    # One failed observation before the last one only waits.
    backend._warm_case_failure_counts["declared-key"] = (
        tool_binding_backend._MODEL_UNKNOWN_OBSERVATION_LIMIT - 2
    )
    waiting = backend._await_original_case_failure(pending)
    assert (
        waiting.disposition == "awaiting_original" and waiting.turn is None and backend._warm_closed is None
    )
    step = backend._await_original_case_failure(pending)
    assert step.disposition == "submission_unresolved" and backend._warm_closed == "submission_unresolved"
    assert_read_as_a_text_of_the_product(monkeypatch, step.turn, UNKNOWN_CASE_TEXT)


def test_each_fixed_text_of_an_original_is_spelled_once_and_its_writer_and_reader_read_that_definition():
    """As for the error text and the waiting text: one string each, named by its one writer and by the reader."""
    tree = ast.parse(inspect.getsource(tool_binding_backend))
    spelled = sorted(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and type(node.value) is str
        and any(text in node.value for text in (CLOSED_TEXT, PENDING_TEXT, UNKNOWN_CASE_TEXT))
    )
    assert spelled == sorted([CLOSED_TEXT, PENDING_TEXT, UNKNOWN_CASE_TEXT])
    assert ToolBindingBackend.CONTINUATION_CLOSED_TEXT == CLOSED_TEXT
    assert ToolBindingBackend.ACQUISITION_PENDING_TEXT == PENDING_TEXT
    assert ToolBindingBackend.CASE_UNKNOWN_TEXT == UNKNOWN_CASE_TEXT
    named = Counter(
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Load)
        and isinstance(node.value, ast.Name)
        and node.value.id == "ToolBindingBackend"
    )
    assert (
        named["CONTINUATION_CLOSED_TEXT"],
        named["ACQUISITION_PENDING_TEXT"],
        named["CASE_UNKNOWN_TEXT"],
    ) == (2, 2, 2)
    # No other module of the package spells one of the three texts.
    package = Path(inspect.getsourcefile(runtime)).parent
    for path in sorted(package.rglob("*.py")):
        if path.name == "tool_binding_backend.py":
            continue
        source = path.read_text(encoding="utf-8")
        assert all(text not in source for text in (CLOSED_TEXT, PENDING_TEXT, UNKNOWN_CASE_TEXT)), path.name


def test_an_answer_of_the_model_is_no_text_of_the_product(monkeypatch):
    """Control: the turn of a call that answered reads as an answer."""
    turn = written_turn(monkeypatch, [("text", "declared answer")])
    assert turn.final_text == "declared answer"
    message = render_agent_turn(turn)
    assert ToolBindingBackend.stands_in_for_an_answer(message) is False
    assert runtime._is_agents_final_response({"action": "tool_agent_turn", "message": message}) is True
    assert kept_final_report(monkeypatch, [turn_report(message)]).kept is True


def test_each_text_is_spelled_once_and_its_writers_and_reader_read_that_definition():
    """A writer that spelled its text again could change it without the reader.

    A first report with the changed text would then read as an answer of the agent again. So the source of the
    backend holds each text in one string, the three writers of the waiting text, the writer of the error
    prefix and the reader name the definition, and the credential message starts with its own.
    """
    tree = ast.parse(inspect.getsource(tool_binding_backend))
    spelled = sorted(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and type(node.value) is str
        and ("Tool-agent error" in node.value or "Waiting for original native operations" in node.value)
    )
    assert spelled == sorted([ERROR_PREFIX, WAITING_TEXT])
    assert ToolBindingBackend.ERROR_TEXT_PREFIX == ERROR_PREFIX
    assert ToolBindingBackend.WAITING_TEXT == WAITING_TEXT
    named = Counter(
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Load)
        and isinstance(node.value, ast.Name)
        and node.value.id == "ToolBindingBackend"
    )
    # One writer and the reader name the error prefix; three writers and the reader name the waiting text.
    assert (named["ERROR_TEXT_PREFIX"], named["WAITING_TEXT"]) == (2, 4)
    creds = ast.parse(inspect.getsource(bedrock_creds))
    assert bedrock_creds.CREDENTIAL_DIAGNOSTIC_PREFIX == CREDENTIAL_PREFIX
    assert [
        node.value
        for node in ast.walk(creds)
        if isinstance(node, ast.Constant) and type(node.value) is str and "AWS credentials for" in node.value
    ] == [CREDENTIAL_PREFIX]


def waiting_text_writers(module, whole=False):
    """The expressions of a module's source that give a turn the waiting text.

    The text of a turn is the first argument of `AgentTurn` or its `final_text`; where it is a conditional, each
    branch is one expression. An expression counts when it names `ToolBindingBackend.WAITING_TEXT` or holds a
    string with the opening of that sentence anywhere inside it, so a writer that wraps, extends or respells the
    text is still found. With `whole`, the whole text argument is returned in the place of such a branch, with
    its condition and its other branch.
    """
    found = []
    for call in ast.walk(ast.parse(inspect.getsource(module))):
        if not (
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "AgentTurn"
        ):
            continue
        texts = call.args[:1] + [keyword.value for keyword in call.keywords if keyword.arg == "final_text"]
        for text in texts:
            for branch in [text.body, text.orelse] if isinstance(text, ast.IfExp) else [text]:
                if any(
                    (isinstance(part, ast.Attribute) and part.attr == "WAITING_TEXT")
                    or (
                        isinstance(part, ast.Constant)
                        and type(part.value) is str
                        and "Waiting for original" in part.value
                    )
                    for part in ast.walk(branch)
                ):
                    found.append(text if whole else branch)
    return found


def test_each_writer_of_the_waiting_text_gives_exactly_the_text_of_the_definition():
    """A writer that wraps, extends or respells the text of the definition fails here.

    The reader takes the report of a paused turn for no answer only when its message is the waiting text of the
    definition. The three writers of the backend give the bare class attribute, as the whole text of the turn or
    as one whole branch of its conditional. The engine spells the sentence once more for a paused continuation
    of the worker that took over; that string is the text of the definition, character for character, and the
    engine spells it nowhere else. Each branch is read alone, without its condition; the next test reads the
    whole argument.
    """
    backend = [ast.unparse(writer) for writer in waiting_text_writers(tool_binding_backend)]
    assert backend == ["ToolBindingBackend.WAITING_TEXT"] * 3
    engine = waiting_text_writers(chat_engine)
    assert [type(writer) for writer in engine] == [ast.Constant]
    assert engine[0].value == ToolBindingBackend.WAITING_TEXT == WAITING_TEXT
    spelled = [
        node.value
        for node in ast.walk(ast.parse(inspect.getsource(chat_engine)))
        if isinstance(node, ast.Constant) and type(node.value) is str and "Waiting for original" in node.value
    ]
    assert spelled == [WAITING_TEXT]


def test_the_whole_text_argument_of_each_writer_of_the_waiting_text_is_the_one_written_here():
    """A writer whose waiting branch is never taken, or is taken on another condition, fails here.

    The test above reads each branch of a conditional alone, so it passes when the bare text stands in a
    branch that the condition never reaches. Here the whole text argument of each of the four `AgentTurn`
    calls is compared as source, in the order of the calls in the file, so that two writers cannot exchange
    their arguments. The backend's first writer runs after the pause was found and gives the
    bare class attribute. The backend's other two writers and the engine's writer give the waiting text
    when `_pending_pause_result` reads the result as a pause, and the agent's own text otherwise. Nothing
    outside the text argument is compared, neither the statement around a call nor its other arguments:
    the statement around the first writer is run by the paused turn of
    `test_the_backend_reads_the_text_that_it_writes_in_the_place_of_an_answer`.
    """
    paused_or_answer = " if {0}._pending_pause_result({1}, result) else {0}._extract_final_text(result)"

    def in_source_order(module):
        writers = waiting_text_writers(module, whole=True)
        writers.sort(key=lambda text: (text.lineno, text.col_offset))
        return [ast.unparse(text) for text in writers]

    assert in_source_order(tool_binding_backend) == [
        "ToolBindingBackend.WAITING_TEXT",
        "ToolBindingBackend.WAITING_TEXT" + paused_or_answer.format("self", "pending.agent"),
        "ToolBindingBackend.WAITING_TEXT" + paused_or_answer.format("self", "pending.agent"),
    ]
    assert in_source_order(chat_engine) == [repr(WAITING_TEXT) + paused_or_answer.format("backend", "agent")]


def declared_response(action):
    return ChatResponse(message="Declared response text.", action=action, data={}, suggestions=[])


@pytest.mark.parametrize("action", ["input_admission_held", "guardrail_intervened"])
def test_the_resume_body_fails_a_hold_or_an_intervention_of_its_continuation_when_a_final_report_is_kept(
    monkeypatch, caplog, managed_report_context, action
):
    caplog.set_level(logging.WARNING, logger="amlas.app")
    read = []

    def kept(run_id, session_hash, *, in_doubt):
        read.append((run_id, in_doubt))
        return True

    monkeypatch.setattr(runtime, "_original_final_report_kept", kept)
    # The continuation returned, so the engine has no end of a failed invocation to give.
    run_id, asked, answer = resume_body(
        monkeypatch, managed_report_context, refusal(), returned=declared_response(action)
    )
    assert answer == {
        "event": "resume_state",
        "state": "failed",
        "run_id": run_id,
        "diagnostic": FAILED_CONTINUATION,
    }
    # The stored report was read once, for the returned response, with a doubt that keeps nothing, and the
    # engine refused an end.
    assert read == [(run_id, False)] and asked == [True]
    assert [record.getMessage() for record in caplog.records if record.name == "amlas.app"] == [
        FAILED_LINE + "ValueError"
    ]


@pytest.mark.parametrize("action", ["input_admission_held", "guardrail_intervened"])
def test_the_resume_body_returns_a_hold_or_an_intervention_of_its_continuation_when_no_final_report_is_kept(
    monkeypatch, caplog, managed_report_context, action
):
    caplog.set_level(logging.WARNING, logger="amlas.app")
    read = []

    def kept(run_id, session_hash, *, in_doubt):
        read.append((run_id, in_doubt))
        return False

    monkeypatch.setattr(runtime, "_original_final_report_kept", kept)
    returned = declared_response(action)
    run_id, asked, answer = resume_body(monkeypatch, managed_report_context, ORIGINAL, returned=returned)
    # The response is returned as before, to be stored as the report of the resumed run.
    assert answer is returned and read == [(run_id, False)] and asked == []
    assert [record.getMessage() for record in caplog.records if record.name == "amlas.app"] == []


def test_the_resume_body_reads_no_stored_report_for_a_final_response_of_its_continuation(
    monkeypatch, managed_report_context
):
    def never(run_id, session_hash):
        raise AssertionError("the stored report was read for a final response of the continuation")

    monkeypatch.setattr(runtime, "_original_final_report_kept", never)
    returned = declared_response("tool_agent_turn")
    _run_id, asked, answer = resume_body(monkeypatch, managed_report_context, ORIGINAL, returned=returned)
    assert answer is returned and asked == []


@pytest.mark.parametrize(
    "message",
    [WAITING_TEXT + held.RECORD_HEADING + "Records: declared", ERROR_PREFIX + "declared error"],
    ids=["waiting_text", "error_text"],
)
def test_the_resume_body_reads_a_response_of_its_continuation_by_its_action_alone(
    monkeypatch, managed_report_context, message
):
    """The texts are read in a stored first report only: only a returned hold or intervention is withheld."""

    def never(run_id, session_hash, **more):
        raise AssertionError("the stored report was read for a response that is no hold and no intervention")

    monkeypatch.setattr(runtime, "_original_final_report_kept", never)
    returned = ChatResponse(message=message, action="tool_agent_turn", data={}, suggestions=[])
    _run_id, asked, answer = resume_body(monkeypatch, managed_report_context, ORIGINAL, returned=returned)
    assert answer is returned and asked == []


def test_the_report_of_a_failed_or_stopped_job_keeps_its_content(monkeypatch):
    """The other source-written report shares the builder of its response; its content is written out here."""
    retained = []
    monkeypatch.setattr(
        runtime,
        "_retain_prompt_report",
        lambda run_id, envelope, response, session_hash: retained.append(response),
    )
    end = runtime._OriginalSftEnd(
        "declared-original-job",
        "Failed",
        "AlgorithmError",
        "full_v1",
        {"SelectedInstanceType": "ml.g6e.12xlarge", "SelectedInstanceCount": 1},
    )
    run_id = "1" * 32
    answer = runtime._report_original_sft_end(run_id, "declared session hash", end)
    assert answer == {"event": "resume_state", "state": "completed", "run_id": run_id}
    assert retained == [
        {
            "message": (
                "Fine-tuning did not finish, so this run ends here. The SFT training job declared-original-job"
                " ended Failed (reason class: AlgorithmError) after the worker that started the run had ended,"
                " and it produced no checkpoint. No generation or paired evaluation ran, no job was submitted"
                " again and nothing was retried. To train again, start a new run."
            ),
            "action": "original_sft_ended",
            "data": {
                "original_sft": {
                    "job_name": "declared-original-job",
                    "native_status": "Failed",
                    "failure_class": "AlgorithmError",
                    "recipe_id": "full_v1",
                    "checkpoint": False,
                    "SelectedInstanceType": "ml.g6e.12xlarge",
                    "SelectedInstanceCount": 1,
                },
                "data_only": True,
                "quality_success": False,
            },
            "suggestions": [],
        }
    ]
