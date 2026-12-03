"""Process loss between the completion claim and the first effect of the continuation, and inside it.

Component evidence only (a child process ends with os._exit at a named point; the next child receives the native
transport DATA the first one left behind). Nothing here shows AgentCore stop behaviour or a deployed wake.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import test_normal_sft_cold_continuation as cold_continuation
from normal_run_status_answers import job_ended
from normal_sft_cold_fixture import FINAL_TEXT, close, cloud_data, original_precommit, setup
from test_normal_run_sft_checkpoint import wire_decode, wire_encode
from test_normal_sft_cold_continuation import child, current_transport
from test_runtime_prompt_entry import inert_runtime_setup

from amlas import app as runtime

pytest_plugins = ("test_runtime_prompt_entry",)
pytestmark = pytest.mark.usefixtures("inert_runtime_setup")
PATH = Path(__file__).resolve()
# Extra DATA for a child of this file: the run row as another process's start write left it, and the moment at
# which the child finds it.
STARTED_ROW = "row_started_by_another_process"
MOMENT = "moment_of_the_other_start"
BEFORE_THE_START = "before-its-start"
AT_THE_START_WRITE = "at-its-start-write"
# Extra DATA for a child of this file that only reads: the runtime actions it sends, in order.
READS = "read_requests_of_a_fresh_process"
STATUS, REPORT = "get_prompt_run_status", "get_prompt_report"
# Upper bound for one request of such a child; a request that never ends still fails when the bound ends.
REQUEST_WAIT_SECONDS = 600


def require(condition, message):
    """A precondition of an expected-failure test; it must not read as the expected failure."""
    if not condition:
        raise RuntimeError(message)


def completed(answer):
    return next(
        (value for value in reversed(answer["events"]) if value.get("event") == "run_completed"), None
    )


def test_replacement_recovers_after_loss_between_the_claim_and_the_continuation(monkeypatch, tmp_path):
    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            await original_precommit(state, monkeypatch)
            data = cloud_data(state, completed=True)
            lost = child(data, tmp_path / "lost-after-claim", loss="after-claim")
            assert lost["cut"] == "after-claim" and lost["loaded"] == 1 and lost["invoked"] == 0
            assert lost["training_at_loss"] == len(data["training_requests"]), "an effect ran before the cut"
            row = lost["transport"]["ddb"]["PROMPT_RUN#" + state.run_id]["record"]["S"]
            assert '"status":"consumed-ready"' in row and '"invocation_state":"ready"' in row
            resumed = child(lost["transport"], tmp_path / "after-claim")
            assert resumed["loaded"] and resumed["invoked"], (
                "the replacement did not continue the claimed run"
            )
            assert len(resumed["new_training"]) == 2 and len(resumed["new_processing"]) == 1
            assert all(value["TrainingJobName"] != state.original.id for value in resumed["new_training"])
            terminal = completed(resumed)
            assert terminal is not None and FINAL_TEXT in terminal["response"]["message"]
        finally:
            await close(state)

    asyncio.run(scenario())


def test_loss_inside_the_continuation_is_not_recovered_and_repeats_no_effect(monkeypatch, tmp_path):
    """Characterises an OPEN limitation (a worker lost after begin_completion_invocation persisted 'invoking').

    No replacement may claim the run (the original continuation already has an owner), so nothing continues and the wake
    is answered as not delivered; but no backend submission is repeated. When the takeover is built this test becomes the
    recovery test (the replacement continues, exactly one backend submission per generation arm, the accepted job keeps its
    reference, the run completes).
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            await original_precommit(state, monkeypatch)
            data = cloud_data(state, completed=True)
            lost = child(data, tmp_path / "lost-after-gen", loss="after-gen")
            accepted = len(lost["transport"]["training_requests"]) - len(data["training_requests"])
            require(accepted >= 1, "no generation job was accepted before the cut")
            row = lost["transport"]["ddb"]["PROMPT_RUN#" + state.run_id]["record"]["S"]
            require('"invocation_state":"invoking"' in row, "the continuation was not invoking at the cut")
            resumed = child(lost["transport"], tmp_path / "after-gen")
            names = [value["TrainingJobName"] for value in resumed["transport"]["training_requests"]]
            assert not (resumed["loaded"] and resumed["invoked"]), (
                "the limitation is closed: update this test to the recovery expectations"
            )
            assert len(names) == len(set(names)), "a backend submission was repeated"
            assert completed(resumed) is None
            # What a user sees while this limitation is open. The fine-tuning job has completed, the stored record
            # shows the start of the continuation and no report: the status says so and gives no `run_state`.
            # `report` names the pointer that holds a verified report; this row has none, so it reads `none`.
            run_id = state.run_id
            require("report_checkpoint_ref" not in json.loads(row), "a report was stored before the cut")
            arn = json.loads(row)["sft"]["native_job_arn"]
            status = job_ended(run_id, arn, "Completed", "continuation_invoking", "none")
            require("run_state" not in status, "the expected status names an end")
            no_report = {"event": "prompt_report", "status": "unavailable", "run_id": run_id, "found": False}
            seen = reads_in_a_fresh_process(
                monkeypatch, lost["transport"], tmp_path / "reads-before-the-resume"
            )
            assert seen["answers"] == [[status], [no_report]], seen["answers"]
            read_and_changed_nothing(seen, lost["transport"])
            # The later resume reaches another new worker: restoring, then failed, and it starts nothing.
            refused_and_stored_nothing(resumed, lost["transport"], passed_the_claim=False)
            assert resumed["loaded"] == [], "the refused resume loaded the run into a new worker"
            assert [event for event in resumed["report"] if event.get("event") != "heartbeat"] == [no_report]
            # After the refused resume a user still reads the same two answers.
            again = reads_in_a_fresh_process(
                monkeypatch, resumed["transport"], tmp_path / "reads-after-the-resume"
            )
            assert again["answers"] == [[status], [no_report]], again["answers"]
            read_and_changed_nothing(again, lost["transport"])
        finally:
            await close(state)

    asyncio.run(scenario())


def reads_in_a_fresh_process(monkeypatch, transport, directory, actions=(STATUS, REPORT)):
    """A fresh process on the stored state sends the read requests and nothing else, through this file's entry."""
    with monkeypatch.context() as patch:
        patch.setattr(cold_continuation, "PATH", PATH)
        return child({**transport, READS: list(actions)}, directory)


def read_and_changed_nothing(answer, before):
    """The reading process ran no model, created no job and left every row and every stored object as they were."""
    assert answer["ddb_before"] == answer["ddb_after"] == before["ddb"], "a read changed a row"
    assert stored_objects(answer["transport"]) == stored_objects(before), "a read stored an object"
    assert answer["loaded"] == answer["invoked"] == [] and answer["model_calls"] == 0
    assert answer["new_training"] == answer["new_processing"] == answer["stops"] == []


def closed_events(answer):
    return [
        {key: event[key] for key in ("event", "state", "status", "found") if key in event}
        for event in answer["events"]
        if event.get("event") != "heartbeat"
    ]


def failed_at(answer):
    """The stage that the failed answer of a process names for its failure."""
    last = [event for event in answer["events"] if event.get("event") != "heartbeat"][-1]
    return last.get("diagnostic", {}).get("restore_stage")


def stored_objects(transport):
    """Key, version and digest of the bytes of every object of both stores; a stored report is one of them."""
    return sorted(
        (
            value["key"],
            value["version"],
            hashlib.sha256(
                value["raw"] if type(value["raw"]) is bytes else value["raw"].encode("utf-8")
            ).hexdigest(),
        )
        for value in (*transport["checkpoint_objects"], *transport["stage_objects"])
    )


def refused_and_stored_nothing(answer, before, *, passed_the_claim, received=None):
    """The process answered failed, ran nothing and left every row and every stored object as it found them.

    A process that is refused at the claim fails while it restores and sends nothing between its two states; one
    that passed the claim fails in its continuation and may have sent the start of the run before that. `before`
    is the stored state the process must leave as it is; `received` is the state it started from, when another
    process changed the run row after that.
    """
    events = closed_events(answer)
    assert events[0] == {"event": "resume_state", "state": "restoring"}, events
    assert events[-1] == {"event": "resume_state", "state": "failed"}, events
    assert events[1:-1] in ([], [{"event": "run_started"}] if passed_the_claim else []), events
    stage = failed_at(answer)
    assert stage == ("continuation" if passed_the_claim else "snapshot_load"), stage
    assert completed(answer) is None, "a refused process returned a final response"
    assert answer["ddb_before"] == (before if received is None else received)["ddb"]
    assert answer["ddb_after"] == before["ddb"], "a refused process changed a row (a report pointer is one)"
    require(stored_objects(before), "the transport names no stored object; the comparison would be empty")
    assert stored_objects(answer["transport"]) == stored_objects(before), (
        "a refused process stored an object (a report is one)"
    )
    assert answer["invoked"] == [] and answer["model_calls"] == 0
    assert answer["new_training"] == answer["new_processing"] == answer["stops"] == []


def available_report(run_id, terminal):
    return [
        {"event": "prompt_report", "status": "available", "run_id": run_id, "found": True, "report": terminal}
    ]


def test_second_process_refused_at_the_claim_stores_no_report_and_the_first_report_is_read_back(
    monkeypatch, tmp_path
):
    """A second process on a row whose continuation recorded its start cannot tell a working process from a lost one.

    Its resume is refused at the claim. It must not store an end report or a report pointer: while the first
    process works that would present a running run as ended, and afterwards it would stand beside the first
    process's report.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            await original_precommit(state, monkeypatch)
            data = cloud_data(state, completed=True)
            key = "PROMPT_RUN#" + state.run_id
            # The first process recorded its start and is at work: a job is accepted, no report exists.
            working = child(data, tmp_path / "first-at-work", loss="after-gen")["transport"]
            row = working["ddb"][key]["record"]["S"]
            require('"invocation_state":"invoking"' in row, "the continuation was not invoking at the cut")
            require("report_checkpoint_ref" not in row, "a report existed before the first process finished")
            second = child(working, tmp_path / "second-while-first-works")
            refused_and_stored_nothing(second, working, passed_the_claim=False)
            assert [value.get("found") for value in second["report"]] == [False], second["report"]
            # The first process finished and stored its report; a second process arrives after that.
            first = child(data, tmp_path / "first-finished")
            terminal = completed(first)
            require(terminal is not None and FINAL_TEXT in terminal["response"]["message"], "no first report")
            require(
                first["report"] == available_report(state.run_id, terminal), "the first report was not stored"
            )
            late = child(first["transport"], tmp_path / "second-after-first-finished")
            refused_and_stored_nothing(late, first["transport"], passed_the_claim=False)
            assert late["report"] == first["report"], "the first process's report is not the one read back"
        finally:
            await close(state)

    asyncio.run(scenario())


def test_second_process_that_loses_the_start_write_stores_no_report_and_the_winner_report_is_read_back(
    monkeypatch, tmp_path
):
    """Two processes may both pass a claim that is still ready; only one start write can win.

    The process whose start write is refused ends with an error after its claim. It has started nothing, so it
    must not store an end report or a report pointer: the winner is at work on the same row.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            await original_precommit(state, monkeypatch)
            data = cloud_data(state, completed=True)
            key = "PROMPT_RUN#" + state.run_id
            claimed = child(data, tmp_path / "claimed", loss="after-claim")["transport"]
            row = claimed["ddb"][key]["record"]["S"]
            require('"invocation_state":"ready"' in row, "the claim was not ready at the cut")
            loser = child(claimed, tmp_path / "start-write-refused", stale_cas=True)
            # The claim of a ready row writes nothing; the one refused write is the start.
            bodies = [value["ExpressionAttributeValues"][":body"]["S"] for value in loser["rejected_cas"]]
            require(
                bodies and '"invocation_state":"invoking"' in bodies[0], "the start write was not refused"
            )
            assert len(bodies) == 1 and "report_checkpoint_ref" not in bodies[0], (
                "the process whose start write was refused tried to write a report pointer"
            )
            refused_and_stored_nothing(loser, claimed, passed_the_claim=True)
            assert [value.get("found") for value in loser["report"]] == [False], loser["report"]
            # The winner works on the row the loser left behind; its report is the one stored and read back.
            winner = child(loser["transport"], tmp_path / "winner")
            terminal = completed(winner)
            assert terminal is not None and FINAL_TEXT in terminal["response"]["message"]
            assert winner["report"] == available_report(state.run_id, terminal)
        finally:
            await close(state)

    asyncio.run(scenario())


def second_process_beside_a_started_one(monkeypatch, claimed, started_row, directory, moment):
    """A fresh process on a claimed run; it finds the run row started by another process at the named moment."""
    with monkeypatch.context() as patch:
        patch.setattr(cold_continuation, "PATH", PATH)
        return child({**claimed, STARTED_ROW: started_row, MOMENT: moment}, directory)


def test_second_process_that_finds_the_start_taken_by_another_process_stores_no_report_under_either_pointer(
    monkeypatch, tmp_path
):
    """Two live processes pass the same ready claim; one starts the run, and the other finds the row started.

    When the process that did not start the run handles its failure, the run row holds the start of the other
    one. That is the stored state in which the pointer of a worker that took over can be written, so the row
    alone would let this process keep an end report there while the other process works. It must keep none,
    under either pointer, and must write nothing. Two moments: the other start lands before this process starts
    its continuation, and it lands when this process sends its own start write, which the table then refuses.
    """

    async def scenario():
        state = setup(monkeypatch, tmp_path)
        try:
            await original_precommit(state, monkeypatch)
            data = cloud_data(state, completed=True)
            key = "PROMPT_RUN#" + state.run_id
            claimed = child(data, tmp_path / "claimed", loss="after-claim")["transport"]
            # The other process: it used the same claim, won the start write and is at work; no report exists.
            started = child(claimed, tmp_path / "other-at-work", loss="after-gen")["transport"]
            ready, invoking = (json.loads(value["ddb"][key]["record"]["S"]) for value in (claimed, started))
            require(
                ready["continuation"]["invocation_state"] == "ready", "the claim was not ready at the cut"
            )
            require(
                invoking["continuation"]["invocation_state"] == "invoking"
                and invoking["continuation"]["token"] == ready["continuation"]["token"],
                "the other process did not start the run from the same claim",
            )
            require(not [name for name in invoking if "report" in name], "a report existed at the cut")
            # What this process must leave as it is: all it received, with the other start on the run row.
            beside = {**claimed, "ddb": {**claimed["ddb"], key: started["ddb"][key]}}
            for moment, own_writes in ((BEFORE_THE_START, 0), (AT_THE_START_WRITE, 1)):
                late = second_process_beside_a_started_one(
                    monkeypatch, claimed, started["ddb"][key], tmp_path / moment, moment
                )
                # The other start landed once, on the row this process had claimed as ready.
                assert late["row_when_the_other_start_landed"] == [claimed["ddb"][key]], moment
                writes = late["run_row_writes"]
                bodies = [value["values"]["ExpressionAttributeValues"][":body"]["S"] for value in writes]
                assert len(bodies) == own_writes, (moment, "this process wrote the run row", bodies)
                # Its only write is its own start, and the table's own condition refused it.
                for value, body in zip(writes, bodies, strict=True):
                    written = json.loads(body)
                    assert value["refused"], (moment, "the table accepted a write of this process")
                    assert written["continuation"]["invocation_state"] == "invoking", (moment, body)
                    assert not [name for name in written if "report" in name], (
                        moment,
                        "this process tried to write a report pointer",
                    )
                refused_and_stored_nothing(late, beside, passed_the_claim=True, received=claimed)
                assert [value.get("found") for value in late["report"]] == [False], (moment, late["report"])
        finally:
            await close(state)

    asyncio.run(scenario())


async def beside_a_started_process(data, directory):
    """Entry point of a child of this file: one resume of a claimed run that another process starts meanwhile.

    The other start is the run row as that process's start write left it. It is put in place of the row this
    process claimed, either when this process enters its continuation or when its own start write arrives at
    the table; the table's own condition then decides that write.
    """
    from test_runtime_warm_model_continuation import _ACTUAL_ENGINE

    started_row, moment = data.pop(STARTED_ROW), data.pop(MOMENT)
    assert moment in (BEFORE_THE_START, AT_THE_START_WRITE)
    monkeypatch = pytest.MonkeyPatch()
    inert_runtime_setup.__wrapped__(monkeypatch)
    state = setup(monkeypatch, directory, captured=data)
    run_id = data["run_id"]
    key = "PROMPT_RUN#" + run_id
    initial = copy.deepcopy(state.ports.items)
    training, processing = len(state.native.calls), len(state.native.processing)
    landed, writes = [], []

    def the_other_start_lands():
        with state.ports.lock:
            landed.append(copy.deepcopy(state.ports.items[key]))
            state.ports.items[key] = copy.deepcopy(started_row)

    continue_claimed = _ACTUAL_ENGINE.continue_normal_completion
    update = state.ports.update_item

    def entered_continuation(engine):
        # The claim of this process returned; its continuation has not started.
        if moment == BEFORE_THE_START:
            the_other_start_lands()
        return continue_claimed(engine)

    def write(**values):
        if values["Key"]["job_name"]["S"] != key:
            return update(**values)
        if moment == AT_THE_START_WRITE and not landed:
            the_other_start_lands()
        writes.append({"values": copy.deepcopy(values), "refused": True})
        result = update(**values)
        writes[-1]["refused"] = False
        return result

    monkeypatch.setattr(_ACTUAL_ENGINE, "continue_normal_completion", entered_continuation)
    monkeypatch.setattr(state.ports, "update_item", write)

    async def request(action):
        return [event async for event in runtime.agent_invocation({"action": action, "run_id": run_id})]

    try:
        events = await asyncio.wait_for(request("resume_prompt_run"), REQUEST_WAIT_SECONDS)
        report = await asyncio.wait_for(request("get_prompt_report"), REQUEST_WAIT_SECONDS)
        return {
            "pid": os.getpid(),
            "events": events,
            "report": report,
            "row_when_the_other_start_landed": landed,
            "run_row_writes": writes,
            "loaded": state.loaded,
            "invoked": state.invoked,
            "new_training": state.native.calls[training:],
            "new_processing": list(state.native.processing.values())[processing:],
            "stops": state.native.stops,
            "ddb_before": initial,
            "ddb_after": copy.deepcopy(state.ports.items),
            "model_calls": state.model.calls,
            "transport": current_transport(state, data),
        }
    finally:
        await close(state)
        monkeypatch.undo()


async def read_in_a_fresh_process(data, directory):
    """Entry point of a child of this file: the read requests that DATA names, in order, in a fresh worker."""
    actions = data.pop(READS)
    assert actions and set(actions) <= {STATUS, REPORT}, actions
    monkeypatch = pytest.MonkeyPatch()
    inert_runtime_setup.__wrapped__(monkeypatch)
    state = setup(monkeypatch, directory, captured=data)
    initial = copy.deepcopy(state.ports.items)
    training, processing = len(state.native.calls), len(state.native.processing)

    async def request(action):
        return [
            event
            async for event in runtime.agent_invocation({"action": action, "run_id": data["run_id"]})
            if event.get("event") != "heartbeat"
        ]

    try:
        answers = [await asyncio.wait_for(request(action), REQUEST_WAIT_SECONDS) for action in actions]
        return {
            "pid": os.getpid(),
            "answers": answers,
            "loaded": state.loaded,
            "invoked": state.invoked,
            "new_training": state.native.calls[training:],
            "new_processing": list(state.native.processing.values())[processing:],
            "stops": state.native.stops,
            "ddb_before": initial,
            "ddb_after": copy.deepcopy(state.ports.items),
            "model_calls": state.model.calls,
            "transport": current_transport(state, data),
        }
    finally:
        await close(state)
        monkeypatch.undo()


if __name__ == "__main__":
    assert sys.argv[1] == "--cold-component" and sys.argv[3] == "current"
    raw = sys.stdin.buffer.read()
    assert hashlib.sha256(raw).hexdigest() == sys.argv[4]
    received = wire_decode(json.loads(raw))
    entry = read_in_a_fresh_process if READS in received else beside_a_started_process
    evidence = asyncio.run(entry(received, Path(sys.argv[2])))
    print(json.dumps(wire_encode(evidence), sort_keys=True, separators=(",", ":")))
