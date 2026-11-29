"""Journal records on the readiness stream are verified and never selected.

The stream function fails its call on purpose while a selected record cannot be delivered yet, so
that the event source mapping sends the record again. That stays for the run's own wake record (the
TASK publication on the run row), the only stream record that wakes a run.

A change of a job's journal row is not readiness. Its images are still verified, so a malformed
journal image fails the call as before. A well-formed one is not selected, whatever its revision,
its state, its job or the state of the run: it answers ``ignored`` like every record the function
does not select. No client is set up, no row is read and the runtime is not asked.

Before this, a journal record was selected for a delivery. Once its row had moved to a later
revision, or when its job had no wake route row (a reload), it failed at every delivery and held
the later records of its part of the stream, which could include the run's own wake record.

The rows are the ones the product writes in the cold-restore fixture (journal, route, run row,
terminal hint); other revisions, states and the second job are made up here from that journal row.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import uuid
from contextlib import contextmanager

import pytest
from test_normal_wake_stream_transition import (
    ROUTE_NAMESPACE,
    _deliver_stream,
    _fresh_actual_task_stream,
    _stream_record,
)
from test_runtime_prompt_entry import inert_runtime_setup as inert_runtime_setup

from amlas.async_callback import lambda_handler as callback_source

FAILURE = r"^normal readiness delivery unresolved$"
# (qualifications, DescribeTable, GetItem) of a call that selects no record.
NO_READ = (0, 0, 0)


def _image(item):
    """A journal row as the stream delivers it: the opaque binary field arrives as base64 text."""
    image = copy.deepcopy(item)
    blob = image["private_record"]["B"]
    if type(blob) is not str:
        image["private_record"] = {"B": base64.b64encode(bytes(blob)).decode("ascii")}
    return image


def _at(item, revision, state="CREATE_ATTEMPTED", status="PENDING", **fields):
    """The journal row at another revision; the product writes 0 RESERVED, 1 and 2 CREATE_ATTEMPTED."""
    row = copy.deepcopy(item)
    row["record_revision"] = {"N": str(revision)}
    row["record_state"] = {"S": state}
    row["status"] = {"S": status}
    for name, value in fields.items():
        row[name] = {"S": value}
    return row


def _journal_record(case, old, new, event_id):
    """One stream record of a journal row; without an old image it is the row's INSERT."""
    present = new if old is None else old
    record = _stream_record(case.route["region"], case.stream_arn, _image(present), _image(new))
    if old is None:
        record["eventName"] = "INSERT"
        record["dynamodb"].pop("OldImage")
    record["eventID"] = event_id
    return record


def _journal_row(case):
    with case.state.ports.lock:
        journal = copy.deepcopy(case.state.ports.items[case.original.id])
    # The fixture's fine-tune job was accepted: the product wrote revisions 0 to 3 of this row.
    assert journal["record_kind"] == {"S": "amlas-private-sft-operation-v1"}
    assert journal["record_revision"] == {"N": "3"}
    assert (journal["record_state"], journal["status"]) == ({"S": "ACCEPTED"}, {"S": "RUNNING"})
    return journal


def _second_job(case, journal):
    """A second job of the same journal kind in the same run, as a reload is: no wake route row."""
    name = case.original.id[:-12] + "0a1b2c3d4e5f"
    assert name != case.original.id and len(name) == len(case.original.id)
    row = copy.deepcopy(journal)
    row["job_name"] = {"S": name}
    row["operation_digest"] = {"S": hashlib.sha256(b"declared second operation of the run").hexdigest()}
    with case.state.ports.lock:
        assert name not in case.state.ports.items
        assert ROUTE_NAMESPACE + name not in case.state.ports.items
        case.state.ports.items[name] = copy.deepcopy(row)
    return row


def _rows(case):
    with case.state.ports.lock:
        return copy.deepcopy(case.state.ports.items)


@contextmanager
def _remote_calls(case):
    """Counts (qualifications, DescribeTable, GetItem) of the deliveries inside the block."""
    counts = {"get_item": 0, "describe_table": 0}
    actual_get, actual_describe = case.ddb.get_item, case.ddb.describe_table

    def get_item(**kwargs):
        counts["get_item"] += 1
        return actual_get(**kwargs)

    def describe_table(**kwargs):
        counts["describe_table"] += 1
        return actual_describe(**kwargs)

    seen = []
    qualifications = len(case.qualifier.calls)
    case.ddb.get_item, case.ddb.describe_table = get_item, describe_table
    try:
        yield seen
    finally:
        case.ddb.get_item, case.ddb.describe_table = actual_get, actual_describe
        seen.append(
            (len(case.qualifier.calls) - qualifications, counts["describe_table"], counts["get_item"])
        )


def _ignored(result):
    return (
        result["statusCode"] == 200
        and result["delivery_status"] == "ignored"
        and "run_id" not in result
        and "operation_digest" not in result
    )


def _assert_resume_request(case, invocation):
    assert invocation["runtimeSessionId"] == case.route["transport_session_id"]
    assert json.loads(invocation["payload"]) == {"action": "resume_prompt_run", "run_id": case.context.run_id}


def _journal_shapes(case, journal, other):
    """Every journal record of a run's jobs, with the rows as they stand when the record is read.

    Each entry: label, old image (None for an INSERT), new image, rows written first, rows removed first.
    """
    job, route_key, hint_key = case.original.id, case.route_item["job_name"]["S"], case.hint_key
    digest = hashlib.sha256(b"declared other operation").hexdigest()
    session = str(uuid.UUID(int=0x1234567812344234923400000000DD01))
    attempted = _at(journal, 2)
    rejected = _at(journal, 3, "REJECTED", "SUBMISSION_REJECTED")
    ambiguous = _at(journal, 3, "AMBIGUOUS", "SUBMISSION_AMBIGUOUS")
    return (
        # The fine-tune job's earlier records, once its row holds revision 3.
        ("earlier_revision_1", _at(journal, 0, "RESERVED"), _at(journal, 1), {}, ()),
        ("earlier_revision_2", _at(journal, 1), attempted, {}, ()),
        ("insert_at_revision_1", None, _at(journal, 1), {}, ()),
        # Its last record, equal to the row: after the job's end, while the job runs, without a route.
        ("accepted_job_ended", attempted, journal, {}, ()),
        ("accepted_job_running", attempted, journal, {}, (hint_key,)),
        ("accepted_without_a_route", attempted, journal, {}, (route_key,)),
        # A second job of the run, as a reload is.
        ("second_job_last_record", _at(other, 2), other, {}, ()),
        ("second_job_earlier_record", _at(other, 0, "RESERVED"), _at(other, 1), {}, ()),
        # A create that was refused or stayed unclear: no job reaches an end, so no terminal hint comes.
        ("rejected_create", attempted, rejected, {job: rejected}, (hint_key,)),
        ("ambiguous_create", attempted, ambiguous, {job: ambiguous}, (hint_key,)),
        # A row that stayed at the attempt while its job ran and ended.
        ("left_at_the_attempt", _at(journal, 1), attempted, {job: attempted}, ()),
        # Records that do not fit their row.
        ("record_ahead_of_its_row", journal, _at(journal, 4, "ACCEPTED", "RUNNING"), {}, ()),
        ("row_absent", attempted, journal, {}, (job,)),
        (
            "other_operation",
            _at(journal, 1, operation_digest=digest),
            _at(journal, 2, operation_digest=digest),
            {},
            (),
        ),
        (
            "other_session",
            _at(journal, 1, runtime_session_id=session),
            _at(journal, 2, runtime_session_id=session),
            {},
            (),
        ),
    )


def test_journal_record_is_ignored_without_a_read_or_a_runtime_call(monkeypatch, tmp_path):
    """No journal record is selected: not a superseded one, not a current one, not a reload's."""

    async def scenario():
        async with _fresh_actual_task_stream(monkeypatch, tmp_path) as case:
            journal = _journal_row(case)
            other = _second_job(case, journal)
            ports, start = case.state.ports, _rows(case)
            unexpected = []
            for label, old, new, written, removed in _journal_shapes(case, journal, other):
                with ports.lock:
                    ports.items.clear()
                    ports.items.update(copy.deepcopy(start))
                    ports.items.update(copy.deepcopy(written))
                    for key in removed:
                        ports.items.pop(key)
                record = _journal_record(case, old, new, "declared-journal-" + label)
                # Two runtime states, then a second delivery with a lost qualification: the same answer.
                for state, qualified in (("continuing", True), ("restoring", True), ("continuing", False)):
                    case.runtime.resume_state, case.qualifier.valid = state, qualified
                    asked, rows = len(case.runtime.calls), _rows(case)
                    with _remote_calls(case) as seen:
                        try:
                            result = _deliver_stream(case, [copy.deepcopy(record)])
                            answer = "ignored" if _ignored(result) else json.dumps(result, sort_keys=True)
                        except RuntimeError as error:
                            answer = "the call failed: " + str(error)
                    observed = (answer, seen[0], len(case.runtime.calls) - asked, _rows(case) == rows)
                    if observed != ("ignored", NO_READ, 0, True):
                        unexpected.append((label, state, qualified, observed))
                case.qualifier.valid = True
            assert unexpected == []

    asyncio.run(scenario())


def test_journal_record_never_reaches_the_native_setup_of_the_deployed_entry(monkeypatch, tmp_path):
    """Without injected ports the entry sets up its own clients only for a record it selected."""

    async def scenario():
        async with _fresh_actual_task_stream(monkeypatch, tmp_path) as case:
            journal = _journal_row(case)
            other = _second_job(case, journal)
            last = _journal_record(case, _at(journal, 2), journal, "declared-journal-revision-3")
            earlier = _journal_record(
                case, _at(journal, 0, "RESERVED"), _at(journal, 1), "declared-journal-revision-1"
            )
            reload_record = _journal_record(case, _at(other, 2), other, "declared-second-job-revision-3")
            rows, baseline = _rows(case), len(case.runtime.calls)
            setups = []

            def native_setup():
                setups.append("entered")
                raise callback_source.CallbackQualificationError("declared: no native provider in this test")

            monkeypatch.setattr(callback_source, "_normal_callback_bootstrap", native_setup)

            def deliver(*records):
                return callback_source.handler({"Records": [copy.deepcopy(record) for record in records]})

            for batch in ((last,), (earlier,), (reload_record,), (earlier, last, reload_record)):
                assert _ignored(deliver(*batch)), batch
            assert setups == []

            # The run's own wake record is selected: the entry sets up its clients for it, alone and
            # behind journal records, and a setup that fails still fails the call.
            for count, batch in enumerate(((case.record,), (earlier, last, case.record)), start=1):
                with pytest.raises(RuntimeError, match=FAILURE):
                    deliver(*batch)
                assert setups == ["entered"] * count
            assert len(case.runtime.calls) == baseline and _rows(case) == rows

    asyncio.run(scenario())


def test_malformed_journal_image_still_fails_the_call(monkeypatch, tmp_path):
    """Unchanged: the images of a journal row are verified before the record is left unselected."""

    async def scenario():
        async with _fresh_actual_task_stream(monkeypatch, tmp_path) as case:
            journal = _journal_row(case)
            rows, baseline = _rows(case), len(case.runtime.calls)
            case.runtime.resume_state = "continuing"
            setups = []

            def native_setup():
                setups.append("entered")
                raise callback_source.CallbackQualificationError("declared: no native provider in this test")

            for fault in ("new_image", "old_image"):
                record = _journal_record(case, _at(journal, 2), journal, "declared-journal-malformed")
                image = record["dynamodb"]["NewImage" if fault == "new_image" else "OldImage"]
                image["declared_other_attribute"] = {"S": "declared"}
                # Alone, and ahead of the run's own wake record: the whole call fails before any read.
                for batch in ([record], [record, case.record], [case.record, record]):
                    for _ in range(2):
                        with _remote_calls(case) as seen:
                            with pytest.raises(RuntimeError, match=FAILURE):
                                _deliver_stream(case, copy.deepcopy(batch))
                        assert seen == [NO_READ], fault
                    assert len(case.runtime.calls) == baseline, fault
                # The deployed entry refuses it as well, before it sets up a client.
                with monkeypatch.context() as patch:
                    patch.setattr(callback_source, "_normal_callback_bootstrap", native_setup)
                    with pytest.raises(RuntimeError, match=FAILURE):
                        callback_source.handler({"Records": [copy.deepcopy(record)]})
                assert setups == [], fault
            assert _rows(case) == rows and case.qualifier.valid is True

    asyncio.run(scenario())


def test_run_wake_record_keeps_its_retries_and_its_acknowledgement(monkeypatch, tmp_path):
    """The TASK record: selected, sent again while the job runs and until the run continues."""

    async def scenario():
        async with _fresh_actual_task_stream(monkeypatch, tmp_path) as case:
            ports, route_key = case.state.ports, case.route_item["job_name"]["S"]
            rows, baseline = _rows(case), len(case.runtime.calls)
            case.runtime.resume_state = "continuing"

            candidate = callback_source._normal_readiness_candidate(copy.deepcopy(case.record))
            assert candidate is not None and candidate["key"] == case.run_key
            assert "task" in candidate and "journal" not in candidate

            # The job still runs (no terminal hint); a missing route never ends this record either.
            for key in (case.hint_key, route_key):
                with ports.lock:
                    held = ports.items.pop(key)
                with pytest.raises(RuntimeError, match=FAILURE):
                    _deliver_stream(case, [copy.deepcopy(case.record)])
                assert len(case.runtime.calls) == baseline
                with ports.lock:
                    ports.items[key] = held

            outcomes = []
            states = ("original_active", "restoring", "failed_transient", "failed", "continuing", "completed")
            for state in states:
                case.runtime.resume_state = state
                try:
                    outcomes.append(_deliver_stream(case, [copy.deepcopy(case.record)])["delivery_status"])
                except RuntimeError:
                    outcomes.append("retry")
            assert outcomes == ["retry", "retry", "retry", "retry", "delivered", "delivered"]
            assert len(case.runtime.calls) == baseline + len(states)
            for invocation in case.runtime.calls[baseline:]:
                _assert_resume_request(case, invocation)
            assert _rows(case) == rows

    asyncio.run(scenario())


def test_batch_with_journal_records_and_the_run_wake_record(monkeypatch, tmp_path):
    """A journal record neither stops the batch, nor asks the runtime, nor acknowledges the wake record."""

    async def scenario():
        async with _fresh_actual_task_stream(monkeypatch, tmp_path) as case:
            journal = _journal_row(case)
            other = _second_job(case, journal)
            earlier = _journal_record(case, _at(journal, 1), _at(journal, 2), "declared-journal-revision-2")
            last = _journal_record(case, _at(journal, 2), journal, "declared-journal-revision-3")
            reload_record = _journal_record(case, _at(other, 2), other, "declared-second-job-revision-3")
            hint = copy.deepcopy(case.retained_hint)
            unselected = _stream_record(case.route["region"], case.stream_arn, hint, hint)
            unselected["eventID"] = "declared-unselected-row"
            rows = _rows(case)

            def deliver(*records):
                return _deliver_stream(case, [copy.deepcopy(record) for record in records])

            def asked():
                return len(case.runtime.calls)

            # What one delivery of the run's wake record costs when it stands alone.
            case.runtime.resume_state = "continuing"
            with _remote_calls(case) as alone:
                assert deliver(case.record)["delivery_status"] == "delivered"
            assert alone != [NO_READ]

            # Every order in which the wake record meets journal records: delivered once, at that cost.
            for batch in (
                (earlier, case.record),
                (case.record, last),
                (last, case.record),
                (reload_record, earlier, case.record, unselected),
                (earlier, last, case.record, reload_record),
            ):
                before = asked()
                with _remote_calls(case) as seen:
                    result = deliver(*batch)
                assert result["statusCode"] == 200 and result["delivery_status"] == "delivered"
                assert result["run_id"] == case.context.run_id
                assert asked() == before + 1 and seen == alone
                _assert_resume_request(case, case.runtime.calls[-1])

            # Only journal and unselected records: ignored, nothing is read, the runtime is not asked.
            for batch in (
                (earlier,),
                (last,),
                (last, reload_record),
                (unselected, reload_record, earlier, last),
            ):
                before = asked()
                with _remote_calls(case) as seen:
                    assert _ignored(deliver(*batch))
                assert asked() == before and seen == [NO_READ]

            # The first worker is still active, or the runtime restores: the wake record behind or
            # ahead of a journal record is asked once, and the batch is not acknowledged for it.
            for state in ("original_active", "restoring"):
                case.runtime.resume_state = state
                for batch in (
                    (last, case.record),
                    (case.record, last),
                    (reload_record, earlier, case.record),
                ):
                    before = asked()
                    with pytest.raises(RuntimeError, match=FAILURE):
                        deliver(*batch)
                    assert asked() == before + 1
                    _assert_resume_request(case, case.runtime.calls[-1])
            # The same batch is acknowledged once the run continues.
            case.runtime.resume_state = "continuing"
            before = asked()
            assert deliver(last, case.record)["delivery_status"] == "delivered"
            assert asked() == before + 1

            # The job still runs (no terminal hint): the wake record is not acknowledged, nobody is asked.
            with case.state.ports.lock:
                case.state.ports.items.pop(case.hint_key)
            before = asked()
            for batch in ((last, case.record), (case.record, earlier)):
                with pytest.raises(RuntimeError, match=FAILURE):
                    deliver(*batch)
            assert asked() == before
            with case.state.ports.lock:
                case.state.ports.items[case.hint_key] = hint
            assert _rows(case) == rows

    asyncio.run(scenario())


def _made_up_row(revision, state="CREATE_ATTEMPTED", status="PENDING", **changes):
    row = {
        "job_name": {"S": "declared-sft-0123456789abcdef01"},
        "runtime_session_id": {"S": "12345678-1234-4234-9234-00000000dd02"},
        "record_kind": {"S": "amlas-private-sft-operation-v1"},
        "operation_digest": {"S": hashlib.sha256(b"declared operation").hexdigest()},
        "record_revision": {"N": str(revision)},
        "record_state": {"S": state},
        "status": {"S": status},
        "private_record": {"B": base64.b64encode(b"declared opaque record").decode("ascii")},
    }
    row.update(changes)
    return row


def _made_up_record(old, new):
    record = {
        "eventID": "declared-made-up-journal-record",
        "eventName": "INSERT" if old is None else "MODIFY",
        "eventSource": "aws:dynamodb",
        "dynamodb": {
            "Keys": {"job_name": copy.deepcopy(new["job_name"])},
            "NewImage": copy.deepcopy(new),
            "StreamViewType": "NEW_AND_OLD_IMAGES",
        },
    }
    if old is not None:
        record["dynamodb"]["OldImage"] = copy.deepcopy(old)
    return record


_OTHER_OPERATION = {"S": hashlib.sha256(b"declared other operation").hexdigest()}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (None, _made_up_row(0, "RESERVED")),
        (None, _made_up_row(1)),
        (_made_up_row(0, "RESERVED"), _made_up_row(1)),
        (_made_up_row(1), _made_up_row(2)),
        (_made_up_row(2), _made_up_row(3, "ACCEPTED", "RUNNING")),
        (_made_up_row(2), _made_up_row(3, "AMBIGUOUS", "SUBMISSION_AMBIGUOUS")),
        (_made_up_row(2), _made_up_row(3, "REJECTED", "SUBMISSION_REJECTED")),
        (_made_up_row(3, "AMBIGUOUS", "SUBMISSION_AMBIGUOUS"), _made_up_row(4, "ACCEPTED", "RUNNING")),
        # Revisions are decimal text of any length.
        (_made_up_row(9), _made_up_row(10)),
        (_made_up_row(2), _made_up_row(2, operation_digest=_OTHER_OPERATION)),
        (_made_up_row(3, "ACCEPTED", "RUNNING"), _made_up_row(3, "ACCEPTED", "COMPLETED")),
    ],
    ids=[
        "insert_at_revision_0",
        "insert_at_revision_1",
        "create_attempted",
        "snapshot_attached",
        "accepted",
        "ambiguous",
        "rejected",
        "ambiguous_then_accepted",
        "nine_to_ten",
        "same_revision_other_operation",
        "same_revision_other_status",
    ],
)
def test_selection_never_returns_a_journal_record(old, new):
    assert callback_source._normal_readiness_candidate(_made_up_record(old, new)) is None


def _without(row, name):
    return {key: value for key, value in row.items() if key != name}


_ACCEPTED = _made_up_row(3, "ACCEPTED", "RUNNING")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (_made_up_row(2), _without(_ACCEPTED, "status")),
        (_made_up_row(2), {**_ACCEPTED, "declared_other_attribute": {"S": "declared"}}),
        (_made_up_row(2), {**_ACCEPTED, "record_revision": {"S": "3"}}),
        (_made_up_row(2), {**_ACCEPTED, "record_revision": {"N": "03"}}),
        (_made_up_row(2), {**_ACCEPTED, "runtime_session_id": {"S": "declared-not-a-session"}}),
        (_made_up_row(2), {**_ACCEPTED, "operation_digest": {"S": "declared-not-a-digest"}}),
        (_made_up_row(2), {**_ACCEPTED, "record_state": {"N": "1"}}),
        (_made_up_row(2), {**_ACCEPTED, "private_record": {"B": ""}}),
        (None, _without(_made_up_row(0, "RESERVED"), "private_record")),
        (_without(_made_up_row(2), "record_state"), _ACCEPTED),
        ({**_made_up_row(2), "record_kind": {"S": "declared-other-kind"}}, _ACCEPTED),
        ({**_made_up_row(2), "record_revision": {"N": "-1"}}, _ACCEPTED),
    ],
    ids=[
        "new_image_without_a_field",
        "new_image_with_another_attribute",
        "new_revision_as_text",
        "new_revision_with_a_leading_zero",
        "new_session_not_a_session",
        "new_digest_not_a_digest",
        "new_state_not_text",
        "new_opaque_record_empty",
        "insert_without_the_opaque_record",
        "old_image_without_a_field",
        "old_image_of_another_kind",
        "old_revision_negative",
    ],
)
def test_selection_still_refuses_a_malformed_journal_image(old, new):
    with pytest.raises(ValueError):
        callback_source._normal_readiness_candidate(_made_up_record(old, new))
