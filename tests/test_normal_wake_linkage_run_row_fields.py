"""Every field a run row can gain after its task checkpoint lies outside the wake function's linkage.

A run's own wake record is delivered only while the run row still has the linkage it had when the task checkpoint
was written. The wake function leaves a fixed set of bookkeeping fields out of that comparison. A field outside
the set that is written later would make the wake record undeliverable for the rest of the run; a run that
outlasts its first worker is woken by that record alone.

The fields a run row may carry are a closed set that the row's module enforces in two places: the loader that
every writer and the claim read the row through, and the pure row check behind its two re-reads. These tests ask
both as they are, on every state of the row after its task checkpoint that they admit: the row itself, claimed
and started, each without a report pointer and with the first worker's, and the started row also with the
pointer of the worker that took over. A field that either place admits on any of these rows and that the wake
function does not leave out fails here. DATA checks only: the loader reads each made-up row from a stand-in
table of one row; no job, no worker.

Reach of the search: a field is found when its name is a string constant of the loader's module and one of the
two places admits it, or refuses it for its value, on a row that differs from one of those rows in that one
field. A name that is built at run time, and a field that is admitted only together with a second field that
none of those rows carries, are not found here; the first worker loss tests check the fields of real rows.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import inspect
import re

import pytest

from amlas.async_callback import lambda_handler as callback_source
from amlas.control_plane import normal_run_checkpoint as checkpoint
from amlas.control_plane.campaign_state import CampaignStateCatalog

OPERATION = "c" * 64
RUN_ID = "6" * 32
SESSION = "7" * 64
TABLE_ID = "12345678-1234-4234-9234-00000000000a"
CORRELATION = "12345678-1234-4234-9234-00000000000b"
BUCKET = "declared-bucket"
ACCOUNT = "1234" * 3
CATALOG = CampaignStateCatalog(
    account_id=ACCOUNT,
    region="us-west-2",
    deployment_id="12345678-1234-4234-9234-00000000000e",
    deployment_prefix="declared",
    jobs_table="declared-training-jobs",
    execution_role_arn="arn:aws:iam::" + ACCOUNT + ":role/declared-runtime",
    execution_role_id="AROA" + "D" * 16,
)
ORIGINAL_REPORT = "report_checkpoint_ref"
RESUMED_REPORT = "resumed_report_checkpoint_ref"
# The refusal of a row whose set of fields is not one the module knows; both places use the same text.
UNKNOWN_FIELD = "ValueError: normal run owned record differs"
NOT_STORABLE = object()
ADMITTED = object()
FIELD_NAME = re.compile("[a-z][a-z0-9_]{0,63}")


@pytest.fixture(autouse=True)
def declared_session_bucket(monkeypatch):
    """The loader checks the place of the prepared checkpoint against the session bucket of the environment."""
    monkeypatch.setenv("AMLAS_SESSION_BUCKET", BUCKET)


def descriptor(name):
    return {
        "uri": "s3://" + BUCKET + "/declared/" + name + ".json",
        "version_id": "declared-version-" + name,
        "sha256": "b" * 64,
        "byte_count": 64,
        "format": "json",
    }


def prepared_descriptor():
    """A prepared checkpoint at the place the loader requires for this run."""
    place = "/sessions/" + CORRELATION + "/prompt-runs/" + RUN_ID + "/prepared-tasks/" + "b" * 64 + ".json"
    return {**descriptor("prepared"), "uri": "s3://" + BUCKET + place}


def task_row():
    """A made-up run row as it stands when its task checkpoint is written: the row a wake record is bound to."""
    return {
        "schema_version": 1,
        "logical_run_id": RUN_ID,
        "session_sha256": SESSION,
        "scope": dataclasses.asdict(CATALOG),
        "table_id": TABLE_ID,
        "private_store_correlation": CORRELATION,
        "admitted_prompt": "Declared prompt.",
        "history": [],
        "stage": "sft",
        "sft": {"native_job_name": "declared", "operation_digest": OPERATION},
        "prepared_checkpoint_ref": prepared_descriptor(),
        "task_checkpoint_ref": descriptor("task"),
    }


def continuation(state):
    return {
        "schema_version": 3,
        "epoch": 1 if state == "ready" else 2,
        "token": "d" * 32,
        "status": "consumed-ready",
        "operation_digest": OPERATION,
        "sdk_snapshot_sha256": "e" * 64,
        "invocation_state": state,
        "invocation_token": None if state == "ready" else "f" * 32,
    }


def starting_rows():
    """Every state of the row after its task checkpoint that the module admits, by name.

    The row itself, the row claimed and the row started; each without a report pointer and with the first
    worker's. A started row may also carry the pointer of the worker that took over, alone or beside the first
    worker's. A field can be added in any of these states.
    """
    rows = {}
    for state, extra in (
        ("at its task checkpoint", {}),
        ("claimed", {"continuation": continuation("ready")}),
        ("started", {"continuation": continuation("invoking")}),
    ):
        rows[state] = {**task_row(), **extra}
        rows[state + ", with the first worker's report"] = {
            **rows[state],
            ORIGINAL_REPORT: descriptor("report"),
        }
    for state in ("started", "started, with the first worker's report"):
        rows[state + ", with the report of the worker that took over"] = {
            **rows[state],
            RESUMED_REPORT: descriptor("resumed-report"),
        }
    return rows


# Values a later field could hold. A field whose own check refuses all of them is still found: the module then
# refuses the value, not the field.
SAMPLES = (
    descriptor("sample"),
    continuation("ready"),
    continuation("invoking"),
    "declared",
    1,
    True,
    [],
    {},
    None,
)


class OneRowTable:
    """A stand-in table that holds one run row; the loader reads the row from it as it reads a stored one."""

    def __init__(self, raw):
        self.raw = raw

    def get_item(self, **_request):
        return {
            "Item": {
                "job_name": {"S": "PROMPT_RUN#" + RUN_ID},
                "record": {"S": self.raw},
                "record_sha256": {"S": hashlib.sha256(self.raw.encode("utf-8")).hexdigest()},
            }
        }


def loader(raw):
    """The loader that every writer and the claim read the row through."""
    context = checkpoint.NormalRunContext(CATALOG, RUN_ID, SESSION)
    checkpoint._load(context, OneRowTable(raw), TABLE_ID, lambda: None)


def row_check(raw):
    """The pure row check behind the loader's two re-reads."""
    checkpoint._record_projection(raw)


# The two places that hold the closed set of a run row's fields.
PLACES = (("the loader", loader), ("the row check of the re-reads", row_check))


def verdicts(row):
    """What each of the two places says about one row: admitted, not storable, or its refusal text."""
    try:
        raw = checkpoint._canonical(row)
    except ValueError:
        return (NOT_STORABLE,) * len(PLACES)
    answers = []
    for _place, check in PLACES:
        try:
            check(raw)
        except Exception as error:
            answers.append(type(error).__name__ + ": " + str(error))
        else:
            answers.append(ADMITTED)
    return tuple(answers)


def known(verdict):
    """The place knows the field: it admitted the row, or refused it for another reason than an unknown field."""
    return verdict is not NOT_STORABLE and verdict != UNKNOWN_FIELD


def names_in_the_loader_source():
    """Every string constant of the loader's module that could be a field name."""
    tree = ast.parse(inspect.getsource(checkpoint))
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and type(node.value) is str and FIELD_NAME.fullmatch(node.value)
    }


def fields_a_row_can_gain_after_its_task_checkpoint():
    """Names that a place knows as a field of a run row and that the row at its task checkpoint does not carry.

    For each name: every starting row and sample value with which a place knows it, and what each place said.
    """
    found = {}
    rows = starting_rows()
    for name in sorted(names_in_the_loader_source() - set(task_row())):
        for state, base in rows.items():
            if name in base:
                continue
            for value in SAMPLES:
                said = verdicts({**base, name: copy.deepcopy(value)})
                if any(known(verdict) for verdict in said):
                    found.setdefault(name, []).append((state, value, said))
    return found


def test_the_rows_these_tests_start_from_are_accepted_by_both_places_and_by_the_wake_function():
    rows = starting_rows()
    assert len(rows) == 8
    for state, row in rows.items():
        assert verdicts(row) == (ADMITTED,) * len(PLACES), state
        callback_source._normal_stream_linkage(row)
    # The pointer of the worker that took over belongs to a started row only; the other states are not rows.
    for state in ("at its task checkpoint", "claimed"):
        for said in verdicts({**rows[state], RESUMED_REPORT: descriptor("resumed-report")}):
            assert said is not ADMITTED and known(said), state
    # A name the module does not know is refused as an unknown field, by both places, on every starting row and
    # whatever its value.
    for state, row in rows.items():
        for value in SAMPLES:
            assert verdicts({**row, "declared_unknown_field": value}) == (UNKNOWN_FIELD,) * len(PLACES), state


def test_every_field_a_run_row_can_gain_after_its_task_checkpoint_is_outside_the_wake_linkage():
    later = fields_a_row_can_gain_after_its_task_checkpoint()
    # The fields that exist today are found through each place alone; a search that finds nothing through one
    # of them would guard nothing there.
    for index, (place, _check) in enumerate(PLACES):
        through = {name for name, tries in later.items() if any(known(said[index]) for _s, _v, said in tries)}
        assert {"continuation", ORIGINAL_REPORT, RESUMED_REPORT} <= through, (place, sorted(through))
    rows = starting_rows()
    bound = set()
    for name, tries in later.items():
        # Every starting row on which a place admits the field. A field that no sample value satisfies is
        # tried where a place refused it for its value.
        admitted = [attempt for attempt in tries if ADMITTED in attempt[2]]
        for state, value, _said in admitted or tries:
            row = rows[state]
            with_field = callback_source._normal_stream_linkage({**row, name: copy.deepcopy(value)})
            if with_field != callback_source._normal_stream_linkage(row):
                bound.add(name + " (on the row " + state + ")")
    assert sorted(bound) == [], (
        "a run row can gain a field that the wake function's linkage does not leave out: "
        + repr(sorted(bound))
        + ". Once such a field is written, the run's own wake record is refused for the rest of the run. Add the "
        "field to the bookkeeping fields of the linkage; if it is written before the task checkpoint, add it to "
        "the row these tests start from."
    )


def test_the_wake_linkage_binds_every_field_of_the_row_at_its_task_checkpoint_except_its_history():
    plain = callback_source._normal_stream_linkage(task_row())
    changed = {
        "logical_run_id": "9" * 32,
        "session_sha256": "8" * 64,
        "scope": {"account_id": "other"},
        "table_id": "12345678-1234-4234-9234-00000000000c",
        "private_store_correlation": "12345678-1234-4234-9234-00000000000d",
        "admitted_prompt": "Another prompt.",
        "sft": {"native_job_name": "other", "operation_digest": OPERATION},
        "prepared_checkpoint_ref": descriptor("other-prepared"),
        "task_checkpoint_ref": descriptor("other-task"),
    }
    # schema_version and stage have one accepted value each; the linkage refuses any other.
    assert set(changed) | {"schema_version", "stage", "history"} == set(task_row())
    for name, value in (("schema_version", 2), ("stage", "enrolled")):
        with pytest.raises(ValueError):
            callback_source._normal_stream_linkage({**task_row(), name: value})
    for name, value in changed.items():
        assert callback_source._normal_stream_linkage({**task_row(), name: value}) != plain, name
    assert callback_source._normal_stream_linkage({**task_row(), "history": [{"role": "user"}]}) == plain
