"""Hosted test parts: the committed durations file plans this tree's own collection into eight full parts."""

import json
import os
import re
import subprocess  # nosec B404 - runs this interpreter's own pytest collection with a fixed argv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARD_DIR = ROOT / "scripts" / "ci_shard"
sys.path.insert(0, str(SHARD_DIR))

import full_ci_shard_plan as shard_plan  # noqa: E402

DURATIONS = SHARD_DIR / "shard-durations.json"
PARTS = 8
UNKNOWN_ID = "tests/test_a_module_the_durations_file_does_not_know.py::test_added_later"


def _tree_collection():
    """The node ids of this tree, read from the same collection output that the hosted plan step reads."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "AMLAS_CI"))}
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(  # nosec B603 - fixed argv, no shell
        [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return shard_plan.parse_collection_log(proc.stdout)


def _require_exact_cover(plan, ids, path):
    """Every id lands in exactly one part, no part is empty, and the plan passes the checks of parts and merger."""
    assert plan["n"] == PARTS
    assert plan["ids"] == ids
    path.write_bytes(shard_plan.plan_bytes(plan))
    loaded = shard_plan.load_plan(path, expected_sha256=shard_plan.plan_sha256(plan))
    assigned = [shard_plan.assigned_ids(loaded, index) for index in range(PARTS)]
    assert all(assigned), "no part is empty"
    assert sum(len(part) for part in assigned) == len(ids)
    assert sorted(nodeid for part in assigned for nodeid in part) == sorted(ids)


def test_the_committed_durations_plan_this_tree_into_eight_full_parts(tmp_path):
    raw = DURATIONS.read_bytes()
    asset = json.loads(raw)
    assert asset["schema"] == shard_plan.DURATIONS_SCHEMA
    assert shard_plan.asset_bytes(asset) == raw, (
        "the file is the canonical output of the plan tool's durations command"
    )
    ids = _tree_collection()
    assert ids and len(set(ids)) == len(ids)
    pin = shard_plan.sha256_bytes(raw)
    plan = shard_plan.build_plan(ids, asset, PARTS, durations_sha256=pin)
    _require_exact_cover(plan, ids, tmp_path / "plan.json")

    assert shard_plan.module_of(UNKNOWN_ID) not in asset["modules"]
    assert UNKNOWN_ID not in ids
    longer = [*ids, UNKNOWN_ID]
    plan = shard_plan.build_plan(longer, asset, PARTS, durations_sha256=pin)
    _require_exact_cover(plan, longer, tmp_path / "plan-with-an-unknown-id.json")
    assert plan["shard_of"][-1] in range(PARTS), (
        "an id the durations file does not know still lands in a part"
    )


# Absolute paths that are named test data in a test id, the same on every machine; every other absolute path is
# refused.
NAMED_TEST_DATA_PATHS = ("/etc/passwd",)


def _checkout_paths(name):
    """The absolute paths in a test name that are not named test data, such as one machine's checkout path."""
    return [
        found for found in re.findall(r"(?<![\w.])/[^\[\]\s,]*", name) if found not in NAMED_TEST_DATA_PATHS
    ]


def test_the_durations_file_holds_no_checkout_path():
    """A test id that holds the path of one machine's checkout gets another id on every other machine."""
    checkout_id = "test_x[/work/src/amlas/control_plane/a.py-name]"
    assert _checkout_paths(checkout_id) == ["/work/src/amlas/control_plane/a.py-name"]
    assert _checkout_paths("test_x[src/amlas/control_plane/a.py-name]") == []
    assert _checkout_paths("test_x[/etc/passwd]") == [], (
        "a path that is test data and no checkout path stays allowed"
    )
    root_file = "test_x[/work/amlas/pyproject.toml]"
    assert _checkout_paths(root_file) == ["/work/amlas/pyproject.toml"], (
        "a root-level file of a checkout is a checkout path"
    )
    assert _checkout_paths("test_x[/work/amlas]") == ["/work/amlas"], (
        "the checkout root itself is a checkout path"
    )
    asset = json.loads(DURATIONS.read_bytes())
    held = [
        f"{module}::{name}"
        for module, entry in asset["modules"].items()
        for name in entry["tests"]
        if _checkout_paths(name)
    ]
    assert held == [], f"test ids with a checkout path: {held}"


def test_the_durations_file_holds_test_ids_and_seconds_only():
    asset = json.loads(DURATIONS.read_bytes())
    assert sorted(asset) == ["collected", "detail_seconds", "modules", "schema", "source_junit_sha256"]
    assert re.fullmatch(r"[0-9a-f]{64}", asset["source_junit_sha256"])
    assert asset["detail_seconds"] == shard_plan.DETAIL_SECONDS
    assert asset["collected"] == sum(entry["count"] for entry in asset["modules"].values())
    for module, entry in asset["modules"].items():
        assert re.fullmatch(r"tests/test_[A-Za-z0-9_]+\.py", module), module
        assert sorted(entry) == ["count", "tests", "total"], module
        assert type(entry["count"]) is int and entry["count"] >= len(entry["tests"]) and entry["count"] > 0
        assert type(entry["total"]) is float and entry["total"] >= 0.0
        for name, seconds in entry["tests"].items():
            assert re.fullmatch(r"[\x20-\x7e]+", name), f"{module}::{name!r}"
            assert type(seconds) is float and seconds >= shard_plan.DETAIL_SECONDS
