"""Hosted test parts: the tool plans from one collection, runs each part once and passes every refusal on."""

import copy
import json
import os
import shutil
import subprocess  # nosec B404 - runs the tool under test and its pytest children with fixed argv
import sys
import xml.etree.ElementTree as ET  # nosec B405 - edits the JUnit files that the test's own pytest children wrote
from pathlib import Path

import pytest

SHARD_DIR = Path(__file__).resolve().parents[1] / "scripts" / "ci_shard"
sys.path.insert(0, str(SHARD_DIR))

import full_ci_shard_plan as shard_plan  # noqa: E402
import hosted_parts  # noqa: E402

TOOL = SHARD_DIR / "hosted_parts.py"
# The command that both pipeline files hand to the tool after "--".
PYTEST_COMMAND = ["python", "-m", "pytest", "-q", "tests"]
SUITE = {
    "tests/test_alpha.py": (
        "import pytest\n\n\n"
        "def test_one():\n    assert True\n\n\n"
        "@pytest.mark.parametrize('value', ['a', 'b'])\n"
        "def test_param(value):\n    assert value\n"
    ),
    "tests/test_beta.py": (
        "import pytest\n\n\n"
        "class TestBeta:\n"
        "    def test_x(self):\n        assert True\n\n"
        "    @pytest.mark.skip(reason='fixture skip')\n"
        "    def test_skipped(self):\n        raise AssertionError\n\n\n"
        "def test_tail():\n    assert True\n"
    ),
    "tests/test_gamma.py": "def test_g():\n    assert True\n",
}
FAILING_MODULE = {
    "tests/test_delta.py": "def test_fails():\n    raise AssertionError('expected by the test')\n"
}
CLEAN_CHECKOUT_MODULE = {
    "tests/test_epsilon.py": (
        "import os\n\n\n"
        "def test_no_report_lies_in_the_checkout_during_the_run():\n"
        "    assert [name for name in sorted(os.listdir('.')) if not name.startswith('.')] == ['tests']\n"
    )
}
REPORT_FILES = [
    "execution-collection.metadata.json",
    "junit.xml",
    "pytest.exit",
    "pytest.log",
    "shard-report.json",
]
PLAN_FILES = ["collection.log", "collection.metadata.json", "shard-plan.json", "shard-plan.sha256"]
MERGED_FILES = [
    "full-pytest.xml",
    "pytest.log",
    "pytest.exit",
    "execution-collection.metadata.json",
    "shards.metadata.json",
]


class Checkout:
    """A small suite in its own folder, the tool started the way a pipeline step starts it."""

    def __init__(self, base, suite=None):
        self.base = Path(base)
        self.root = self.base / "checkout"
        for name, text in (suite or SUITE).items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.durations = self.base / "durations.json"
        asset = {"schema": shard_plan.DURATIONS_SCHEMA, "detail_seconds": 1.0, "modules": {}}
        self.durations.write_bytes(shard_plan.asset_bytes(asset))
        temp = self.base / "tmp"
        temp.mkdir()
        self.environment = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "AMLAS_CI"))}
        self.environment.update(PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(temp))

    def tool(self, *arguments):
        return subprocess.run(  # nosec B603 - fixed argv, no shell
            [sys.executable, "-B", str(TOOL), *map(str, arguments)],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )

    def plan(self, out, parts=2, nonce="run-1", command=PYTEST_COMMAND, durations=None):
        chosen = durations or self.durations
        return self.tool(
            "plan", "--parts", parts, "--nonce", nonce, "--durations", chosen, "--out", out, "--", *command
        )

    def part(self, plan_dir, index, report_dir=None, command=PYTEST_COMMAND):
        return self.tool(
            "part",
            "--index",
            index,
            "--plan-dir",
            plan_dir,
            "--report-dir",
            report_dir or plan_dir,
            "--",
            *command,
        )

    def merge(self, run_dir, parts=2):
        return self.tool("merge", "--parts", parts, "--run-dir", run_dir)

    def collected(self):
        proc = subprocess.run(  # nosec B603 - fixed argv, no shell
            [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return shard_plan.parse_collection_log(proc.stdout)


def _plan_of(run_dir):
    pin = (run_dir / "shard-plan.sha256").read_text().strip()
    return shard_plan.load_plan(run_dir / "shard-plan.json", expected_sha256=pin), pin


def _part_dir(run_dir, index):
    return run_dir / "shards" / f"s{index:02d}"


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One planned run of two parts with every report written, not yet merged."""
    checkout = Checkout(tmp_path_factory.mktemp("finished"))
    run_dir = checkout.base / "run"
    results = [checkout.plan(run_dir), checkout.part(run_dir, 0), checkout.part(run_dir, 1)]
    assert [result.returncode for result in results] == [0, 0, 0], [r.stdout + r.stderr for r in results]
    return checkout, run_dir, results


def _copy_of(finished, tmp_path):
    checkout, run_dir, _results = finished
    copied = tmp_path / "run"
    shutil.copytree(run_dir, copied)
    return checkout, copied


def test_the_plan_step_pins_one_plan_built_from_the_run_collection(finished):
    checkout, run_dir, results = finished
    ids = checkout.collected()
    plan, pin = _plan_of(run_dir)
    assert sorted(path.name for path in run_dir.iterdir() if path.is_file()) == PLAN_FILES
    assert plan["ids"] == ids and plan["n"] == 2 and plan["run_nonce"] == "run-1"
    assert plan["durations_sha256"] == shard_plan.sha256_bytes(checkout.durations.read_bytes())
    assert (run_dir / "collection.metadata.json").read_bytes() == shard_plan.collection_metadata_bytes(ids)
    assert shard_plan.parse_collection_log((run_dir / "collection.log").read_text()) == ids
    summary = json.loads(results[0].stdout.splitlines()[-1])
    assert summary["plan_sha256"] == pin and summary["ids"] == len(ids) and summary["parts"] == 2
    assert sum(summary["ids_per_part"]) == len(ids) and all(summary["ids_per_part"])


def test_another_run_of_the_same_collection_gets_another_pin(finished, tmp_path):
    checkout, run_dir, _results = finished
    assert checkout.plan(tmp_path / "again", nonce="run-2").returncode == 0
    first, first_pin = _plan_of(run_dir)
    second, second_pin = _plan_of(tmp_path / "again")
    assert second["run_nonce"] == "run-2" and second_pin != first_pin
    assert second["shard_of"] == first["shard_of"] and second["ids"] == first["ids"]


@pytest.mark.parametrize(
    ("arguments", "words"),
    [
        pytest.param({"nonce": "-"}, "nonce", id="a-nonce-that-is-no-run-id"),
        pytest.param({"nonce": ""}, "nonce", id="an-empty-nonce"),
        pytest.param(
            {"command": ["python", "-c", "print('tests/t.py::t')"]}, "python -m pytest", id="another-command"
        ),
        pytest.param({"command": []}, "python -m pytest", id="no-command"),
        pytest.param({"parts": 50}, "50 shards requested", id="more-parts-than-units"),
        pytest.param({"parts": 0}, "positive integer", id="no-parts"),
    ],
)
def test_the_plan_step_refuses_what_it_cannot_plan(arguments, words, tmp_path):
    checkout = Checkout(tmp_path)
    out = tmp_path / "plan"
    result = checkout.plan(out, **arguments)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "hosted_parts: refused:" in result.stderr and words in result.stderr
    assert not out.exists()


def test_the_plan_step_refuses_an_existing_directory_and_other_durations(tmp_path):
    checkout = Checkout(tmp_path)
    out = tmp_path / "plan"
    out.mkdir()
    (out / "kept.txt").write_text("kept")
    result = checkout.plan(out)
    assert result.returncode == 2 and "exists already" in result.stderr
    assert sorted(path.name for path in out.iterdir()) == ["kept.txt"]
    other = tmp_path / "other-durations.json"
    other.write_text('{"schema": "another-schema", "modules": {}}\n')
    result = checkout.plan(tmp_path / "second", durations=other)
    assert result.returncode == 2 and "unknown durations schema" in result.stderr
    assert not (tmp_path / "second").exists()


def test_a_failing_collection_fails_the_plan_step_and_writes_no_plan(tmp_path):
    checkout = Checkout(tmp_path, {**SUITE, "tests/test_broken.py": "def test_broken(:\n    pass\n"})
    result = checkout.plan(tmp_path / "plan")
    assert result.returncode not in (0, None)
    assert "the collection exited with code" in result.stderr
    assert not (tmp_path / "plan").exists()


def test_a_part_gets_the_shard_variables_and_the_plugin_folder_and_nothing_else():
    base = {"PATH": "/usr/bin", "PYTHONPATH": "/provisioned/site:/checkout/src", "OMP_NUM_THREADS": "1"}
    environment = hosted_parts.part_environment(base, "/run/shard-plan.json", "a" * 64, 3, "/work/part")
    assert base == {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/provisioned/site:/checkout/src",
        "OMP_NUM_THREADS": "1",
    }
    assert environment == {
        "PATH": "/usr/bin",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": f"/provisioned/site:/checkout/src{os.pathsep}{SHARD_DIR}",
        "AMLAS_CI_SHARD_PLAN": "/run/shard-plan.json",
        "AMLAS_CI_SHARD_PLAN_SHA256": "a" * 64,
        "AMLAS_CI_SHARD_INDEX": "3",
        "AMLAS_CI_SHARD_OUT": "/work/part",
    }
    assert hosted_parts.part_environment({}, "/p", "b" * 64, 0, "/o")["PYTHONPATH"] == str(SHARD_DIR)
    assert hosted_parts.pytest_argv(PYTEST_COMMAND) == [sys.executable, "-m", "pytest", "-q", "tests"]


def test_every_part_runs_its_ids_once_and_the_merge_accounts_for_all_of_them(finished, tmp_path):
    checkout, run_dir = _copy_of(finished, tmp_path)
    results = finished[2]
    plan, pin = _plan_of(run_dir)
    for index in (0, 1):
        folder = _part_dir(run_dir, index)
        assert sorted(path.name for path in folder.iterdir()) == REPORT_FILES
        report = json.loads((folder / "shard-report.json").read_text())
        assigned = shard_plan.assigned_ids(plan, index)
        assert report["plan_sha256"] == pin and report["index"] == index
        assert sorted(report["ledger"]) == sorted(assigned)
        assert (folder / "pytest.exit").read_text() == "0\n"
        log = (folder / "pytest.log").read_text()
        assert log == results[index + 1].stdout, "the step shows the same output that the report keeps"
        assert " passed" in log.splitlines()[-1]
    assert sorted(os.listdir(checkout.root)) == [".pytest_cache", "tests"], (
        "a run leaves no report in the checkout"
    )
    merged = checkout.merge(run_dir)
    assert merged.returncode == 0, merged.stdout + merged.stderr
    summary = json.loads(merged.stdout.splitlines()[-1])
    assert summary["exit_code"] == 0 and summary["part_exits"] == [0, 0]
    assert summary["counts"]["passed"] + summary["counts"]["skipped"] == len(plan["ids"])
    assert (run_dir / "execution-collection.metadata.json").read_bytes() == (
        run_dir / "collection.metadata.json"
    ).read_bytes()
    cases = ET.parse(run_dir / "full-pytest.xml").getroot().iter("testcase")  # nosec B314 - the test's own file
    assert len(list(cases)) == len(plan["ids"])


def test_a_report_reaches_a_folder_in_the_checkout_only_after_the_run(tmp_path):
    checkout = Checkout(tmp_path, {**SUITE, **CLEAN_CHECKOUT_MODULE})
    plan_dir = tmp_path / "plan"
    assert checkout.plan(plan_dir, parts=1).returncode == 0
    result = checkout.part(plan_dir, 0, report_dir=checkout.root / "ci-parts")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        sorted(path.name for path in (checkout.root / "ci-parts" / "shards" / "s00").iterdir())
        == REPORT_FILES
    )
    assert not (plan_dir / "shards").exists()


def test_a_failing_part_keeps_its_report_and_fails_the_merge(tmp_path):
    checkout = Checkout(tmp_path, {**SUITE, **FAILING_MODULE})
    run_dir = tmp_path / "run"
    assert checkout.plan(run_dir).returncode == 0
    plan, _pin = _plan_of(run_dir)
    failing = plan["shard_of"][plan["ids"].index("tests/test_delta.py::test_fails")]
    codes = [checkout.part(run_dir, index).returncode for index in (0, 1)]
    assert codes[failing] == 1 and codes[1 - failing] == 0
    folder = _part_dir(run_dir, failing)
    assert sorted(path.name for path in folder.iterdir()) == REPORT_FILES
    assert (folder / "pytest.exit").read_text() == "1\n"
    merged = checkout.merge(run_dir)
    assert merged.returncode == 1, merged.stdout + merged.stderr
    assert json.loads(merged.stdout.splitlines()[-1])["part_exits"][failing] == 1


def _pin_of_another_plan(run_dir):
    (run_dir / "shard-plan.sha256").write_text("0" * 64 + "\n")


def _no_plan(run_dir):
    shutil.move(str(run_dir / "shard-plan.json"), str(run_dir / "moved-plan.json"))


@pytest.mark.parametrize(
    ("change", "arguments", "words"),
    [
        pytest.param(None, {"index": 2}, "outside 0..1", id="an-index-outside-the-plan"),
        pytest.param(None, {"index": 0}, "a part reports once", id="a-second-report-of-one-part"),
        pytest.param(
            None, {"index": 0, "command": ["python", "-m", "http.server"]}, "pytest", id="another-command"
        ),
        pytest.param(
            _pin_of_another_plan, {"index": 0}, "pinned sha256", id="a-plan-that-differs-from-its-pin"
        ),
        pytest.param(_no_plan, {"index": 0}, "plan:", id="no-plan"),
    ],
)
def test_the_part_step_refuses_before_it_starts_a_test(change, arguments, words, finished, tmp_path):
    checkout, run_dir = _copy_of(finished, tmp_path)
    if change is not None:
        change(run_dir)
    before = sorted(str(path.relative_to(run_dir)) for path in run_dir.rglob("*"))
    report_dir = run_dir if change is None else tmp_path / "report"
    result = checkout.part(run_dir, report_dir=report_dir, **arguments)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "hosted_parts: refused:" in result.stderr and words in result.stderr
    assert result.stdout == "", "no test ran"
    assert sorted(str(path.relative_to(run_dir)) for path in run_dir.rglob("*")) == before
    assert not (tmp_path / "report").exists()


def _edit_junit(run_dir, index, edit):
    path = _part_dir(run_dir, index) / "junit.xml"
    tree = ET.parse(path)  # nosec B314 - the JUnit file that the test's own pytest child wrote
    root = tree.getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    edit(suite)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _first_case(run_dir, index):
    root = ET.parse(_part_dir(run_dir, index) / "junit.xml").getroot()  # nosec B314 - the test's own file
    return next(root.iter("testcase"))


def _missing_part(checkout, run_dir):
    shutil.move(str(_part_dir(run_dir, 1)), str(run_dir / "moved-part"))


def _part_of_another_plan(checkout, run_dir):
    other = run_dir.parent / "other-plan"
    assert checkout.plan(other, nonce="run-2").returncode == 0
    for name in ("shard-plan.json", "shard-plan.sha256"):
        shutil.copyfile(other / name, run_dir / name)


def _id_that_ran_twice(checkout, run_dir):
    doubled = copy.deepcopy(_first_case(run_dir, 0))
    _edit_junit(run_dir, 1, lambda suite: suite.append(doubled))


def _id_outside_the_plan(checkout, run_dir):
    extra = ET.Element(
        "testcase", {"classname": "tests.test_unplanned", "name": "test_extra", "time": "0.001"}
    )
    _edit_junit(run_dir, 1, lambda suite: suite.append(extra))


def _id_that_did_not_run(checkout, run_dir):
    _edit_junit(run_dir, 0, lambda suite: suite.remove(next(suite.iter("testcase"))))


def _changed_plan(checkout, run_dir):
    with open(run_dir / "shard-plan.json", "ab") as handle:
        handle.write(b"\n")


def _entry_beyond_the_planned_parts(checkout, run_dir):
    shutil.copytree(_part_dir(run_dir, 1), _part_dir(run_dir, 2))


def _stray_file_under_shards(checkout, run_dir):
    (run_dir / "shards" / "notes.txt").write_text("not a part\n")


def _planned_name_as_a_symlink(checkout, run_dir):
    # The planned folder s01 becomes a link to a copy of itself outside shards/: the bytes are the same.
    copy = run_dir / "s01-copy"
    shutil.copytree(_part_dir(run_dir, 1), copy)
    shutil.rmtree(_part_dir(run_dir, 1))
    _part_dir(run_dir, 1).symlink_to(copy, target_is_directory=True)


def _planned_name_as_a_file(checkout, run_dir):
    shutil.rmtree(_part_dir(run_dir, 1))
    _part_dir(run_dir, 1).write_text("not a part folder\n")


@pytest.mark.parametrize(
    ("change", "parts", "words"),
    [
        pytest.param(_missing_part, 2, "shard 1: directory is missing", id="a-missing-part"),
        pytest.param(
            None, 3, "the plan holds 2 parts and the pipeline names 3", id="another-number-of-parts"
        ),
        pytest.param(
            _part_of_another_plan, 2, "built on a different plan", id="a-part-built-on-another-plan"
        ),
        pytest.param(_id_that_ran_twice, 2, "duplicate: 1 ids executed twice", id="an-id-that-ran-twice"),
        pytest.param(_id_outside_the_plan, 2, "is not in the plan", id="an-id-outside-the-plan"),
        pytest.param(
            _id_that_did_not_run, 2, "missing: 1 planned ids were not executed", id="an-id-that-did-not-run"
        ),
        pytest.param(_changed_plan, 2, "pinned sha256", id="a-plan-that-differs-from-its-pin"),
        pytest.param(
            _entry_beyond_the_planned_parts,
            2,
            "shards/s02 is no part of the plan",
            id="entry-beyond-the-planned-parts",
        ),
        pytest.param(
            _stray_file_under_shards,
            2,
            "shards/notes.txt is no part of the plan",
            id="stray-file-under-shards",
        ),
        pytest.param(
            _planned_name_as_a_symlink,
            2,
            "shards/s01 is no part of the plan",
            id="planned-name-as-a-symlink",
        ),
        pytest.param(
            _planned_name_as_a_file,
            2,
            "shards/s01 is no part of the plan",
            id="planned-name-as-a-file",
        ),
    ],
)
def test_the_merge_step_passes_every_refusal_on_as_a_failure(change, parts, words, finished, tmp_path):
    checkout, untouched = _copy_of(finished, tmp_path)
    assert checkout.merge(untouched).returncode == 0, "the untouched copy merges"
    run_dir = tmp_path / "changed"
    shutil.copytree(finished[1], run_dir)
    if change is not None:
        change(checkout, run_dir)
    result = checkout.merge(run_dir, parts=parts)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "hosted_parts: refused:" in result.stderr and words in result.stderr
    assert not [name for name in MERGED_FILES if (run_dir / name).exists()], "a refused merge writes nothing"
    assert result.stdout == ""


def test_the_merge_step_takes_no_command(finished, tmp_path):
    checkout, run_dir = _copy_of(finished, tmp_path)
    result = checkout.tool("merge", "--parts", 2, "--run-dir", run_dir, "--", *PYTEST_COMMAND)
    assert result.returncode == 2 and "takes no command" in result.stderr
    assert not (run_dir / "full-pytest.xml").exists()
