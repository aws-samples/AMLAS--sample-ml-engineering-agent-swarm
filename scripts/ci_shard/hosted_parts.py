"""Hosted pipelines: plan the parts of the test suite, run one part, prove that every test ran exactly once.

Host-side tool: standard library only, Python 3.9 compatible. Both hosted pipeline files call it with the same
arguments, so the two hosts cannot drift. Each command takes the module-pytest command of the pipeline after ``--``.

  plan   runs that command with ``--collect-only``, builds the plan for ``--parts`` parts from this run's own
         collection and the committed durations file, and writes ``collection.log``, ``collection.metadata.json``,
         ``shard-plan.json`` and ``shard-plan.sha256`` into a new ``--out`` directory.
  part   runs that command with the shard plugin for part ``--index`` of the pinned plan in ``--plan-dir`` and
         writes the part's report to ``--report-dir``/shards/sNN after the run has ended, also when it failed.
  merge  merges the reports of all parts under ``--run-dir`` with the merge tool. It refuses any entry under
         ``shards/`` other than the folders ``s00`` to ``sNN`` of the planned parts. It exits 2 when the plan or the
         merge is refused and 1 when a part failed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess  # nosec B404 - starts the module-pytest command the pipeline states, as an argv, no shell
import sys
import tempfile
from pathlib import Path

import full_ci_shard_merge as shard_merge
import full_ci_shard_plan as shard_plan

HERE = Path(__file__).resolve().parent
DEFAULT_DURATIONS = HERE / "shard-durations.json"
PYTEST_COMMAND = ("python", "-m", "pytest")
PLAN_FILE = "shard-plan.json"
PIN_FILE = "shard-plan.sha256"
_COLLECTED = re.compile(r"^(\d+) tests? collected in ")
_NONCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class HostedError(Exception):
    """The step cannot run as the pipeline states it; nothing was merged or planned."""


def pytest_argv(command):
    """The pipeline's module-pytest command, started with the interpreter that runs this tool."""
    command = list(command)
    if tuple(command[:3]) != PYTEST_COMMAND:
        raise HostedError("the command after -- must start with: " + " ".join(PYTEST_COMMAND))
    return [sys.executable, *command[1:]]


def run_plan(command, parts, nonce, out, durations=DEFAULT_DURATIONS, env=None, cwd=None):
    """Collect once, build the pinned plan and write it into a new directory. Returns the process exit code."""
    out = Path(out)
    if not isinstance(nonce, str) or not _NONCE.fullmatch(nonce):
        raise HostedError("the nonce must be the id of this pipeline run")
    if out.exists():
        raise HostedError(f"{out} exists already; the plan needs a new directory")
    argv = [*pytest_argv(command), "--collect-only"]
    proc = subprocess.run(  # nosemgrep: dangerous-subprocess-use-audit  # nosec B603 - module-pytest argv, no shell
        argv, stdout=subprocess.PIPE, env=env, cwd=cwd, check=False
    )
    try:
        text = proc.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HostedError("the collection output is not UTF-8") from exc
    if proc.returncode != 0:
        sys.stdout.write(text)
        print(f"hosted_parts: the collection exited with code {proc.returncode}", file=sys.stderr)
        return proc.returncode
    ids = shard_plan.parse_collection_log(text)
    counted = [int(match.group(1)) for match in map(_COLLECTED.match, text.split("\n")) if match]
    if not ids or counted != [len(ids)]:
        raise HostedError(
            f"the collection output lists {len(ids)} ids before its first blank line and counts {counted}"
        )
    try:
        shard_plan.junit_key_index(ids)
        raw = Path(durations).read_bytes()
        asset = json.loads(raw)
        if not isinstance(asset, dict) or asset.get("schema") != shard_plan.DURATIONS_SCHEMA:
            raise HostedError("unknown durations schema")
        plan = shard_plan.build_plan(
            ids, asset, parts, durations_sha256=shard_plan.sha256_bytes(raw), run_nonce=nonce
        )
    except (shard_plan.PlanError, OSError, ValueError) as exc:
        raise HostedError(f"plan: {exc}") from exc
    plan_raw = shard_plan.plan_bytes(plan)
    pin = shard_plan.sha256_bytes(plan_raw)
    out.mkdir(parents=True)
    files = {
        "collection.log": proc.stdout,
        "collection.metadata.json": shard_plan.collection_metadata_bytes(ids),
        PLAN_FILE: plan_raw,
        PIN_FILE: (pin + "\n").encode(),
    }
    for name, content in files.items():
        with open(out / name, "xb") as handle:
            handle.write(content)
    summary = {
        "ids": len(ids),
        "parts": parts,
        "plan_sha256": pin,
        "planned_seconds": [shard["planned_seconds"] for shard in plan["shards"]],
        "ids_per_part": [shard["ids_count"] for shard in plan["shards"]],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


def load_pinned_plan(plan_dir):
    """The plan of a run directory, checked against the pin that the plan step wrote beside it."""
    plan_dir = Path(plan_dir)
    try:
        pin = (plan_dir / PIN_FILE).read_text(encoding="utf-8").strip()
        plan = shard_plan.load_plan(plan_dir / PLAN_FILE, expected_sha256=pin)
    except (shard_plan.PlanError, OSError, ValueError) as exc:
        raise HostedError(f"plan: {exc}") from exc
    return plan, pin


def part_environment(base, plan_path, plan_sha256, index, out):
    """The environment of one part: the caller's, the four variables of the shard plugin and the plugin's folder."""
    environment = dict(base)
    environment["AMLAS_CI_SHARD_PLAN"] = str(plan_path)
    environment["AMLAS_CI_SHARD_PLAN_SHA256"] = plan_sha256
    environment["AMLAS_CI_SHARD_INDEX"] = str(index)
    environment["AMLAS_CI_SHARD_OUT"] = str(out)
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = existing + os.pathsep + str(HERE) if existing else str(HERE)
    return environment


def run_part(command, plan_dir, index, report_dir, env=None, cwd=None, work_root=None):
    """Run one part of the pinned plan. The report reaches ``report_dir`` only after pytest has ended."""
    argv = pytest_argv(command)
    plan, pin = load_pinned_plan(plan_dir)
    if not 0 <= index < plan["n"]:
        raise HostedError(f"part index {index} is outside 0..{plan['n'] - 1}")
    target = Path(report_dir) / "shards" / f"s{index:02d}"
    if target.exists():
        raise HostedError(f"{target} exists already; a part reports once")
    work = Path(tempfile.mkdtemp(prefix="amlas-ci-part-", dir=work_root))
    argv += ["-p", "full_ci_shard", f"--junitxml={work / 'junit.xml'}"]
    environment = part_environment(
        os.environ if env is None else env, (Path(plan_dir) / PLAN_FILE).resolve(), pin, index, work
    )
    code = 1
    try:
        with open(work / "pytest.log", "xb") as log:
            proc = subprocess.Popen(  # nosemgrep: dangerous-subprocess-use-audit  # nosec B603 - module-pytest argv, no shell
                argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment, cwd=cwd
            )
            for chunk in iter(lambda: proc.stdout.read1(65536), b""):
                log.write(chunk)
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            code = proc.wait()
    finally:
        (work / "pytest.exit").write_text(f"{code}\n", encoding="utf-8")
        target.mkdir(parents=True)
        for entry in sorted(work.iterdir()):
            if entry.is_file() and not entry.name.startswith("."):
                shutil.copyfile(entry, target / entry.name)
    return code


def _require_planned_entries(run_dir, parts):
    """Every entry under shards/ is the folder of a planned part: a report of another run or part is never ignored."""
    planned = {f"s{index:02d}" for index in range(parts)}
    shards = run_dir / "shards"
    if not shards.is_dir():
        return
    for entry in sorted(shards.iterdir()):
        if entry.name not in planned or entry.is_symlink() or not entry.is_dir():
            raise HostedError(
                f"shards/{entry.name} is no part of the plan, which names s00 to s{parts - 1:02d}"
            )


def run_merge(run_dir, parts):
    """Merge the reports of all parts; refuse a plan with another number of parts than the pipeline names."""
    run_dir = Path(run_dir)
    plan, _pin = load_pinned_plan(run_dir)
    if plan["n"] != parts:
        raise HostedError(f"the plan holds {plan['n']} parts and the pipeline names {parts}")
    _require_planned_entries(run_dir, parts)
    try:
        result = shard_merge.merge(run_dir)
    except shard_merge.MergeError as exc:
        raise HostedError(f"merge: {exc}") from exc
    summary = {
        "exit_code": result["exit_code"],
        "counts": result["counts"],
        "part_exits": result["shard_exits"],
    }
    print(json.dumps(summary, sort_keys=True))
    return result["exit_code"]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if "--" in argv:
        split = argv.index("--")
        argv, command = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="step", required=True)
    plan = sub.add_parser("plan", help="collect once and write the pinned plan")
    plan.add_argument("--parts", required=True, type=int)
    plan.add_argument("--nonce", required=True)
    plan.add_argument("--out", required=True, type=Path)
    plan.add_argument("--durations", type=Path, default=DEFAULT_DURATIONS)
    part = sub.add_parser("part", help="run one part of the pinned plan")
    part.add_argument("--index", required=True, type=int)
    part.add_argument("--plan-dir", required=True, type=Path)
    part.add_argument("--report-dir", required=True, type=Path)
    merge = sub.add_parser("merge", help="merge the reports of all parts")
    merge.add_argument("--parts", required=True, type=int)
    merge.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.step == "plan":
            return run_plan(command, args.parts, args.nonce, args.out, durations=args.durations)
        if args.step == "part":
            return run_part(command, args.plan_dir, args.index, args.report_dir)
        if command:
            raise HostedError("the merge step takes no command")
        return run_merge(args.run_dir, args.parts)
    except HostedError as exc:
        print(f"hosted_parts: refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
