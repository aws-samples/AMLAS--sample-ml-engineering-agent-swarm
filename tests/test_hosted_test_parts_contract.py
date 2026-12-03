"""Both hosted pipelines run the suite in the same parts, and their closing job needs every part."""

import re
import shlex
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GITHUB = ROOT / ".github" / "workflows" / "public-release.yml"
GITLAB = ROOT / ".gitlab-ci.yml"
TOOL = "scripts/ci_shard/hosted_parts.py"
LOCKED_PYTHON = ["uv", "run", "--frozen", "--no-sync", "python"]
MODULE_PYTEST = ["python", "-m", "pytest", "-q", "tests"]
JOB_STEPS = {"test-plan": "plan", "test-part": "part", "verify": "merge"}
STEP_OPTIONS = {
    "plan": ["--parts", "--nonce", "--out"],
    "part": ["--index", "--plan-dir", "--report-dir"],
    "merge": ["--parts", "--run-dir"],
}
PINNED_ACTION = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[a-f0-9]{40}")
GITHUB_RUN_DIR = "${{ runner.temp }}/ci-parts"
GITLAB_LATER_STAGES = {
    "security": ["bandit", "pip-audit", "detect-secrets", "sbom"],
    "synchronize": ["sync-main"],
}
# The top-level keys of .gitlab-ci.yml that are no job.
GITLAB_KEYWORDS = {"default", "stages", "variables", "workflow", "include"}
# The checks of the public verify job that run only after the merge step has proved that every test ran once.
GITHUB_LATER_CHECKS = (
    "verify_repository_governance.py --scan-tree",
    "ruff check",
    "bandit -c pyproject.toml",
    "pip-audit",
    "scripts/audit_pin_sets.py",
    "detect-secrets-hook",
    "cyclonedx-py",
)


def _tool_steps(lines):
    """For each line that starts the parts tool: its step, what runs the tool, its options, the command after --."""
    found = {}
    for line in lines:
        tokens = shlex.split(line)
        if TOOL not in tokens:
            continue
        at = tokens.index(TOOL)
        assert len(tokens) > at + 1, line
        step, rest = tokens[at + 1], tokens[at + 2 :]
        split = rest.index("--") if "--" in rest else len(rest)
        options, command = rest[:split], rest[split + 1 :]
        assert step not in found, f"two lines start the {step} step"
        assert len(options) % 2 == 0, line
        pairs = dict(zip(options[::2], options[1::2], strict=True))
        found[step] = (tokens[:at], pairs, list(options[::2]), command)
    return found


def _steps_by_job(scripts):
    steps = {}
    for job, expected in JOB_STEPS.items():
        found = _tool_steps(scripts.get(job, []))
        assert sorted(found) == [expected], f"job {job} starts the {expected} step once and no other step"
        steps[expected] = found[expected]
    return steps


def _require_same_tool_calls(github_steps, gitlab_steps):
    """Both hosts call the tool with the same options; only the folders and the run id differ."""
    for steps in (github_steps, gitlab_steps):
        for step, (runner, options, order, command) in steps.items():
            assert order == STEP_OPTIONS[step], f"the {step} step takes {STEP_OPTIONS[step]}"
            assert runner == (["python"] if step == "merge" else LOCKED_PYTHON)
            assert command == ([] if step == "merge" else MODULE_PYTEST), f"the {step} step's command"
            assert all(options.values())
        assert steps["part"][1]["--index"] == "$PART", "each part job runs the part that its matrix names"
    assert github_steps["plan"][1]["--nonce"] == "$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
    assert gitlab_steps["plan"][1]["--nonce"] == "$CI_PIPELINE_ID"


def _named_parts(steps, indexes):
    """The number of parts of one host: its plan step, its matrix and its merge step name the same number."""
    numbers = {steps["plan"][1]["--parts"], steps["merge"][1]["--parts"], str(len(indexes))}
    assert len(numbers) == 1, f"one pipeline names different numbers of parts: {sorted(numbers)}"
    count = int(numbers.pop())
    assert [int(index) for index in indexes] == list(range(count)), "every part index runs once"
    return count


def _require_github_shape(jobs):
    plan, part, closing = (jobs.get(name, {}) for name in JOB_STEPS)
    assert part.get("needs") in ("test-plan", ["test-plan"]), "a part runs the plan that was made once"
    assert sorted(closing.get("needs", [])) == ["test-part", "test-plan"], "the closing job needs every part"
    strategy = part.get("strategy", {})
    assert strategy.get("fail-fast") is False, "a failed part does not cancel the others"
    assert sorted(strategy.get("matrix", {})) == ["part"]
    assert part.get("env", {}).get("PART") == "${{ matrix.part }}"
    for job in jobs.values():
        for step in job["steps"]:
            if "uses" in step:
                assert PINNED_ACTION.fullmatch(step["uses"]), f"an action without a commit id: {step['uses']}"

    def uses(job, action):
        return [step for step in job["steps"] if step.get("uses", "").startswith(f"actions/{action}@")]

    def position(job, step):
        return job["steps"].index(step)

    def tool_position(job):
        return next(i for i, step in enumerate(job["steps"]) if TOOL in step.get("run", ""))

    handed_on = uses(plan, "upload-artifact")
    assert len(handed_on) == 1 and handed_on[0]["with"]["name"] == "ci-plan"
    assert handed_on[0]["with"]["path"] == GITHUB_RUN_DIR and position(plan, handed_on[0]) > tool_position(
        plan
    )
    for job in (part, closing):
        fetched = [step for step in uses(job, "download-artifact") if step["with"].get("name") == "ci-plan"]
        assert len(fetched) == 1 and fetched[0]["with"]["path"] == GITHUB_RUN_DIR
        assert position(job, fetched[0]) < tool_position(job), (
            "the pinned plan is there before the tool starts"
        )
    report = part["steps"][-1]
    assert report.get("uses", "").startswith("actions/upload-artifact@")
    assert report["with"]["name"] == "ci-part-${{ matrix.part }}"
    assert report["with"]["path"] == GITHUB_RUN_DIR + "/shards"
    assert report.get("if") == "${{ !cancelled() }}", "a part keeps its report also when it fails"
    reports = [step for step in uses(closing, "download-artifact") if "pattern" in step["with"]]
    assert len(reports) == 1 and position(closing, reports[0]) < tool_position(closing)
    assert reports[0]["with"] == {
        "pattern": "ci-part-*",
        "path": GITHUB_RUN_DIR + "/shards",
        "merge-multiple": True,
    }
    merge = tool_position(closing)
    for check in GITHUB_LATER_CHECKS:
        found = [i for i, step in enumerate(closing["steps"]) if check in step.get("run", "")]
        assert found, f"the closing job runs the later check {check}"
        assert min(found) > merge, f"the later check {check} runs after the merge step"
    return strategy["matrix"]["part"]


def _gitlab_jobs(pipeline):
    """Every job of the GitLab file: each top-level entry that is no keyword and no hidden template."""
    return {
        name: job
        for name, job in pipeline.items()
        if name not in GITLAB_KEYWORDS and not name.startswith(".") and isinstance(job, dict)
    }


def _require_gitlab_shape(pipeline):
    plan, part, closing = (pipeline.get(name, {}) for name in JOB_STEPS)
    assert pipeline.get("stages") == ["dox", "verify", "security", "synchronize"]
    assert part.get("needs") == [{"job": "test-plan", "artifacts": True}], (
        "a part runs the plan that was made once"
    )
    needed = sorted((need["job"], need.get("artifacts")) for need in closing.get("needs", []))
    assert needed == [("test-part", True), ("test-plan", True)], (
        "the closing job needs every part and its report"
    )
    for stage, names in GITLAB_LATER_STAGES.items():
        for name in names:
            job = pipeline.get(name, {})
            assert job.get("stage") == stage and "needs" not in job, (
                f"{name} still waits for the whole verify stage"
            )
    jobs = _gitlab_jobs(pipeline)
    assert all(job.get("stage") in pipeline["stages"] for job in jobs.values()), "every job names a stage"
    for stage in GITLAB_LATER_STAGES:
        staged = sorted(name for name, job in jobs.items() if job["stage"] == stage)
        assert staged, f"the stage {stage} holds a job"
        for name in staged:
            assert "needs" not in jobs[name], (
                f"{name} in stage {stage} still waits for the whole verify stage"
            )
    assert plan.get("artifacts", {}).get("paths") == ["ci-parts/"]
    kept = part.get("artifacts", {})
    assert kept.get("paths") == ["ci-parts/shards/"]
    assert kept.get("when") == "always", "a part keeps its report also when it fails"
    script = part.get("script", [])
    moved = 'mv ci-parts "$TMPDIR/ci-parts"'
    assert moved in script, "the plan leaves the checkout before the tests run"
    assert script.index(moved) < next(i for i, line in enumerate(script) if TOOL in line)
    matrix = part.get("parallel", {}).get("matrix", [])
    assert len(matrix) == 1 and sorted(matrix[0]) == ["PART"]
    assert all(isinstance(index, str) for index in matrix[0]["PART"])
    return matrix[0]["PART"]


def _require_parts_contract(github_text, gitlab_text):
    jobs = yaml.safe_load(github_text)["jobs"]
    pipeline = yaml.safe_load(gitlab_text)
    github_steps = _steps_by_job(
        {
            name: [step["run"] for step in jobs.get(name, {}).get("steps", []) if "run" in step]
            for name in JOB_STEPS
        }
    )
    gitlab_steps = _steps_by_job({name: pipeline.get(name, {}).get("script", []) for name in JOB_STEPS})
    _require_same_tool_calls(github_steps, gitlab_steps)
    github_parts = _named_parts(github_steps, _require_github_shape(jobs))
    gitlab_parts = _named_parts(gitlab_steps, _require_gitlab_shape(pipeline))
    assert github_parts == gitlab_parts, "both pipelines name the same number of parts"
    return github_parts


def test_both_pipelines_run_the_same_eight_parts_and_their_closing_job_needs_all_of_them():
    assert _require_parts_contract(GITHUB.read_text(), GITLAB.read_text()) == 8


GITHUB_MATRIX = "        part: [0, 1, 2, 3, 4, 5, 6, 7]\n"
GITLAB_MATRIX = '      - PART: ["0", "1", "2", "3", "4", "5", "6", "7"]\n'
GITHUB_PART_COMMAND = '--report-dir "$RUNNER_TEMP/ci-parts" -- python -m pytest -q tests\n'
GITLAB_PART_COMMAND = "--report-dir ci-parts -- python -m pytest -q tests\n"
DOWNLOAD = "actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093"
GITHUB_MERGE_STEP = (
    "      - name: Prove that every collected test ran exactly once\n"
    '        run: python scripts/ci_shard/hosted_parts.py merge --parts 8 --run-dir "$RUNNER_TEMP/ci-parts"\n'
)
GITHUB_SETUP_STEPS = (
    "      - run: python -m pip install --no-cache-dir uv==0.13.4\n"
    "      - run: uv sync --frozen --extra dev --extra security --extra cdk --extra agents --extra runtime-cpu\n"
)
GITHUB_GOVERNANCE_STEP = "      - run: uv run --frozen --no-sync python scripts/verify_repository_governance.py --scan-tree --ref HEAD\n"


@pytest.mark.parametrize(
    ("path", "original", "mutated"),
    [
        pytest.param(
            GITHUB, GITHUB_MATRIX, GITHUB_MATRIX.replace(", 7]", "]"), id="github-part-that-never-runs"
        ),
        pytest.param(
            GITHUB, GITHUB_MATRIX, GITHUB_MATRIX.replace("7]", "6]"), id="github-part-that-runs-twice"
        ),
        pytest.param(GITHUB, "plan --parts 8", "plan --parts 7", id="github-plan-for-fewer-parts"),
        pytest.param(GITHUB, "merge --parts 8", "merge --parts 9", id="github-merge-of-more-parts"),
        pytest.param(
            GITHUB,
            "    needs: [test-plan, test-part]\n",
            "    needs: [test-plan]\n",
            id="github-closing-job-without-the-parts",
        ),
        pytest.param(
            GITHUB, "      fail-fast: false\n", "      fail-fast: true\n", id="github-failed-part-cancels"
        ),
        pytest.param(GITHUB, 'part --index "$PART"', "part --index 0", id="github-every-job-runs-part-zero"),
        pytest.param(
            GITHUB, "          pattern: ci-part-*\n", "          pattern: ci-part-0\n", id="github-one-report"
        ),
        pytest.param(
            GITHUB,
            GITHUB_PART_COMMAND,
            GITHUB_PART_COMMAND.replace("tests\n", "tests -k quick\n"),
            id="github-part-with-a-selection",
        ),
        pytest.param(GITHUB, DOWNLOAD, DOWNLOAD.split("@")[0] + "@v4", id="github-action-by-tag"),
        pytest.param(
            GITHUB,
            '--nonce "$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"',
            "--nonce fixed",
            id="github-nonce-that-is-no-run-id",
        ),
        pytest.param(
            GITLAB, GITLAB_MATRIX, GITLAB_MATRIX.replace(', "7"]', "]"), id="gitlab-part-that-never-runs"
        ),
        pytest.param(GITLAB, "plan --parts 8", "plan --parts 4", id="gitlab-plan-for-fewer-parts"),
        pytest.param(
            GITLAB,
            "    - job: test-part\n      artifacts: true\n",
            "",
            id="gitlab-closing-job-without-the-parts",
        ),
        pytest.param(GITLAB, "    when: always\n", "", id="gitlab-failed-part-loses-its-report"),
        pytest.param(
            GITLAB, '    - mv ci-parts "$TMPDIR/ci-parts"\n', "", id="gitlab-plan-stays-in-the-checkout"
        ),
        pytest.param(
            GITLAB, '--nonce "$CI_PIPELINE_ID"', "--nonce fixed", id="gitlab-nonce-that-is-no-run-id"
        ),
        pytest.param(
            GITLAB,
            GITLAB_PART_COMMAND,
            GITLAB_PART_COMMAND.replace("tests\n", "tests --lf\n"),
            id="gitlab-part-with-a-selection",
        ),
        pytest.param(
            GITLAB,
            "sbom:\n  stage: security\n",
            "sbom:\n  stage: security\n  needs: []\n",
            id="gitlab-later-job-that-does-not-wait",
        ),
        pytest.param(
            GITHUB,
            GITHUB_MERGE_STEP + GITHUB_SETUP_STEPS + GITHUB_GOVERNANCE_STEP,
            GITHUB_GOVERNANCE_STEP + GITHUB_MERGE_STEP + GITHUB_SETUP_STEPS,
            id="github-later-check-before-the-merge",
        ),
        pytest.param(
            GITLAB,
            "sbom:\n  stage: security\n",
            "extra-scan:\n  stage: security\n  needs: []\n  script:\n    - echo scan\n\nsbom:\n  stage: security\n",
            id="gitlab-new-later-job-that-does-not-wait",
        ),
    ],
)
def test_each_part_of_the_parts_contract_is_checked_by_itself(path, original, mutated):
    texts = {GITHUB: GITHUB.read_text(), GITLAB: GITLAB.read_text()}
    assert original in texts[path], "the real text must be present for the mutation to mean anything"
    _require_parts_contract(texts[GITHUB], texts[GITLAB])
    texts[path] = texts[path].replace(original, mutated)
    with pytest.raises(AssertionError):
        _require_parts_contract(texts[GITHUB], texts[GITLAB])


# The jobs that run or need the test parts. On the internal branches of a publication they do not run.
PART_JOBS = {"test-plan", "test-part", "verify"}
DEFAULT_BRANCH = "main"
PUBLICATION_BRANCHES = ("mirror/github-main", "release/0.16-sync", "release/0.17-sync")
OTHER_BRANCHES = ("main", "release/0.17", "release/next016-parts", "feature-x")
_RULE_EXPRESSIONS = (
    (
        re.compile(r"\$(\w+) == \$(\w+)"),
        lambda env, a, b: env.get(a) is not None and env.get(a) == env.get(b),
    ),
    (re.compile(r'\$(\w+) == "([^"$]*)"'), lambda env, a, b: env.get(a) == b),
    (
        re.compile(r"\$(\w+) =~ /((?:[^/\\]|\\.)*)/"),
        lambda env, a, b: env.get(a) is not None and re.search(b.replace("\\/", "/"), env[a]) is not None,
    ),
    (re.compile(r"\$(\w+)"), lambda env, a: bool(env.get(a))),
)


def _rule_matches(expression, env):
    """One `if:` expression of the forms the file uses; any other form fails the check."""
    assert isinstance(expression, str), f"an if: that is no expression: {expression!r}"
    for pattern, evaluate in _RULE_EXPRESSIONS:
        found = pattern.fullmatch(expression.strip())
        if found:
            return evaluate(env, *found.groups())
    raise AssertionError(f"a rule expression the contract does not read: {expression!r}")


def _job_runs(job, env):
    """GitLab's choice for one job: the first rule that matches decides, `when: never` drops the job, no match
    drops it, and a job without rules runs in branch and tag pipelines."""
    assert "only" not in job and "except" not in job, "the jobs choose their pipelines with rules: only"
    if "rules" not in job:
        return bool(env.get("CI_COMMIT_BRANCH") or env.get("CI_COMMIT_TAG"))
    rules = job["rules"]
    assert isinstance(rules, list) and rules, "rules is a list of rules"
    for rule in rules:
        assert isinstance(rule, dict) and set(rule) <= {"if", "when"} and "if" in rule, (
            f"a rule form the contract does not read: {rule!r}"
        )
        assert rule.get("when", "never") == "never", f"a when: the contract does not read: {rule!r}"
        if _rule_matches(rule["if"], env):
            return "when" not in rule
    return False


def _pipelines():
    """The variables GitLab sets for each kind of pipeline that the contract checks."""
    pipelines = {
        f"branch {name}": {"CI_COMMIT_BRANCH": name, "CI_DEFAULT_BRANCH": DEFAULT_BRANCH}
        for name in (*OTHER_BRANCHES, *PUBLICATION_BRANCHES)
    }
    pipelines["tag v0.17"] = {"CI_COMMIT_TAG": "v0.17", "CI_DEFAULT_BRANCH": DEFAULT_BRANCH}
    pipelines["merge request"] = {
        "CI_PIPELINE_SOURCE": "merge_request_event",
        "CI_MERGE_REQUEST_IID": "1",
        "CI_DEFAULT_BRANCH": DEFAULT_BRANCH,
    }
    return pipelines


def _expected_jobs(kind, jobs):
    """Every job on GitLab main, on each other branch and tag but sync-main, the part jobs on no publication branch."""
    if kind == "merge request":
        return set()
    expected = set(jobs)
    if kind != f"branch {DEFAULT_BRANCH}":
        expected.discard("sync-main")
    if kind.split(" ", 1)[1] in PUBLICATION_BRANCHES:
        expected -= PART_JOBS
    return expected


def _require_branch_rules(gitlab_text):
    pipeline = yaml.safe_load(gitlab_text)
    assert "workflow" not in pipeline, "no workflow block: each job chooses its pipelines"
    jobs = _gitlab_jobs(pipeline)
    assert PART_JOBS | {"dox", "processing-bootstrap", "sync-main"} <= set(jobs), "the jobs are there"
    assert jobs["sync-main"]["rules"] == [{"if": "$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH"}]
    for kind, env in _pipelines().items():
        running = {name for name, job in jobs.items() if _job_runs(job, env)}
        assert running == _expected_jobs(kind, jobs), f"the jobs of the {kind} pipeline"
        for name in sorted(running):
            needed = {need if isinstance(need, str) else need["job"] for need in jobs[name].get("needs", [])}
            assert needed <= running, (
                f"{name} needs {sorted(needed - running)}, which the {kind} pipeline lacks"
            )


def test_mirror_and_sync_branches_run_no_part_jobs_and_main_and_release_keep_every_job():
    _require_branch_rules(GITLAB.read_text())


SYNC_RULE = "    - if: '$CI_COMMIT_BRANCH =~ /^release\\/[0-9]+\\.[0-9]+-sync$/'\n      when: never\n"
MIRROR_RULE = "    - if: '$CI_COMMIT_BRANCH == \"mirror/github-main\"'\n      when: never\n"
TAG_RULE = "    - if: $CI_COMMIT_TAG\n"
VERIFY_RULES = "verify:\n  stage: verify\n  rules: *part-rules\n"


@pytest.mark.parametrize(
    ("original", "mutated"),
    [
        pytest.param(
            SYNC_RULE,
            SYNC_RULE.replace("/^release\\/[0-9]+\\.[0-9]+-sync$/", "/^release\\//"),
            id="every-release-branch-loses-its-parts",
        ),
        pytest.param(
            MIRROR_RULE,
            MIRROR_RULE.replace('"mirror/github-main"', "$CI_DEFAULT_BRANCH"),
            id="main-loses-its-parts",
        ),
        pytest.param(MIRROR_RULE, "", id="mirror-keeps-its-parts"),
        pytest.param(SYNC_RULE, "", id="sync-branch-keeps-its-parts"),
        pytest.param(TAG_RULE, "", id="tag-loses-its-parts"),
        pytest.param(
            TAG_RULE, TAG_RULE + "    - if: $CI_MERGE_REQUEST_IID\n", id="merge-request-gains-the-parts"
        ),
        pytest.param(VERIFY_RULES, "verify:\n  stage: verify\n", id="closing-job-without-its-parts"),
        pytest.param(
            TAG_RULE, TAG_RULE + "      changes: [tests/**]\n", id="rule-form-the-reader-does-not-know"
        ),
        pytest.param(TAG_RULE, TAG_RULE + "      when: manual\n", id="when-the-reader-does-not-know"),
        pytest.param(
            TAG_RULE, "    - if: '$CI_COMMIT_TAG != null'\n", id="expression-the-reader-does-not-know"
        ),
        pytest.param(
            "stages:\n",
            "workflow:\n  rules:\n    - if: $CI_COMMIT_BRANCH\n\nstages:\n",
            id="a-workflow-block",
        ),
    ],
)
def test_each_branch_rule_is_checked_by_itself(original, mutated):
    text = GITLAB.read_text()
    assert text.count(original) == 1, "the real text must be present for the mutation to mean anything"
    _require_branch_rules(text)
    changed = text.replace(original, mutated)
    assert changed != text and isinstance(yaml.safe_load(changed), dict)
    with pytest.raises(AssertionError):
        _require_branch_rules(changed)
