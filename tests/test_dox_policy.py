"""The recursive DOX contract is a blocking, dependency-free first CI check."""
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOX_LINT = "    - python scripts/dox_lint.py . --recursive\n"
DOX_JOB = "dox:\n  stage: dox\n  before_script: []\n  script:\n" + DOX_LINT + "\ntest-plan:\n  stage: verify\n"
PLAN_SCRIPT = "  timeout: 10 minutes\n  script:\n    - apt-get install -y --no-install-recommends nodejs\n"
# Each changed copy moves one requirement of the dox job into the next job, test-plan.
DOX_JOB_COPIES = {
    "before-script-moves-to-test-plan": lambda text: text.replace(
        DOX_JOB,
        DOX_JOB.replace("  before_script: []\n", "").replace(
            "test-plan:\n  stage: verify\n", "test-plan:\n  stage: verify\n  before_script: []\n"
        ),
    ),
    "dox-lint-moves-to-test-plan": lambda text: text.replace(
        DOX_JOB, DOX_JOB.replace(DOX_LINT, "    - echo the check moved\n")
    ).replace(PLAN_SCRIPT, PLAN_SCRIPT.replace("  script:\n", "  script:\n" + DOX_LINT), 1),
}



def _dox_job(text):
    """The text of the GitLab job dox alone: it ends where the next job, test-plan, begins."""
    return text.split("\ndox:\n", 1)[1].split("\ntest-plan:\n", 1)[0]


class DoxPolicyTests(unittest.TestCase):
    def _require_dox_job(self, text):
        self.assertLess(text.index("  - dox"), text.index("  - verify"))
        block = _dox_job(text)
        self.assertIn("before_script: []", block)
        self.assertIn("python scripts/dox_lint.py . --recursive", block)
        self.assertNotIn("allow_failure", block)
        self.assertNotIn("rules:", block)

    def test_gitlab_runs_dox_before_verify_without_dependency_setup(self):
        self._require_dox_job((ROOT / ".gitlab-ci.yml").read_text())

    def test_each_dox_job_requirement_is_checked_by_itself(self):
        text = (ROOT / ".gitlab-ci.yml").read_text()
        self.assertEqual(text.count(DOX_JOB), 1, "the real jobs must be present for the change to mean anything")
        self.assertEqual(text.count(PLAN_SCRIPT), 1, "the real jobs must be present for the change to mean anything")
        self._require_dox_job(text)
        for name, change in DOX_JOB_COPIES.items():
            changed = change(text)
            self.assertNotEqual(changed, text)
            self.assertIsInstance(yaml.safe_load(changed)["test-plan"], dict, "the changed copy is a pipeline")
            with self.subTest(name), self.assertRaises(AssertionError):
                self._require_dox_job(changed)

    def test_github_checks_dox_before_dependency_install(self):
        text = (ROOT / ".github/workflows/public-release.yml").read_text()
        self.assertLess(text.index("python scripts/dox_lint.py . --recursive"), text.index("python -m pip install"))
        self.assertNotIn("continue-on-error", text)

    def test_root_alias_and_framework_are_present(self):
        self.assertTrue((ROOT / "CLAUDE.md").is_symlink())
        self.assertEqual("AGENTS.md", (ROOT / "CLAUDE.md").readlink().as_posix())
        self.assertIn("# DOX framework", (ROOT / "AGENTS.md").read_text())
