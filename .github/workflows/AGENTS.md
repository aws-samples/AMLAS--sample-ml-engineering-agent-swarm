# .github/workflows

## Purpose

Run public-release checks with immutable action references and minimal permissions.

## Ownership

Inherits [../AGENTS.md](../AGENTS.md); this document owns the files directly in this directory.

## Local Contracts

- The test suite runs in eight parts. `test-plan` checks DOX before any dependency install, collects the suite once and writes the pinned plan with `scripts/ci_shard/hosted_parts.py plan --parts 8`; the plan's nonce is the run id and the run attempt. It hands the plan on as the artifact `ci-plan`. `test-part` is a matrix of the part indexes 0 to 7 with `fail-fast: false`; each job downloads `ci-plan`, runs `hosted_parts.py part --index "$PART"` and uploads its report as `ci-part-<index>`. That upload is the job's last step and the only conditional step of the workflow; its condition `${{ !cancelled() }}` keeps the report of a failed part. `verify` needs `test-plan` and `test-part`, downloads the plan and every report, and runs `hosted_parts.py merge --parts 8` before it installs anything. The merge refuses a missing, doubled or extra test id and a report built on another plan, and it fails when a part failed. The later checks of `verify` follow it and run once. No job has a condition: when a part fails, `verify` does not run and the workflow run fails.
- The plan and the reports lie under `${{ runner.temp }}/ci-parts`, outside the checkout, so the tests see the checkout without them.
- `actions/download-artifact` is pinned to the commit of its release tag `v4.3.0`, in the release line of the pinned `actions/upload-artifact`. Every action is named by a commit id.

- The jobs `test-plan` and `test-part` each provision `scripts/qwen_cpu_test.requirements.lock` and the five immutable public metadata files with `provision_qwen_cpu_tests.sh` and transport the fixed environment through `GITHUB_ENV`. A later step hands the unchanged module-pytest command to `scripts/ci_shard/hosted_parts.py` after `--`. The provisioning step transports `AMLAS_TEST_HUMANEVAL_PARQUET`, the path of the pinned public evaluation file that the provisioning script fetches and verifies, and stops when the provisioned environment does not carry it. CPU dependencies are audited separately with strict hashed requirements and OSV (official CPU local version is absent from PyPI); GPU/runtime requirements and required Rust profiles remain unchanged.

- Maintain the interfaces and file formats owned by the modules listed below; parent contracts apply.
- Dependency audit inputs retain uv-exported hashes; `pip-audit --disable-pip`
  audits that exact pre-resolved lock without constructing a nested resolver environment.
- The fine-tune image lock `src/amlas/training/qwen_sft.requirements.lock` is audited in its
  own step with the same strict hashed-requirements OSV command as the CPU test lock.
- The `verify` job runs `uv run --frozen --no-sync python scripts/audit_pin_sets.py` once in its own step after the lock check steps. The step runs the dependency check against the live service.
- Owned files: `public-release.yml`.
- The independent `processing-bootstrap` job runs the digest-pinned Rust vendor
  image directly; it does not build or commit a Docker image. Preparation copies
  its public toolchain into workspace tmp and adds the exact-toolchain formatter
  there. Both strict profiles then use that same mounted toolchain in a network-
  disabled container with read-only source and separate output directories.
- The first step of `processing-bootstrap` fetches the pinned compiler image from
  Amazon ECR Public and tries Docker Hub with the same tag and digest only if the
  first pull fails. It uses a second source instead of retrying the first because
  the registry counts its data limit by network address. The step prints one line
  naming the source that answers and writes its full digest-pinned reference to
  `PINNED_COMPILER_IMAGE` through `GITHUB_ENV`. The step fails if both sources
  refuse. The two container steps run `${PINNED_COMPILER_IMAGE:?}`, so neither
  starts a container without a fetched image.
- `public-release.yml` names images only in that fetch step, both by digest. Use
  no `container` or `services` key in any job and no step `uses` entry that
  starts with `docker://`. Keep exactly five occurrences of the word `docker` in
  the whole file, all in `processing-bootstrap`: one `docker pull` in the fetch
  step, one `docker run` in each of the two container steps, and the two image
  references of the fetch step. Use the word nowhere else in the file, including
  another job, a step's `shell` key, a step name or a comment. Set
  `PINNED_COMPILER_IMAGE` only in the fetch step. Name the variable exactly
  three times: in the fetch step's write and in each of the two container steps'
  reads. Use no `env` entry that names the variable in the workflow, a job or a
  step. In `processing-bootstrap`, write to `GITHUB_ENV` only in the fetch step,
  so that the job's run text names `GITHUB_ENV` once.
- Check the strict default and explicit `sagemaker-native-v1` feature separately,
  with locked offline tests/builds and distinct target directories. Neither
  profile's checks may be skipped or overwrite the other's release artifact.
- The `processing-bootstrap` job's network-disabled container runs tests with
  `RUST_TEST_THREADS=1`, drops SETPCAP, NET_RAW, MKNOD and SETFCAP to use the
  processing image's capability set, and sets the open-file limit to 65536. The
  binary's unit tests share one fixed directory and its lock. The native startup
  test refuses any capability outside that set. The descriptor handoff test needs
  an open-file limit above 4096.
- Each limit of a test job is twice the job's estimated time, rounded up to ten minutes. `test-part` has a 60-minute limit: the slowest part of the plan holds 1,073.5 s of tests as the durations file measured them, this host needed up to 1.42 times as long on the long tests, and set-up, start-up and collection took 64 s, which gives 1,588 s. `test-plan` has a 10-minute limit for those 64 s. `verify` has a 10-minute limit for 24 s of set-up and 145 s of later checks. `processing-bootstrap` has a 30-minute limit.

- `public-release.yml` supplies required source and regression checks. Its success
  alone is not public-release qualification: the root's GitHub release gate also
  requires the exact sanitized candidate's deployed core workflow and existing-feature
  client/integration checks before any GitHub publication. Retain those receipts in
  sibling internal devdocs; never publish cloud credentials, model/data artifacts,
  private evidence or account-bound receipts into GitHub workflow artifacts.

## Work Guidance

Update this contract when owned interfaces, configuration, side effects or boundaries change. Read indexed child contracts before editing their files.

## Verification

Use the root verification contract and the owning regressions for changed behavior.

## Child DOX Index

None.
