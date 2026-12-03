"""The size of the CommitPack training source that the cold fixture builds for each scripted model.

`normal_sft_cold_fixture.setup` builds its own training source before it reads the pinned public evaluation file.
The `fit_v1` pilot script needs no corpus floor and gets 200 rows; every `full_v1` script keeps 2,000 rows, as its
recipe needs at least 1,000 unique training rows. The test counts the rows built and stops `setup` with a sentinel
at the read of the evaluation file, so it needs neither that file nor `AMLAS_TEST_HUMANEVAL_PARQUET`. A second test
runs the real `publish_preparation` replay on the source of each recipe and stops at its first object write, right
after the train-row guard. That shows the guard admits 200 rows for `fit_v1` (153 train) and 2,000 for `full_v1`.
It proves the size of the fixture's source and its guard only, not a training job or the time of a heavy case.
"""

from __future__ import annotations

from types import SimpleNamespace

import normal_sft_cold_fixture as f
import pytest


class _EvaluationFileReadError(Exception):
    """Raised in place of the read of the evaluation file, right after the training source is built."""


def _setup_generator(error):
    """The half-started `normal_work` generator of the `setup` frame that the sentinel stopped."""
    trace = error.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code is f.setup.__code__:
            return trace.tb_frame.f_locals.get("generator")
        trace = trace.tb_next
    return None


@pytest.mark.parametrize(
    "variant,recipe,rows",
    [
        ("fit-only", "fit_v1", 200),
        ("", "full_v1", 2000),
        ("repeat-same", "full_v1", 2000),
        ("repeat-different", "full_v1", 2000),
        ("spec-first", "full_v1", 2000),
        ("mixed-sft-other-gen", "full_v1", 2000),
    ],
)
def test_the_training_source_size_follows_the_original_recipe_of_the_script(
    monkeypatch, tmp_path, variant, recipe, rows
):
    assert f.model_for_variant(variant).original_recipe_id == recipe
    built = []
    original_row = f.commitpack_row

    def counted_row(*args, **kwargs):
        built.append(args)
        return original_row(*args, **kwargs)

    def evaluation_file_read():
        raise _EvaluationFileReadError

    monkeypatch.setattr(f, "commitpack_row", counted_row)
    monkeypatch.setattr(f, "official_case_data", evaluation_file_read)
    monkeypatch.delenv("AMLAS_TEST_HUMANEVAL_PARQUET", raising=False)
    with pytest.raises(_EvaluationFileReadError) as stopped:
        f.setup(monkeypatch, tmp_path, variant=variant)
    generator = _setup_generator(stopped.value)
    if generator is not None:
        generator.close()
    assert len(built) == rows


class _PreparationPublishedError(Exception):
    """Raised by the first object write of `publish_preparation`, which comes right after its train-row guard."""


class _FirstWriteStops:
    def __init__(self, objects):
        self.objects = objects

    def install(self, key, raw, version=None):
        raise _PreparationPublishedError


@pytest.mark.parametrize("recipe", ["fit_v1", "full_v1"])
def test_the_preparation_guard_admits_the_source_of_each_recipe(monkeypatch, recipe):
    """The real `publish_preparation` replays the source of the recipe and passes its train-row guard.

    The first object write raises a sentinel, so the test reads no evaluation file and writes nothing.
    """
    training = b"".join(f.encoded(f.commitpack_row(index + 1)) for index in range(f.SOURCE_ROWS[recipe]))
    monkeypatch.setattr(f.commitpack_profile, "ARTIFACT_SHA256", f.sha(training))
    monkeypatch.setattr(f.commitpack_preparation, "SOURCE_BYTES", len(training))
    profile = f.commitpack_profile
    exclusions = {"schema_version": 1, **{name: [] for name in f.commitpack_preparation.EXCLUSION_KEYS}}
    source = SimpleNamespace(
        repo_id=profile.DATASET_REPO,
        revision=profile.REVISION,
        filename=profile.FILENAME,
        inspection_source=SimpleNamespace(
            artifact_ref=SimpleNamespace(
                uri="s3://fixture-bucket/raw/python.jsonl",
                version_id="fixture-version",
                sha256=f.sha(training),
            )
        ),
    )
    handle = SimpleNamespace(
        extra={
            "sources": [source],
            "catalog": SimpleNamespace(
                exclusions_ref=SimpleNamespace(uri="s3://fixture-bucket/input/exclusions.json")
            ),
            "output_prefix": "output/",
        }
    )
    state = SimpleNamespace(
        training=training,
        model=SimpleNamespace(original_recipe_id=recipe),
        objects=_FirstWriteStops({"input/exclusions.json": (None, f.encoded(exclusions))}),
    )
    with pytest.raises(_PreparationPublishedError):
        f.publish_preparation(state, handle)
