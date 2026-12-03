#!/usr/bin/env python3
"""Fetch only the five immutable public metadata files for real CPU regressions."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import time
import urllib.error
from pathlib import Path

from amlas.data_eng.model_weight_manifest import expected_model_weight_manifest
from amlas.tools.research.public_fetch import PublicFetchError, stream_public_binary

_METADATA_NAMES = frozenset(
    {
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    }
)
# The same attempts, pauses, statuses and standard-library error classes as the evaluation file in
# qwen_cpu_test_case_file.py. The guarded transport reports both transport faults and refusals as PublicFetchError;
# _retried_fetch_error tries only its transport faults again. A refusal, among them HTTP 404 and a body above the
# byte budget (the pinned size), and a size or SHA256 mismatch after the fetch each refuse at once.
_ATTEMPTS = 3
_DELAYS = (1.0, 3.0)
_RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_RETRIED = (urllib.error.URLError, http.client.HTTPException, OSError)


class MetadataFetchError(RuntimeError):
    """A metadata file could not be fetched in the stated attempts; no partial file is left."""


def _retried_fetch_error(error: PublicFetchError) -> bool:
    """Whether a PublicFetchError of the guarded transport is a transport fault that is tried again.

    The transport's message text is its only signal. Tried again: a message that starts with
    ``anonymous HTTPS retrieval failed (`` (an exception in the request loop), one that contains
    ``deadline exceeded``, exactly ``binary response was truncated``, and ``public data source returned
    HTTP <n>`` for a status in ``_RETRY_STATUS``. Every other message, such as HTTP 404 or a body above
    its byte budget, is a refusal and is raised unchanged on the first attempt.
    """
    message = str(error)
    if message.startswith("anonymous HTTPS retrieval failed ("):
        return True
    if "deadline exceeded" in message or message == "binary response was truncated":
        return True
    prefix = "public data source returned HTTP "
    status = message[len(prefix) :] if message.startswith(prefix) else ""
    return status.isascii() and status.isdigit() and int(status) in _RETRY_STATUS


def metadata_manifest() -> tuple[dict, ...]:
    expected = expected_model_weight_manifest("qwen3_5_9b", "1")
    refs = tuple(ref for ref in expected["files"] if ref["path"] in _METADATA_NAMES)
    if (
        len(refs) != 5
        or {ref["path"] for ref in refs} != _METADATA_NAMES
        or any(ref["role"] == "weight_shard" for ref in refs)
    ):
        raise ValueError("fixed CPU metadata manifest refused")
    return refs


def _fetch(url: str, target: Path, ref: dict, *, attempts: int, pause) -> None:
    """Write the file at ``target`` or raise; an attempt that ends without a complete file removes its file.

    A file that is already gone counts as removed. If the removal fails for another reason, the error that
    ended the attempt is raised and no further attempt is made.
    """
    reason = "no attempt made"
    made = 0
    for attempt in range(attempts):
        if attempt:
            pause(_DELAYS[min(attempt, len(_DELAYS)) - 1])
        made += 1
        # Opened outside the retried call: a refused open is never taken for a failed fetch.
        stream = target.open("xb")
        complete = False
        ended = None
        removal_failed = False
        try:
            with stream:
                stream_public_binary(url, stream, max_bytes=ref["byte_count"], timeout=90)
            complete = True
            return
        except PublicFetchError as error:
            if not _retried_fetch_error(error):
                raise
            ended = error
        except _RETRIED as error:
            ended = error
        finally:
            if not complete:
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    removal_failed = True
        if removal_failed:
            raise ended
        reason = f"{type(ended).__name__}: {getattr(ended, 'reason', ended)}"
    raise MetadataFetchError(
        f"{ref['path']}: fetch failed after {made} attempt{'s' if made != 1 else ''}: {reason}"
    )


def provision_metadata(destination: Path, *, attempts: int = _ATTEMPTS, pause=time.sleep) -> dict:
    """A new directory only; never download tensors or accept caller model selectors."""
    expected = expected_model_weight_manifest("qwen3_5_9b", "1")
    refs = metadata_manifest()
    destination.mkdir(mode=0o700, parents=False, exist_ok=False)
    files = []
    for ref in refs:
        url = f"https://huggingface.co/{expected['repo_id']}/resolve/{expected['revision']}/{ref['path']}"
        _fetch(url, destination / ref["path"], ref, attempts=attempts, pause=pause)
        raw = (destination / ref["path"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) != ref["byte_count"] or digest != ref["sha256"]:
            raise ValueError("pinned CPU metadata integrity mismatch")
        files.append({"path": ref["path"], "byte_count": len(raw), "sha256": digest, "role": ref["role"]})
    return {
        "catalog_id": "qwen3_5_9b",
        "catalog_version": "1",
        "revision": expected["revision"],
        "files": files,
        "weight_shards_downloaded": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(provision_metadata(args.destination), sort_keys=True))


if __name__ == "__main__":
    main()
