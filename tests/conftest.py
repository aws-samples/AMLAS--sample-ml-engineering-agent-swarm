"""Process-wide state must not outlive a test.

`qwen_sft._PROCESS_PINS` and `model_weight_acquisition._PROCESS_PROOFS` remember, for the life of a process, which exact
object versions were hashed in full. A test that verifies a version must not make the next test's corrupted copy of the
same version look verified, so both are emptied around every test. Modules that were never imported are left alone.

An `amlas` module that is first imported while a test has patched a name it imports with `from X import name` keeps the
patched object in its own globals; monkeypatch restores only `X.name`. Just before each test's teardown, the module-level
`from X import name` copies of `amlas` modules first imported during that test that still hold `X.name` are noted; after
the teardown, a noted copy whose `X.name` now holds another object is bound to that object. A name the module binds
again itself, a copy that already differed from its source, and modules imported before the test are left alone. An
entry of `sys.modules` that is not a module object is skipped. The set of module names taken at each test's setup is
released when that test's teardown ends, because pytest keeps every collected item until the session ends.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_PACKAGE = "amlas"
_MISSING = object()
_MODULES_BEFORE_TEST = pytest.StashKey[frozenset]()
_IMPORTED_NAMES: dict[str, tuple[tuple[str, str, str], ...]] = {}


def _reset_process_records() -> None:
    for module, name in (
        ("amlas.backends.adapters.qwen_sft", "_PROCESS_PINS"),
        ("amlas.backends.adapters.model_weight_acquisition", "_PROCESS_PROOFS"),
    ):
        loaded = sys.modules.get(module)
        records = getattr(loaded, name, None)
        if records is not None:
            records.reset()


@pytest.fixture(autouse=True)
def _fresh_process_records():
    _reset_process_records()
    yield
    _reset_process_records()


def _module_level_statements(body):
    for node in body:
        yield node
        if isinstance(node, ast.If):
            yield from _module_level_statements(node.body)
            yield from _module_level_statements(node.orelse)
        elif isinstance(node, ast.Try):
            yield from _module_level_statements(node.body)
            for handler in node.handlers:
                yield from _module_level_statements(handler.body)
            yield from _module_level_statements(node.orelse)
            yield from _module_level_statements(node.finalbody)


def _bound_names(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [alias.asname or alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return [name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name)]
    return []


def _imported_names(module):
    """(local name, source module, source name) for each module-level `from X import name` bound only there."""
    name = module.__name__
    if name in _IMPORTED_NAMES:
        return _IMPORTED_NAMES[name]
    found = []
    origin = getattr(getattr(module, "__spec__", None), "origin", None)
    if origin and origin.endswith(".py"):
        statements = list(_module_level_statements(ast.parse(Path(origin).read_bytes()).body))
        bindings = {}
        for node in statements:
            for bound in _bound_names(node):
                bindings[bound] = bindings.get(bound, 0) + 1
        for node in statements:
            if not isinstance(node, ast.ImportFrom) or any(alias.name == "*" for alias in node.names):
                continue
            source = importlib.util.resolve_name("." * node.level + (node.module or ""), module.__package__)
            for alias in node.names:
                local = alias.asname or alias.name
                if bindings.get(local) == 1:
                    found.append((local, source, alias.name))
    _IMPORTED_NAMES[name] = tuple(found)
    return _IMPORTED_NAMES[name]


def _first_import_copies(before):
    """Each from-import copy, in a module first imported during the test, that still holds its source's object."""
    copies = []
    for name, module in list(sys.modules.items()):
        if name in before or not isinstance(module, types.ModuleType):
            continue
        if name != _PACKAGE and not name.startswith(_PACKAGE + "."):
            continue
        for local, source_name, attribute in _imported_names(module):
            source = sys.modules.get(source_name)
            value = vars(module).get(local, _MISSING)
            if source is not None and value is not _MISSING and getattr(source, attribute, _MISSING) is value:
                copies.append((module, local, source, attribute, value))
    return copies


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item):
    item.stash[_MODULES_BEFORE_TEST] = frozenset(sys.modules)
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    # Before the fixtures' teardown: note the copies. After it, monkeypatch has restored the source attributes, and a
    # copy whose source now holds another object took a value that was patched in when the module was first imported.
    before = item.stash.get(_MODULES_BEFORE_TEST, None)
    copies = _first_import_copies(before) if before is not None else []
    try:
        return (yield)
    finally:
        # The item stays in `session.items` until the session ends; drop its snapshot so it does not live as long.
        if _MODULES_BEFORE_TEST in item.stash:
            del item.stash[_MODULES_BEFORE_TEST]
        for module, local, source, attribute, value in copies:
            current = getattr(source, attribute, _MISSING)
            if (
                current is not _MISSING
                and current is not value
                and vars(module).get(local, _MISSING) is value
            ):
                setattr(module, local, current)
