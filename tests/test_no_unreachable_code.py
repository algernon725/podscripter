#!/usr/bin/env python3
"""
Guard against the class of defect found in v0.12.0 and fixed in v0.12.1.

`_transformer_based_restoration()` (now `_split_and_punctuate()`) had an early `return` inside its
`if language == 'es':` block, leaving the following 242 lines permanently
unreachable. The suite stayed green the whole time, because the dead region's
helpers were unit-tested directly while never running in production.

This test is the AST scan that found it, kept as a permanent check:
no statement may follow a terminating statement inside the same block.

It also verifies that every module-level function in the core modules has a
caller in production code. Tests don't count: their calls kept unused functions
looking alive until v0.24.0 (#48).
"""

import ast
import pathlib

import pytest

pytestmark = pytest.mark.core

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Modules owned by this project (excludes tests, which are collected separately).
SOURCE_FILES = [
    "podscripter.py",
    "punctuation_restorer.py",
    "sentence_splitter.py",
    "sentence_formatter.py",
    "speaker_diarization.py",
    "domain_utils.py",
    "language_support.py",
]

TERMINATORS = (ast.Return, ast.Raise, ast.Break, ast.Continue)

# Blocks that a terminating statement ends.
BLOCK_FIELDS = ("body", "orelse", "finalbody")


def _iter_blocks(tree):
    """Yield (node, field_name, statement_list) for every statement block."""
    for node in ast.walk(tree):
        for field in BLOCK_FIELDS:
            block = getattr(node, field, None)
            if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                yield node, field, block


@pytest.mark.parametrize("filename", SOURCE_FILES)
def test_no_statements_after_a_terminator(filename):
    """No code may sit after a return/raise/break/continue in the same block."""
    path = REPO_ROOT / filename
    tree = ast.parse(path.read_text())

    unreachable = []
    for node, field, block in _iter_blocks(tree):
        for index, stmt in enumerate(block[:-1]):
            if isinstance(stmt, TERMINATORS):
                dead = block[index + 1:]
                unreachable.append(
                    f"{filename}:{stmt.lineno} — {type(stmt).__name__} in "
                    f"{type(node).__name__}.{field} leaves lines "
                    f"{dead[0].lineno}-{dead[-1].end_lineno} unreachable "
                    f"({len(dead)} statements)"
                )

    assert not unreachable, "Unreachable code found:\n  " + "\n  ".join(unreachable)


# Public functions that nothing in the pipeline calls.
PUBLIC_API = {
    "podscripter.py": {"transcribe", "get_supported_languages"},
    "language_support.py": {"tailored_languages"},
}


def _module_level_functions(tree):
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _production_references():
    """Every (filename, function) that production code uses.

    Names are resolved through each file's imports, aliases included, so a method
    `self.helper()` doesn't count as a use of a module-level `helper()`. The import
    alone is not a use, and neither is a function calling itself.
    """
    used = set()
    for filename in SOURCE_FILES:
        tree = ast.parse((REPO_ROOT / filename).read_text())
        own = _module_level_functions(tree)
        names = {name: (filename, name) for name in own}
        modules = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names[alias.asname or alias.name] = (f"{node.module}.py", alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    modules[alias.asname or alias.name] = f"{alias.name}.py"

        for top in tree.body:
            itself = (filename, top.name) if own.get(getattr(top, "name", None)) is top else None
            for node in ast.walk(top):
                target = None
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    target = names.get(node.id)
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    module = modules.get(node.value.id)
                    target = (module, node.attr) if module else None
                if target and target != itself:
                    used.add(target)
    return used


@pytest.mark.parametrize("filename", SOURCE_FILES)
def test_no_orphaned_module_level_functions(filename):
    """Every module-level function must be used by production code or be public API."""
    functions = _module_level_functions(ast.parse((REPO_ROOT / filename).read_text()))
    public = PUBLIC_API.get(filename, set())
    assert public <= functions.keys(), f"PUBLIC_API lists missing functions: {public - functions.keys()}"

    used = _production_references()
    orphans = [
        f"{filename}:{node.lineno} — {name}()"
        for name, node in functions.items()
        if name not in public and (filename, name) not in used
    ]

    assert not orphans, (
        "Module-level functions with no caller in production code (delete them with "
        "their tests, or add them to PUBLIC_API):\n  " + "\n  ".join(orphans)
    )
