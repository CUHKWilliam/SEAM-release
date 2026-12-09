"""Load, parse, and compile SEAM stage constraint programs."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from textwrap import dedent

import numpy as np

DEBUG_TRACE_LINE = re.compile(
    r"^[ \t]*import\s+ipdb\s*;\s*ipdb\.set_trace\(\)[ \t]*\r?\n?",
    re.MULTILINE,
)
PYTHON_BLOCK = re.compile(
    r"^[ \t]*```[^\n]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)
ANSWER_BLOCK = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)


def strip_debug_traces(source: str) -> str:
    """Remove leftover interactive ipdb breakpoints from cached programs."""
    return DEBUG_TRACE_LINE.sub("", source)


def extract_answer_block(text: str) -> str:
    """Extract the content inside `<answer>...</answer>`, or return stripped text."""
    match = ANSWER_BLOCK.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_python_blocks(text: str) -> list[str]:
    """Return fenced code blocks from model output, or the raw text if unfenced."""
    blocks = [dedent(block).strip() for block in PYTHON_BLOCK.findall(text)]
    blocks = [block for block in blocks if block]
    if blocks:
        return blocks
    stripped = dedent(text).strip()
    return [stripped] if stripped else []


def exec_safe(code_str: str, gvars: dict | None = None, lvars: dict | None = None, *, filename: str = "<seam>"):
    """Execute a trusted SEAM program with nested exec/eval disabled."""
    namespace = dict(gvars or {})
    namespace.setdefault("np", np)

    def _disabled(*args, **kwargs):
        return None

    namespace.update(exec=_disabled, eval=_disabled)
    locals_dict = {} if lvars is None else lvars
    exec(compile(code_str, filename, "exec"), namespace, locals_dict)
    return locals_dict


def load_stage_program(source_or_path: str | Path, bindings: dict, *, return_code: bool = False):
    """Load numbered `stage_*` constraint functions from a file or source string."""
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str) and "\n" not in source_or_path and Path(source_or_path).is_file()
    ):
        path = Path(source_or_path)
        source = strip_debug_traces(path.read_text())
        filename = str(path)
    else:
        source = strip_debug_traces(str(source_or_path))
        filename = "<seam-stage>"

    definitions = exec_safe(source, bindings, {}, filename=filename)
    definitions.pop("__doc__", None)
    functions = [fn for name, fn in definitions.items() if callable(fn) and not name.startswith("_")]
    if return_code:
        return {"func": functions, "code": source}
    return functions


def compile_cost_expression(response_text: str, bindings: dict):
    """Compile a SEAM `<answer>cost1 + cost2</answer>` expression into a zero-arg callable."""
    expr = extract_answer_block(response_text)
    ast.parse(expr, mode="eval")
    source = f"def cost():\n    return {expr}\n"
    definitions = exec_safe(source, bindings, {}, filename="<seam-cost>")
    return definitions["cost"]
