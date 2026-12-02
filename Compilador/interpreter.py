"""Interpreter / transpiler orchestration for the ML DSL."""

from .parser import parse_source
from .codegen import Codegen


def interpret(source_text):
    """Parse DSL source text and return generated Python code (str)."""
    program = parse_source(source_text)
    return Codegen().generate(program)


def interpret_file(input_path, output_path=None):
    """Read a .lang file, transpile it, and optionally write the .py output."""
    with open(input_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    python_code = interpret(source)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(python_code)
    return python_code
