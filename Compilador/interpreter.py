"""Compatibility exports for source interpretation and transpilation."""

from .compilador import interpretador

interpret = interpretador


def interpret_file(input_path, output_path=None):
    with open(input_path, encoding="utf-8") as source_file:
        code = interpretador(source_file.read())
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as output_file:
            output_file.write(code)
    return code

__all__ = ["interpret", "interpret_file", "interpretador"]
