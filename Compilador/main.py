"""CLI entry point for the ML DSL transpiler.

Usage:
    python -m Compilador.main entrada.lang [saida.py]
"""

import argparse
import sys

from .interpreter import interpret_file


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Transpile ML DSL (.lang) files into equivalent Python code."
    )
    parser.add_argument("input", help="Input .lang file")
    parser.add_argument(
        "-o", "--output", default=None, help="Output .py file (default: print to stdout)"
    )
    args = parser.parse_args(argv)

    try:
        code = interpret_file(args.input, args.output)
    except FileNotFoundError as exc:
        print(f"Error: file not found: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output is None:
        print(code)
    else:
        print(f"Generated {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
