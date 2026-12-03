"""CLI entry point for the ML DSL transpiler."""

import argparse
import sys

from lark.exceptions import UnexpectedInput

from .interpreter import interpret_file


def main(argv=None):
    cli = argparse.ArgumentParser(
        description="Transpile ML DSL (.lang) files into equivalent Python code."
    )
    cli.add_argument("input", help="Input .lang file")
    cli.add_argument("-o", "--output", default=None, help="Output .py file")
    args = cli.parse_args(argv)
    try:
        code = interpret_file(args.input, args.output)
    except (OSError, UnexpectedInput, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.output is None:
        print(code)
    else:
        print(f"Generated {args.output}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
