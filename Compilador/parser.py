"""Compatibility exports for the parser embedded in compilador.py."""

from .compilador import gramatica, parser

parse_source = parser.parse

__all__ = ["gramatica", "parse_source", "parser"]
