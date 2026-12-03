"""Compatibility export for Lark's lexical error."""

from lark.exceptions import UnexpectedCharacters

LexerError = UnexpectedCharacters

__all__ = ["LexerError"]
