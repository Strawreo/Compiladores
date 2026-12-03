"""Compatibility exports for semantic analysis in compilador.py."""

from .compilador import (
    ENUM_TYPES,
    INTERCEPT_METHOD,
    POSITIVE_PARAMS,
    PRIMITIVE_TYPES,
    REQUIRED_METHODS,
    SUSPICIOUS_INTERCEPT_VALUE,
    SPLIT_METHODS,
    SPLIT_TOLERANCE,
    analise_semantica,
)

__all__ = [
    "ENUM_TYPES",
    "INTERCEPT_METHOD",
    "POSITIVE_PARAMS",
    "PRIMITIVE_TYPES",
    "REQUIRED_METHODS",
    "SUSPICIOUS_INTERCEPT_VALUE",
    "SPLIT_METHODS",
    "SPLIT_TOLERANCE",
    "analise_semantica",
]
