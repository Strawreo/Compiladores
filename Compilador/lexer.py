"""Lexer for the ML DSL (stdlib only)."""

import re

KEYWORDS = {"Dataset", "Model", "Experiment", "method"}

# Token specifications (order matters)
TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("WS", r"[ \t\r\n]+"),
    ("SIGNED_NUMBER", r"-?\d+(?:\.\d+)?"),
    ("ESCAPED_STRING", r'"(?:\\.|[^"\\])*"'),
    ("ARROW", r"->"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("COMMA", r","),
    ("EQ", r"="),
    ("COLON", r":"),
    ("SEMI", r";"),
    ("CNAME", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("MISMATCH", r"."),
]

TOKEN_RE = re.compile("|".join("(?P<%s>%s)" % pair for pair in TOKEN_SPEC))


class Token:
    __slots__ = ("type", "value", "line", "col")

    def __init__(self, ttype, value, line, col):
        self.type = ttype
        self.value = value
        self.line = line
        self.col = col

    def __repr__(self):
        return f"Token({self.type}, {self.value!r})"


class LexerError(Exception):
    pass


class Lexer:
    def __init__(self, text):
        self.text = text
        self.pos = 0
        self.line = 1
        self.col = 1

    def tokenize(self):
        tokens = []
        for mo in TOKEN_RE.finditer(self.text):
            ttype = mo.lastgroup
            value = mo.group()
            start_line = self.line
            start_col = self.col
            # advance line/col counters across the matched text
            self._advance(value)
            if ttype == "WS" or ttype == "COMMENT":
                continue
            if ttype == "MISMATCH":
                raise LexerError(
                    f"Unexpected character {value!r} at {start_line}:{start_col}"
                )
            if ttype == "CNAME" and value in KEYWORDS:
                ttype = value.upper()
            tokens.append(Token(ttype, value, start_line, start_col))
        tokens.append(Token("EOF", None, self.line, self.col))
        return tokens

    def _advance(self, text):
        for ch in text:
            if ch == "\n":
                self.line += 1
                self.col = 1
            else:
                self.col += 1
