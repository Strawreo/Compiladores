"""Recursive-descent parser for the ML DSL (stdlib only)."""

from .ast import (
    Program, DatasetDecl, ModelDecl, ExperimentDecl,
    MethodDecl, Parameter, DefaultValue,
)
from .lexer import Lexer, Token


class ParseError(Exception):
    pass


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos]

    def consume(self, expected=None):
        tok = self.tokens[self.pos]
        if expected is not None and tok.type != expected:
            raise ParseError(
                f"Expected {expected} but got {tok.type} ({tok.value!r}) "
                f"at line {tok.line}:{tok.col}"
            )
        self.pos += 1
        return tok

    def consume_type(self):
        """Consume a type token: CNAME or a keyword used as a type name."""
        tok = self.tokens[self.pos]
        if tok.type in ("CNAME", "DATASET", "MODEL", "EXPERIMENT", "METHOD"):
            self.pos += 1
            return tok
        raise ParseError(
            f"Expected type name but got {tok.type} ({tok.value!r}) "
            f"at line {tok.line}:{tok.col}"
        )

    def parse(self):
        declarations = []
        while self.peek().type != "EOF":
            declarations.append(self.parse_declaration())
        return Program(declarations)

    def parse_declaration(self):
        tok = self.peek()
        if tok.type == "DATASET":
            return self.parse_dataset_decl()
        if tok.type == "MODEL":
            return self.parse_model_decl()
        if tok.type == "EXPERIMENT":
            return self.parse_experiment_decl()
        raise ParseError(
            f"Expected Dataset/Model/Experiment but got {tok.type} "
            f"at line {tok.line}:{tok.col}"
        )

    def parse_dataset_decl(self):
        self.consume("DATASET")
        dtype = self.consume("CNAME").value
        self.consume("COLON")
        name_tok = self.consume("CNAME")
        name = name_tok.value
        self.consume("LBRACE")
        methods = []
        while self.peek().type != "RBRACE":
            methods.append(self.parse_interface_method())
        self.consume("RBRACE")
        return DatasetDecl(dtype, name, methods, name_tok.line, name_tok.col)

    def parse_model_decl(self):
        self.consume("MODEL")
        mtype = self.consume("CNAME").value
        self.consume("COLON")
        name_tok = self.consume("CNAME")
        name = name_tok.value
        self.consume("LBRACE")
        methods = []
        while self.peek().type != "RBRACE":
            methods.append(self.parse_interface_method())
        self.consume("RBRACE")
        return ModelDecl(mtype, name, methods, name_tok.line, name_tok.col)

    def parse_experiment_decl(self):
        self.consume("EXPERIMENT")
        etype = self.consume("CNAME").value
        self.consume("COLON")
        name_tok = self.consume("CNAME")
        name = name_tok.value
        self.consume("LBRACE")
        methods = []
        while self.peek().type != "RBRACE":
            methods.append(self.parse_interface_method())
        self.consume("RBRACE")
        return ExperimentDecl(etype, name, methods, name_tok.line, name_tok.col)

    def parse_interface_method(self):
        self.consume("METHOD")
        name_tok = self.consume("CNAME")
        name = name_tok.value
        self.consume("LPAREN")
        params = self.parse_parameter_list()
        self.consume("RPAREN")
        self.consume("ARROW")
        return_type = self.consume_type().value
        self.consume("SEMI")
        return MethodDecl(name, params, return_type, name_tok.line, name_tok.col)

    def parse_parameter_list(self):
        params = []
        if self.peek().type == "RPAREN":
            return params
        params.append(self.parse_parameter())
        while self.peek().type == "COMMA":
            self.consume("COMMA")
            params.append(self.parse_parameter())
        return params

    def parse_parameter(self):
        ptype = self.consume_type().value
        name_tok = self.consume("CNAME")
        name = name_tok.value
        default = None
        if self.peek().type == "EQ":
            self.consume("EQ")
            default = self.parse_default_value()
        return Parameter(ptype, name, default, name_tok.line, name_tok.col)

    def parse_default_value(self):
        tok = self.peek()
        if tok.type == "CNAME":
            self.consume()
            return DefaultValue(tok.value, "ident", tok.line, tok.col)
        if tok.type == "SIGNED_NUMBER":
            self.consume()
            return DefaultValue(tok.value, "number", tok.line, tok.col)
        if tok.type == "ESCAPED_STRING":
            self.consume()
            # strip surrounding quotes
            val = tok.value[1:-1]
            return DefaultValue(val, "string", tok.line, tok.col)
        if tok.type == "LBRACKET":
            return self.parse_list_literal()
        raise ParseError(
            f"Expected default value but got {tok.type} ({tok.value!r}) "
            f"at line {tok.line}:{tok.col}"
        )

    def parse_list_literal(self):
        open_tok = self.consume("LBRACKET")
        items = []
        if self.peek().type != "RBRACKET":
            items.append(self.parse_default_value())
            while self.peek().type == "COMMA":
                self.consume("COMMA")
                items.append(self.parse_default_value())
        self.consume("RBRACKET")
        return DefaultValue(items, "list", open_tok.line, open_tok.col)


def parse_source(text):
    lexer = Lexer(text)
    tokens = lexer.tokenize()
    parser = Parser(tokens)
    return parser.parse()
