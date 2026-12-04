"""AST nodes for the ML DSL (grammar version 3)."""


class DefaultValue:
    """A simple default value: identifier, number, string or list."""

    def __init__(self, value, kind, line=None, col=None):
        # kind in {'ident', 'number', 'string', 'list'}
        self.value = value
        self.kind = kind
        self.line = line  # source position (optional)
        self.col = col

    def __repr__(self):
        return f"DefaultValue({self.value!r}, {self.kind!r})"


class Parameter:
    """A method parameter: type name [= default]."""

    def __init__(self, ptype, name, default=None, line=None, col=None):
        self.ptype = ptype
        self.name = name
        self.default = default  # DefaultValue or None
        self.line = line
        self.col = col

    def __repr__(self):
        return f"Parameter({self.ptype} {self.name} = {self.default!r})"


class MethodDecl:
    """A method declaration: method name(params) -> Return;"""

    def __init__(self, name, params, return_type, line=None, col=None):
        self.name = name
        self.params = params       # list[Parameter]
        self.return_type = return_type
        self.line = line
        self.col = col

    def __repr__(self):
        return f"MethodDecl({self.name}({self.params}) -> {self.return_type})"


class DatasetDecl:
    """Dataset Type: Name { methods }"""

    def __init__(self, dtype, name, methods, line=None, col=None):
        self.dtype = dtype
        self.name = name
        self.methods = methods  # list[MethodDecl]
        self.line = line
        self.col = col

    def __repr__(self):
        return f"DatasetDecl({self.dtype} {self.name}: {self.methods})"


class ModelDecl:
    """Model Type: Name { methods }"""

    def __init__(self, mtype, name, methods, line=None, col=None):
        self.mtype = mtype
        self.name = name
        self.methods = methods  # list[MethodDecl]
        self.line = line
        self.col = col

    def __repr__(self):
        return f"ModelDecl({self.mtype} {self.name}: {self.methods})"


class ExperimentDecl:
    """Experiment Type: Name { methods }"""

    def __init__(self, etype, name, methods, line=None, col=None):
        self.etype = etype
        self.name = name
        self.methods = methods  # list[MethodDecl]
        self.line = line
        self.col = col

    def __repr__(self):
        return f"ExperimentDecl({self.etype} {self.name}: {self.methods})"


class Program:
    """Top-level program: list of declarations."""

    def __init__(self, declarations):
        self.declarations = declarations  # list[Decl]
