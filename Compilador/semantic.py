"""Analisador semântico da DSL de ML (etapa entre o parser e o interpretador).

Recebe o ``Program`` de ``Compilador/ast.py`` (produzido por ``parser.py``),
monta a tabela de símbolos e verifica as regras semânticas. Não gera nem
executa código.

Uso::

    from Compilador.semantic import analyze, analyze_source

    result = analyze(program)          # Program já parseado
    result = analyze_source(texto)     # parse + análise
    if not result.ok:
        for diag in result.errors:
            print(diag)
    result.to_json()                   # tabela + diagnósticos em JSON

Erros (código ``E...``) impedem a execução; avisos (``W...``) não.

Códigos:
    E101 nome de instância duplicado      E102 método duplicado no bloco
    E103 parâmetro duplicado no método    E201 Model sem train/predict
    E202 Experiment sem run               E301 referência a bloco inexistente
    E302 bloco referenciado de outro tipo E401 valor incompatível com o tipo
    E402 valor fora do tipo enumerado     E501 proporções de split inválidas
    E502 parâmetro que deve ser > 0
    W601 identificador de tipo desconhecido (não verificável)
    W602 split sem valor padrão (soma não verificável)
    W603 Dataset/Model não referenciado por nenhum Experiment
    W604 IntegerList vazia                W605 intercepto de zeros em add_intercept

CLI::

    python -m Compilador.semantic arquivo.lang [--json]
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .ast import DatasetDecl, ExperimentDecl, ModelDecl, Program

# ====================================================================== #
# Configuração (edite aqui para estender a linguagem)
# ====================================================================== #

#: Tipos primitivos com regra de compatibilidade própria.
PRIMITIVE_TYPES = {"Integer", "Real", "String", "IntegerList"}

#: Tipos enumerados -> valores válidos (identificadores).
#: Preenchido a partir de exemplo_pollutn.lang, exemplo_perceptron.lang e
#: exemplo_elm_regressao.lang.
ENUM_TYPES: Dict[str, set] = {
    "Partition": {"train", "validation", "test"},
    "Metric": {"MSE"},
    "ActivationFunction": {"sigmoid"},
    "ScalingScope": {"all_partitions"},
    "TargetScalingScope": {"train_and_validation", "unchanged"},
    "WeightInitialization": {"random"},
    "RandomInitialization": {"numpy_uniform"},
    "TargetRestoration": {"training_target_min_max"},
    # Coluna de intercepto em add_intercept. Train/Validation/Test também
    # aparecem como tipos de dado sem valor padrão (ex.: `Train X`); a
    # verificação de enum só ocorre quando há valor padrão.
    "Train": {"ones", "zeros"},
    "Validation": {"ones", "zeros"},
    "Test": {"ones", "zeros"},
}

#: Métodos obrigatórios por categoria de bloco.
REQUIRED_METHODS: Dict[str, tuple] = {
    "Model": ("train", "predict"),
    "Experiment": ("run",),
}

#: Parâmetros (por nome) cujos valores numéricos devem ser > 0.
POSITIVE_PARAMS = {"hidden_neurons", "max_dimension", "step_ahead"}

#: Métodos cujos parâmetros são proporções que somam 1.
SPLIT_METHODS = {"split"}
SPLIT_TOLERANCE = 1e-9

#: Método de intercepto e valor suspeito (W605).
INTERCEPT_METHOD = "add_intercept"
SUSPICIOUS_INTERCEPT_VALUE = "zeros"

# ====================================================================== #
# Estruturas de saída (serializáveis em JSON via to_dict / to_json)
# ====================================================================== #

ERROR = "error"
WARNING = "warning"


@dataclass
class Diagnostic:
    code: str
    severity: str  # "error" | "warning"
    message: str
    line: Optional[int] = None
    col: Optional[int] = None
    location: str = ""  # ex.: "pollution_forecast.run(step_ahead)"

    def __str__(self):
        pos = f"linha {self.line}, coluna {self.col}" if self.line else "posição desconhecida"
        kind = "erro" if self.severity == ERROR else "aviso"
        where = f" em {self.location}" if self.location else ""
        return f"{pos}: {kind} {self.code}{where}: {self.message}"


@dataclass
class ResolvedValue:
    """Valor padrão já convertido e classificado.

    kind:
        int | real | string | int_list | list  -> literal convertido
        enum   -> identificador válido do tipo enumerado do parâmetro
        ref    -> identificador que aponta para um bloco (ver ``ref``)
        ident  -> identificador não verificável (tipo desconhecido)
        invalid -> valor rejeitado por algum erro (ver ``errors``)
    """

    kind: str
    value: Any
    raw: Any
    ref: Optional[Dict[str, str]] = None  # {"category", "type", "name"}
    line: Optional[int] = None
    col: Optional[int] = None


@dataclass
class ParamSymbol:
    type: str
    name: str
    default: Optional[ResolvedValue] = None
    line: Optional[int] = None
    col: Optional[int] = None


@dataclass
class MethodSymbol:
    name: str
    return_type: str
    params: List[ParamSymbol] = field(default_factory=list)
    line: Optional[int] = None
    col: Optional[int] = None

    def param(self, name) -> Optional[ParamSymbol]:
        for p in self.params:
            if p.name == name:
                return p
        return None


@dataclass
class BlockSymbol:
    category: str  # "Dataset" | "Model" | "Experiment"
    type: str      # ex.: "TimeSeries"
    name: str      # nome da instância, ex.: "pollution"
    methods: Dict[str, MethodSymbol] = field(default_factory=dict)
    line: Optional[int] = None
    col: Optional[int] = None


@dataclass
class SymbolTable:
    blocks: Dict[str, BlockSymbol] = field(default_factory=dict)

    def get(self, name) -> Optional[BlockSymbol]:
        return self.blocks.get(name)

    def by_category(self, category) -> List[BlockSymbol]:
        return [b for b in self.blocks.values() if b.category == category]

    @property
    def datasets(self):
        return self.by_category("Dataset")

    @property
    def models(self):
        return self.by_category("Model")

    @property
    def experiments(self):
        return self.by_category("Experiment")


class SemanticError(Exception):
    """Levantada por ``SemanticResult.raise_if_errors`` quando há erros."""

    def __init__(self, result: "SemanticResult"):
        self.result = result
        lines = [str(d) for d in result.errors]
        super().__init__(
            f"{len(lines)} erro(s) semântico(s):\n" + "\n".join(lines)
        )


@dataclass
class SemanticResult:
    symbols: SymbolTable
    errors: List[Diagnostic] = field(default_factory=list)
    warnings: List[Diagnostic] = field(default_factory=list)
    #: A mesma AST recebida, intacta (não entra no JSON).
    program: Optional[Program] = field(default=None, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_errors(self):
        if self.errors:
            raise SemanticError(self)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "errors": [asdict(d) for d in self.errors],
            "warnings": [asdict(d) for d in self.warnings],
            "symbols": asdict(self.symbols),
        }

    def to_json(self, **kwargs) -> str:
        kwargs.setdefault("indent", 2)
        kwargs.setdefault("ensure_ascii", False)
        return json.dumps(self.to_dict(), **kwargs)


# ====================================================================== #
# Analisador
# ====================================================================== #

_CATEGORY = {DatasetDecl: "Dataset", ModelDecl: "Model", ExperimentDecl: "Experiment"}


def _block_type(decl):
    if isinstance(decl, DatasetDecl):
        return decl.dtype
    if isinstance(decl, ModelDecl):
        return decl.mtype
    return decl.etype


def _pos(node):
    return getattr(node, "line", None), getattr(node, "col", None)


def _number(raw):
    """Converte o texto de SIGNED_NUMBER em int ou float."""
    return float(raw) if "." in raw else int(raw)


def _is_int_literal(default):
    return default.kind == "number" and "." not in default.value


def _plain(default):
    """DefaultValue -> valor Python simples (para listas/literais)."""
    if default.kind == "number":
        return _number(default.value)
    if default.kind == "list":
        return [_plain(item) for item in default.value]
    return default.value


def _describe(default):
    return {
        "number": "número",
        "string": "string",
        "ident": "identificador",
        "list": "lista",
    }.get(default.kind, default.kind)


class SemanticAnalyzer:
    def __init__(self):
        self.errors: List[Diagnostic] = []
        self.warnings: List[Diagnostic] = []
        self.table = SymbolTable()
        self.block_types: Dict[str, str] = {}  # tipo -> categoria
        self.referenced: set = set()           # blocos referenciados por Experiments
        self.declared: Dict[str, tuple] = {}   # nome -> (categoria, tipo), 1ª declaração

    # -------------------------------------------------------------- #
    def error(self, code, message, node=None, location=""):
        line, col = _pos(node)
        self.errors.append(Diagnostic(code, ERROR, message, line, col, location))

    def warn(self, code, message, node=None, location=""):
        line, col = _pos(node)
        self.warnings.append(Diagnostic(code, WARNING, message, line, col, location))

    # -------------------------------------------------------------- #
    def analyze(self, program: Program) -> SemanticResult:
        decls = list(program.declarations)

        # Passo 1: declarações de blocos (nomes e tipos), para permitir
        # referências a blocos declarados depois do uso.
        first_decl = {}
        for decl in decls:
            category = _CATEGORY[type(decl)]
            self.block_types.setdefault(_block_type(decl), category)
            if decl.name in first_decl:
                prev = first_decl[decl.name]
                self.error(
                    "E101",
                    f"nome de instância '{decl.name}' já declarado "
                    f"(linha {prev.line}, coluna {prev.col}, "
                    f"{_CATEGORY[type(prev)]} {_block_type(prev)})",
                    decl, decl.name,
                )
            else:
                first_decl[decl.name] = decl
                self.declared[decl.name] = (category, _block_type(decl))

        # Passo 2: conteúdo de cada bloco.
        for decl in decls:
            block = self._analyze_block(decl)
            if first_decl.get(decl.name) is decl:
                self.table.blocks[decl.name] = block

        # Passo 3: blocos não usados.
        for block in self.table.blocks.values():
            if block.category in ("Dataset", "Model") and block.name not in self.referenced:
                self.warn(
                    "W603",
                    f"{block.category} '{block.name}' não é referenciado por nenhum Experiment",
                    block, block.name,
                )

        key = lambda d: (d.line or 0, d.col or 0)
        return SemanticResult(
            symbols=self.table,
            errors=sorted(self.errors, key=key),
            warnings=sorted(self.warnings, key=key),
            program=program,
        )

    # -------------------------------------------------------------- #
    def _analyze_block(self, decl) -> BlockSymbol:
        category = _CATEGORY[type(decl)]
        line, col = _pos(decl)
        block = BlockSymbol(category, _block_type(decl), decl.name, {}, line, col)

        for method in decl.methods:
            loc = f"{decl.name}.{method.name}"
            msym = self._analyze_method(block, method, loc)
            if method.name in block.methods:
                prev = block.methods[method.name]
                self.error(
                    "E102",
                    f"método '{method.name}' já declarado neste bloco "
                    f"(linha {prev.line}, coluna {prev.col})",
                    method, loc,
                )
            else:
                block.methods[method.name] = msym

        for required in REQUIRED_METHODS.get(category, ()):
            if required not in block.methods:
                code = "E201" if category == "Model" else "E202"
                self.error(
                    code,
                    f"{category} '{decl.name}' deve declarar o método '{required}'",
                    decl, decl.name,
                )
        return block

    def _analyze_method(self, block, method, loc) -> MethodSymbol:
        line, col = _pos(method)
        msym = MethodSymbol(method.name, method.return_type, [], line, col)
        seen = {}
        for param in method.params:
            ploc = f"{loc}({param.name})"
            if param.name in seen:
                prev = seen[param.name]
                self.error(
                    "E103",
                    f"parâmetro '{param.name}' já declarado neste método "
                    f"(linha {prev.line}, coluna {prev.col})",
                    param, ploc,
                )
                continue
            seen[param.name] = param
            pline, pcol = _pos(param)
            resolved = None
            if param.default is not None:
                resolved = self._check_default(block, method, param, ploc)
                self._check_domain(method, param, ploc)
            msym.params.append(ParamSymbol(param.ptype, param.name, resolved, pline, pcol))

        if method.name in SPLIT_METHODS:
            self._check_split(method, loc)
        return msym

    # -------------------------------------------------------------- #
    # Tipos dos valores padrão
    # -------------------------------------------------------------- #
    def _check_default(self, block, method, param, loc) -> ResolvedValue:
        d = param.default
        ptype = param.ptype
        line, col = _pos(d)

        def make(kind, value, ref=None):
            return ResolvedValue(kind, value, _plain(d), ref, line, col)

        def incompatible(expected):
            self.error(
                "E401",
                f"parâmetro '{param.name}' do tipo {ptype} espera {expected}, "
                f"mas recebeu {_describe(d)} {self._show(d)}",
                d, loc,
            )
            return make("invalid", _plain(d))

        # Primitivos
        if ptype == "Integer":
            if _is_int_literal(d):
                return make("int", _number(d.value))
            return incompatible("um inteiro")
        if ptype == "Real":
            if d.kind == "number":
                return make("real", float(d.value))
            return incompatible("um número inteiro ou decimal")
        if ptype == "String":
            if d.kind == "string":
                return make("string", d.value)
            return incompatible("uma string")
        if ptype == "IntegerList":
            if d.kind != "list" or not all(_is_int_literal(i) for i in d.value):
                return incompatible("uma lista de inteiros")
            if not d.value:
                self.warn("W604", f"IntegerList '{param.name}' está vazia", d, loc)
            return make("int_list", [int(i.value) for i in d.value])

        # Referência a bloco (tipo do parâmetro é o tipo de um bloco declarado)
        if ptype in self.block_types:
            if d.kind != "ident":
                return incompatible(f"o nome de um bloco do tipo {ptype}")
            return self._resolve_ref(block, param, loc, make, required=True)

        # Enumerados
        if ptype in ENUM_TYPES:
            valid = ENUM_TYPES[ptype]
            if d.kind != "ident":
                return incompatible(f"um valor de {ptype} ({self._list(valid)})")
            if d.value not in valid:
                self.error(
                    "E402",
                    f"valor '{d.value}' inválido para {ptype}; "
                    f"valores válidos: {self._list(valid)}",
                    d, loc,
                )
                return make("invalid", d.value)
            if (method.name == INTERCEPT_METHOD
                    and d.value == SUSPICIOUS_INTERCEPT_VALUE):
                self.warn(
                    "W605",
                    f"'{param.name}' usa coluna de intercepto '{d.value}'; o "
                    f"intercepto normalmente é uma coluna de uns (ones), como "
                    f"nas demais partições",
                    d, loc,
                )
            return make("enum", d.value)

        # Tipo desconhecido
        if d.kind == "ident":
            return self._resolve_ref(block, param, loc, make, required=False)
        if d.kind == "number":
            return make("int" if _is_int_literal(d) else "real", _number(d.value))
        if d.kind == "string":
            return make("string", d.value)
        return make("list", _plain(d))

    def _resolve_ref(self, block, param, loc, make, required):
        d = param.default
        target = self.declared.get(d.value)
        if target is None:
            if required:
                self.error(
                    "E301",
                    f"'{d.value}' não é um bloco declarado; o parâmetro "
                    f"'{param.name}' espera uma instância de {param.ptype}",
                    d, loc,
                )
                return make("invalid", d.value)
            self.warn(
                "W601",
                f"não é possível verificar '{d.value}': o tipo {param.ptype} "
                f"não é primitivo, enumerado nem tipo de bloco declarado",
                d, loc,
            )
            return make("ident", d.value)

        category, btype = target
        if btype != param.ptype:
            self.error(
                "E302",
                f"'{d.value}' é {category} {btype}, mas o parâmetro "
                f"'{param.name}' espera {param.ptype}",
                d, loc,
            )
            return make("invalid", d.value)
        if block.category == "Experiment":
            self.referenced.add(d.value)
        return make("ref", d.value, {"category": category, "type": btype, "name": d.value})

    # -------------------------------------------------------------- #
    # Regras de domínio
    # -------------------------------------------------------------- #
    def _check_domain(self, method, param, loc):
        if param.name not in POSITIVE_PARAMS:
            return
        d = param.default
        items = d.value if d.kind == "list" else [d]
        for item in items:
            if item.kind == "number" and _number(item.value) <= 0:
                self.error(
                    "E502",
                    f"'{param.name}' deve ser maior que 0, mas recebeu {item.value}",
                    item, loc,
                )

    def _check_split(self, method, loc):
        values = []
        for param in method.params:
            d = param.default
            ploc = f"{loc}({param.name})"
            if d is None:
                self.warn(
                    "W602",
                    f"proporção '{param.name}' sem valor padrão; não é possível "
                    f"verificar se o split soma 1",
                    param, ploc,
                )
                return
            if d.kind != "number":
                return  # já reportado como E401
            value = float(d.value)
            if not 0.0 <= value <= 1.0:
                self.error(
                    "E501",
                    f"proporção '{param.name}' = {d.value} fora do intervalo [0, 1]",
                    d, ploc,
                )
                return
            values.append(value)
        if values and abs(sum(values) - 1.0) > SPLIT_TOLERANCE:
            names = " + ".join(p.name for p in method.params)
            self.error(
                "E501",
                f"as proporções do split devem somar 1, mas {names} = "
                f"{sum(values):g}",
                method, loc,
            )

    # -------------------------------------------------------------- #
    @staticmethod
    def _list(values):
        return ", ".join(sorted(values))

    @staticmethod
    def _show(d):
        if d.kind == "string":
            return f'"{d.value}"'
        if d.kind == "list":
            return "[" + ", ".join(SemanticAnalyzer._show(i) for i in d.value) + "]"
        return str(d.value)


def analyze(program: Program) -> SemanticResult:
    """Analisa um ``Program`` (de ``parser.parse_source``)."""
    return SemanticAnalyzer().analyze(program)


def analyze_source(text: str) -> SemanticResult:
    """Faz o parse de ``text`` e analisa. Erros de sintaxe (``LexerError``,
    ``ParseError``) são propagados sem alteração."""
    from .parser import parse_source

    return analyze(parse_source(text))


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Analisador semântico da DSL de ML.")
    ap.add_argument("input", help="arquivo .lang")
    ap.add_argument("--json", action="store_true", help="imprime o resultado em JSON")
    args = ap.parse_args(argv)

    with open(args.input, "r", encoding="utf-8") as fh:
        result = analyze_source(fh.read())

    if args.json:
        print(result.to_json())
    else:
        for diag in result.errors + result.warnings:
            print(f"{args.input}: {diag}")
        print(f"{len(result.errors)} erro(s), {len(result.warnings)} aviso(s)")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
