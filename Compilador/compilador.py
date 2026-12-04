"""Compilador procedural da DSL de ML."""

from lark import Lark, Tree

# 1. Geração do parser
# ---------------------------------------------------------------------------
gramatica = r"""
start: declaration+ -> program

?declaration: dataset_decl
            | model_decl
            | experiment_decl

dataset_decl: "Dataset" CNAME ":" CNAME "{" interface_method+ "}" -> dataset_decl
model_decl: "Model" CNAME ":" CNAME "{" interface_method+ "}" -> model_decl
experiment_decl: "Experiment" CNAME ":" CNAME "{" interface_method+ "}" -> experiment_decl

interface_method: "method" CNAME "(" parameter_list? ")" "->" CNAME ";" -> method
parameter_list: parameter ("," parameter)*
parameter: CNAME CNAME ("=" default_value)? -> parameter

?default_value: CNAME -> ident
              | SIGNED_NUMBER -> number
              | ESCAPED_STRING -> string
              | list_literal

list_literal: "[" list_items? "]" -> list
list_items: default_value ("," default_value)*

%import common.CNAME
%import common.SIGNED_NUMBER
%import common.ESCAPED_STRING
%import common.WS

COMMENT: /\/\/[^\n]*/
%ignore COMMENT
%ignore WS
"""

parser = Lark(gramatica, parser="lalr", propagate_positions=True)

# 2. Análise semântica
PRIMITIVE_TYPES = {"Integer", "Real", "String", "IntegerList"}
ENUM_TYPES = {
    "Partition": {"train", "validation", "test"},
    "Metric": {"MSE"},
    "ActivationFunction": {"sigmoid"},
    "ScalingScope": {"all_partitions"},
    "TargetScalingScope": {"train_and_validation", "unchanged"},
    "WeightInitialization": {"random"},
    "RandomInitialization": {"numpy_uniform"},
    "TargetRestoration": {"training_target_min_max"},
    "Train": {"ones", "zeros"},
    "Validation": {"ones", "zeros"},
    "Test": {"ones", "zeros"},
}
REQUIRED_METHODS = {"Model": ("train", "predict"), "Experiment": ("run",)}
POSITIVE_PARAMS = {"hidden_neurons", "max_dimension", "step_ahead"}
SPLIT_METHODS = {"split"}
SPLIT_TOLERANCE = 1e-9
INTERCEPT_METHOD = "add_intercept"
SUSPICIOUS_INTERCEPT_VALUE = "zeros"


def analise_semantica(ast):
    categories = {"dataset_decl": "Dataset", "model_decl": "Model", "experiment_decl": "Experiment"}
    errors = []
    warnings = []
    blocks = {}
    block_types = {}
    referenced = set()
    declared = {}

    def position(node):
        match bool(isinstance(node, dict)):
            case True:
                return (node.get('line'), node.get('col'))
        match bool(node.data in categories):
            case True:
                token = node.children[1]
            case False:
                match bool(node.data == 'method'):
                    case True:
                        token = node.children[0]
                    case False:
                        match bool(node.data == 'parameter'):
                            case True:
                                token = node.children[1]
                            case False:
                                return (node.meta.line, node.meta.column)
        return token.line, token.column

    def name(node):
        match bool(node.data in categories):
            case True:
                return str(node.children[1])
        match bool(node.data == 'method'):
            case True:
                return str(node.children[0])
        return str(node.children[1])

    def methods(node):
        return [child for child in node.children if isinstance(child, Tree) and child.data == "method"]

    def parameters(node):
        parameter_list = next((child for child in node.children if isinstance(child, Tree) and child.data == "parameter_list"), None)
        return parameter_list.children if parameter_list is not None else []

    def parameter_default(node):
        return node.children[2] if len(node.children) > 2 else None

    def value(node):
        match bool(node.data == 'list'):
            case True:
                return node.children[0].children if node.children else []
        raw = str(node.children[0])
        return raw[1:-1] if node.data == "string" else raw

    def number(raw):
        return float(raw) if "." in raw else int(raw)

    def plain(node):
        match bool(node.data == 'number'):
            case True:
                return number(value(node))
        match bool(node.data == 'list'):
            case True:
                return [plain(item) for item in value(node)]
        return value(node)

    def is_integer(node):
        return node.data == "number" and "." not in value(node)

    def show(node):
        match bool(node.data == 'string'):
            case True:
                return f'"{value(node)}"'
        match bool(node.data == 'list'):
            case True:
                return '[' + ', '.join((show(item) for item in value(node))) + ']'
        return str(value(node))

    def diagnostic(target, code, message, node=None, location=""):
        line, col = position(node) if node is not None else (None, None)
        target.append({
            "code": code,
            "severity": "error" if target is errors else "warning",
            "message": message,
            "line": line,
            "col": col,
            "location": location,
        })

    def error(code, message, node=None, location=""):
        diagnostic(errors, code, message, node, location)

    def warn(code, message, node=None, location=""):
        diagnostic(warnings, code, message, node, location)

    def resolve_reference(block, param, location, make, required):
        default = parameter_default(param)
        default_name = value(default)
        target = declared.get(default_name)
        ptype = str(param.children[0])
        pname = str(param.children[1])
        match bool(target is None):
            case True:
                match bool(required):
                    case True:
                        error('E301', f"'{default_name}' não é um bloco declarado; o parâmetro '{pname}' espera uma instância de {ptype}", default, location)
                        return make('invalid', default_name)
                warn('W601', f"não é possível verificar '{default_name}': o tipo {ptype} não é primitivo, enumerado nem tipo de bloco declarado", default, location)
                return make('ident', default_name)
        category, btype = target
        match bool(btype != ptype):
            case True:
                error('E302', f"'{default_name}' é {category} {btype}, mas o parâmetro '{pname}' espera {ptype}", default, location)
                return make('invalid', default_name)
        match bool(block['category'] == 'Experiment'):
            case True:
                referenced.add(default_name)
        return make("ref", default_name, {"category": category, "type": btype, "name": default_name})

    def check_default(block, method, param, location):
        default = parameter_default(param)
        ptype = str(param.children[0])
        pname = str(param.children[1])
        line, col = position(default)

        def make(kind, resolved, ref=None):
            return {"kind": kind, "value": resolved, "raw": plain(default), "ref": ref, "line": line, "col": col}

        def incompatible(expected):
            error("E401", f"parâmetro '{pname}' do tipo {ptype} espera {expected}, mas recebeu {default.data} {show(default)}", default, location)
            return make("invalid", plain(default))

        match bool(ptype in PRIMITIVE_TYPES):
            case True:
                return check_primitive(param, location, make, incompatible)
        match bool(ptype in block_types):
            case True:
                match bool(default.data != 'ident'):
                    case True:
                        return incompatible(f'o nome de um bloco do tipo {ptype}')
                return resolve_reference(block, param, location, make, True)
        match bool(ptype in ENUM_TYPES):
            case True:
                valid = ENUM_TYPES[ptype]
                match bool(default.data != 'ident'):
                    case True:
                        return incompatible(f'um valor de {ptype} ({', '.join(sorted(valid))})')
                default_name = value(default)
                match bool(default_name not in valid):
                    case True:
                        error('E402', f"valor '{default_name}' inválido para {ptype}; valores válidos: {', '.join(sorted(valid))}", default, location)
                        return make('invalid', default_name)
                match bool(name(method) == INTERCEPT_METHOD and default_name == SUSPICIOUS_INTERCEPT_VALUE):
                    case True:
                        warn('W605', f"'{pname}' usa coluna de intercepto '{default_name}'; o intercepto normalmente é uma coluna de uns (ones), como nas demais partições", default, location)
                return make('enum', default_name)
        match bool(default.data == 'ident'):
            case True:
                return resolve_reference(block, param, location, make, False)
        match bool(default.data == 'number'):
            case True:
                raw = value(default)
                return make('int' if is_integer(default) else 'real', number(raw))
        match bool(default.data == 'string'):
            case True:
                return make('string', value(default))
        return make("list", plain(default))

    def check_primitive(param, location, make, incompatible):
        default = parameter_default(param)
        ptype = str(param.children[0])
        pname = str(param.children[1])
        match bool(ptype == 'Integer'):
            case True:
                match bool(is_integer(default)):
                    case True:
                        return make('int', number(value(default)))
                return incompatible('um inteiro')
        match bool(ptype == 'Real'):
            case True:
                match bool(default.data == 'number'):
                    case True:
                        return make('real', float(value(default)))
                return incompatible('um número inteiro ou decimal')
        match bool(ptype == 'String'):
            case True:
                match bool(default.data == 'string'):
                    case True:
                        return make('string', value(default))
                return incompatible('uma string')
        match bool(ptype == 'IntegerList'):
            case True:
                items = value(default) if default.data == 'list' else []
                match bool(default.data != 'list' or not all((is_integer(item) for item in items))):
                    case True:
                        return incompatible('uma lista de inteiros')
                match bool(not items):
                    case True:
                        warn('W604', f"IntegerList '{pname}' está vazia", default, location)
                return make('int_list', [int(value(item)) for item in items])
        raise NotImplementedError(f"tipo primitivo sem regra de compatibilidade: {ptype}")

    def check_domain(method, param, location):
        pname = str(param.children[1])
        match bool(pname not in POSITIVE_PARAMS):
            case True:
                return
        default = parameter_default(param)
        items = value(default) if default.data == "list" else [default]
        for item in items:
            match bool(item.data == 'number' and number(value(item)) <= 0):
                case True:
                    error('E502', f"'{pname}' deve ser maior que 0, mas recebeu {value(item)}", item, location)

    def check_split(method, location):
        values = []
        method_params = parameters(method)
        for param in method_params:
            default = parameter_default(param)
            pname = str(param.children[1])
            param_location = f"{location}({pname})"
            match bool(default is None):
                case True:
                    warn('W602', f"proporção '{pname}' sem valor padrão; não é possível verificar se o split soma 1", param, param_location)
                    return
            match bool(default.data != 'number'):
                case True:
                    return
            proportion = float(value(default))
            match bool(not 0.0 <= proportion <= 1.0):
                case True:
                    error('E501', f"proporção '{pname}' = {value(default)} fora do intervalo [0, 1]", default, param_location)
                    return
            values.append(proportion)
        match bool(values and abs(sum(values) - 1.0) > SPLIT_TOLERANCE):
            case True:
                names = ' + '.join((str(param.children[1]) for param in method_params))
                error('E501', f'as proporções do split devem somar 1, mas {names} = {sum(values):g}', method, location)

    def analyze_method(block, method, location):
        method_name_value = str(method.children[0])
        method_params = parameters(method)
        line, col = position(method)
        symbol = {
            "name": method_name_value,
            "return_type": str(method.children[-1]),
            "params": [],
            "line": line,
            "col": col,
        }
        seen = {}
        for param in method_params:
            pname = str(param.children[1])
            param_location = f"{location}({pname})"
            match bool(pname in seen):
                case True:
                    prev_line, prev_col = position(seen[pname])
                    error('E103', f"parâmetro '{pname}' já declarado neste método (linha {prev_line}, coluna {prev_col})", param, param_location)
                    continue
            seen[pname] = param
            pline, pcol = position(param)
            default = parameter_default(param)
            resolved = check_default(block, method, param, param_location) if default is not None else None
            match bool(default is not None):
                case True:
                    check_domain(method, param, param_location)
            symbol["params"].append({
                "type": str(param.children[0]),
                "name": pname,
                "default": resolved,
                "line": pline,
                "col": pcol,
            })
        match bool(method_name_value in SPLIT_METHODS):
            case True:
                check_split(method, location)
        return symbol

    def analyze_block(decl):
        category = categories[decl.data]
        block_name = str(decl.children[1])
        line, col = position(decl)
        block = {
            "category": category,
            "type": str(decl.children[0]),
            "name": block_name,
            "methods": {},
            "line": line,
            "col": col,
        }
        for method in methods(decl):
            method_key = str(method.children[0])
            location = f"{block_name}.{method_key}"
            symbol = analyze_method(block, method, location)
            match bool(method_key in block['methods']):
                case True:
                    prev = block['methods'][method_key]
                    error('E102', f"método '{method_key}' já declarado neste bloco (linha {prev['line']}, coluna {prev['col']})", method, location)
                case False:
                    block['methods'][method_key] = symbol
        for required in REQUIRED_METHODS.get(category, ()):
            match bool(required not in block['methods']):
                case True:
                    code = 'E201' if category == 'Model' else 'E202'
                    error(code, f"{category} '{block_name}' deve declarar o método '{required}'", decl, block_name)
        return block

    first_decl = {}
    for decl in ast.children:
        category = categories[decl.data]
        block_type = str(decl.children[0])
        block_name = str(decl.children[1])
        block_types.setdefault(block_type, category)
        match bool(block_name in first_decl):
            case True:
                prev = first_decl[block_name]
                prev_line, prev_col = position(prev)
                error('E101', f"nome de instância '{block_name}' já declarado (linha {prev_line}, coluna {prev_col}, {categories[prev.data]} {prev.children[0]})", decl, block_name)
            case False:
                first_decl[block_name] = decl
                declared[block_name] = (category, block_type)
    for decl in ast.children:
        block = analyze_block(decl)
        block_name = block["name"]
        match bool(first_decl.get(block_name) is decl):
            case True:
                blocks[block_name] = block
    for block in blocks.values():
        match bool(block['category'] in ('Dataset', 'Model') and block['name'] not in referenced):
            case True:
                warn('W603', f"{block['category']} '{block['name']}' não é referenciado por nenhum Experiment", block, block['name'])
    errors.sort(key=lambda item: (item["line"] or 0, item["col"] or 0))
    warnings.sort(key=lambda item: (item["line"] or 0, item["col"] or 0))
    return {"ok": not errors, "symbols": {"blocks": blocks}, "errors": errors, "warnings": warnings, "program": ast}

# 3. Geração de código
# ---------------------------------------------------------------------------
def avaliador(program):
    lines = []
    model_names = []
    model_methods = {}
    datasets = {}
    dataset_methods = {}

    def w(text=''):
        lines.append(text)

    def declaration_name(node):
        return str(node.children[1])

    def declaration_methods(node):
        return [child for child in node.children if isinstance(child, Tree) and child.data == 'method']

    def method_name(node):
        return str(node.children[0])

    def method_parameters(node):
        parameter_list = next((child for child in node.children if isinstance(child, Tree) and child.data == 'parameter_list'), None)
        return parameter_list.children if parameter_list is not None else []

    def parameter_name(node):
        return str(node.children[1])

    def parameter_default(node):
        return node.children[2] if len(node.children) > 2 else None

    def default_kind(node):
        return node.data

    def default_value(node):
        match bool(node.data == 'list'):
            case True:
                return node.children[0].children if node.children else []
        value = str(node.children[0])
        return value[1:-1] if node.data == 'string' else value

    def _default_to_python(default):
        """Converte um nó DefaultValue da AST em uma string literal Python."""
        match bool(default_kind(default) == 'string'):
            case True:
                return repr(default_value(default))
        match bool(default_kind(default) == 'number'):
            case True:
                return str(default_value(default))
        match bool(default_kind(default) == 'ident'):
            case True:
                return repr(default_value(default))
        match bool(default_kind(default) == 'list'):
            case True:
                items = [_default_to_python(it) for it in default_value(default)]
                return '[' + ', '.join(items) + ']'
        raise ValueError(f'Unknown default kind: {default_kind(default)}')

    def _strip_quotes(s):
        """Remove aspas ao redor de um padrão de string, se presentes."""
        match bool(s.startswith("'") and s.endswith("'")):
            case True:
                return s[1:-1]
        match bool(s.startswith('"') and s.endswith('"')):
            case True:
                return s[1:-1]
        return s

    def _param_assignment(param):
        """Renderiza um parâmetro como 'nome=padrão' ou apenas 'nome'."""
        match bool(parameter_default(param) is None):
            case True:
                return parameter_name(param)
        return f'{parameter_name(param)}={_default_to_python(parameter_default(param))}'

    def _find_param_default(method, pname):
        """Retorna o literal Python para o parâmetro `pname` de `method`, ou None."""
        for p in method_parameters(method):
            default = parameter_default(p)
            match bool(parameter_name(p) == pname and default is not None):
                case True:
                    return _default_to_python(default)
        return None

    def _block_name(literal):
        """Dado um literal padrão (string ou ident), retorna o nome bloco sem aspas."""
        return _strip_quotes(literal)

    def _dataset_name(decl, fallback=None):
        """Retorna o nome do dataset referenciado por uma declaração de experimento."""
        run = declaration_methods(decl)[0] if declaration_methods(decl) else None
        match bool(run):
            case True:
                lit = _find_param_default(run, 'data')
                match bool(lit):
                    case True:
                        return _block_name(lit)
        match bool(datasets):
            case True:
                return next(iter(datasets))
        return fallback or 'data'

    def _model_name(decl, mtype_hint=None, fallback=None):
        """Retorna o nome do modelo referenciado por uma declaração de experimento."""
        run = declaration_methods(decl)[0] if declaration_methods(decl) else None
        match bool(run):
            case True:
                lit = _find_param_default(run, 'model')
                match bool(lit):
                    case True:
                        return _block_name(lit)
        match bool(model_names):
            case True:
                return model_names[0]
        return fallback or 'model'

    def _dataset_source_path(dname):
        """Retorna o caminho de origem (path default) do dataset informado."""
        decl = datasets.get(dname)
        match bool(not decl):
            case True:
                return '"data.txt"'
        for m in declaration_methods(decl):
            match bool(method_name(m) == 'source'):
                case True:
                    return _find_param_default(m, 'path') or '"data.txt"'
        return '"data.txt"'

    def _gen_model(decl):
        """Gera train/predict para qualquer modelo usando Keras.
    
            A forma da rede é escolhida pelos parâmetros declarados em `train`:
              * threshold / learning_rate -> pequeno MLP para classificação (XOR)
              * activation / hidden layer -> MLP com aquela largura/ativação
              * hidden_neurons            -> MLP de regressão com aquela largura
              * nada específico           -> único Dense(1), perda MSE
            """
        mname = declaration_name(decl)
        train = next((m for m in declaration_methods(decl) if method_name(m) == 'train'), None)
        tparams = {parameter_name(p) for p in method_parameters(train)} if train else set()
        d = lambda k, v: (_find_param_default(train, k) if train else None) or v
        match bool(tparams & {'threshold', 'learning_rate'}):
            case True:
                kind = 'classifier'
            case False:
                match bool(tparams & {'activation', 'weights', 'bias'}):
                    case True:
                        kind = 'mlp'
                    case False:
                        match bool('hidden_neurons' in tparams):
                            case True:
                                kind = 'regressor'
                            case False:
                                kind = 'linear'
        w(f'def {mname}_build(input_dim):')
        w('    model = keras.Sequential([')
        w('        layers.Input(shape=(input_dim,)),')
        match bool(kind == 'classifier'):
            case True:
                w("        layers.Dense(8, activation='relu'),")
            case False:
                match bool(kind in ('mlp', 'regressor')):
                    case True:
                        hidden = d('hidden_neurons', '10')
                        activation = d('activation', repr('sigmoid')) if kind == 'mlp' else repr('relu')
                        w(f'        layers.Dense({hidden}, activation={activation}),')
        w('        layers.Dense(1),')
        w('    ])')
        match bool(kind == 'classifier'):
            case True:
                learning_rate = d('learning_rate', '0.01')
                w(f'    model.compile(optimizer=keras.optimizers.SGD(learning_rate={learning_rate}),')
                w("                  loss='binary_crossentropy', metrics=['accuracy'])")
            case False:
                w("    model.compile(optimizer='adam', loss='mse')")
        w('    return model')
        w('')
        match bool(kind == 'classifier'):
            case True:
                threshold = d('threshold', '0.6')
                learning_rate = d('learning_rate', '0.01')
                kernel_offset = d('kernel_offset', '1')
                kernel_degree = d('kernel_degree', '2')
                w(f'def {mname}_train(X, Y, threshold={threshold}, learning_rate={learning_rate}, kernel_offset={kernel_offset}, kernel_degree={kernel_degree}):')
                w("    X = np.asarray(X, dtype='float32')")
                w('    Xk = (X.dot(X.T) + kernel_offset) ** kernel_degree')
                w("    Xk = np.asarray(Xk, dtype='float32')")
                w("    Y = np.asarray(Y, dtype='float32').reshape(-1, 1)")
                w(f'    model = {mname}_build(Xk.shape[1])')
                w('    model.fit(Xk, Y, epochs=200, verbose=0)')
                w("    return {'model': model, 'X_train': X.copy(), 'threshold': threshold, 'kernel_offset': kernel_offset, 'kernel_degree': kernel_degree}")
            case False:
                hidden = d('hidden_neurons', '10')
                activation = d('activation', repr('sigmoid')) if kind == 'mlp' else repr('relu')
                w(f'def {mname}_train(X, Y, hidden_neurons={hidden}, activation={activation}):')
                w("    X = np.asarray(X, dtype='float32')")
                w("    Y = np.asarray(Y, dtype='float32').reshape(-1, 1)")
                w(f'    model = {mname}_build(X.shape[1])')
                w('    model.fit(X, Y, epochs=100, verbose=0)')
                w("    return {'model': model}")
        w('')
        w(f'def {mname}_predict(model_dict, X):')
        w("    model = model_dict['model']")
        w("    X = np.asarray(X, dtype='float32')")
        match bool(kind == 'classifier'):
            case True:
                w("    X_train = np.asarray(model_dict['X_train'], dtype='float32')")
                w("    Xk = (X.dot(X_train.T) + model_dict['kernel_offset']) ** model_dict['kernel_degree']")
                w("    Xk = np.asarray(Xk, dtype='float32')")
                w('    preds = model.predict(Xk, verbose=0)')
            case False:
                w('    preds = model.predict(X, verbose=0)')
        w('    return preds.reshape(-1)')
        w('')

    def _gen_experiment(decl):
        """Gera `<experimento>_run` para qualquer experimento.
    
            O corpo é montado com base no que o DSL declara:
              * métodos de dataset (features/targets, select_features, source,
                split, normalize_min_max, create_lags, add_intercept);
              * parâmetros de run (max_dimension, step_ahead, hidden_neurons,
                python_random_seed);
              * helpers train/predict do modelo.
            """
        run = declaration_methods(decl)[0] if declaration_methods(decl) else None
        signature = ', '.join((_param_assignment(p) for p in method_parameters(run))) if run else ''
        dname = _dataset_name(decl)
        mname = _model_name(decl)
        dm = dataset_methods.get(dname, set())
        indent_w = lambda line='', ind=1: w('    ' * ind + line if line else '')
        w(f'def {declaration_name(decl)}_run({signature}):')
        match bool(not dm):
            case True:
                indent_w('pass  # fluxo do experimento não declarado no DSL')
                indent_w('return None')
                indent_w()
                return
        match bool('python_random_seed' in [parameter_name(p) for p in method_parameters(run)] if run else []):
            case True:
                indent_w('import random')
                indent_w('random.seed(python_random_seed)')
                indent_w('np.random.seed(python_random_seed)')
                indent_w('tf.random.set_seed(python_random_seed)')
        path = _dataset_source_path(dname)
        match bool('features' in dm and 'targets' in dm):
            case True:
                indent_w('X = xor_features()')
                indent_w('Y = xor_targets()')
                indent_w(f'trained = {mname}_train(X, Y)')
                indent_w(f'preds = {mname}_predict(trained, X)')
                indent_w("print('Predictions:', preds)")
                indent_w("print('Targets:    ', Y)")
                indent_w('acc = float(np.mean((preds > 0.5).astype(int) == Y))')
                indent_w("print(f'Accuracy = {acc}')")
                indent_w("return {'accuracy': acc, 'predictions': preds}")
                indent_w()
                return
        indent_w(f'raw = load_source({path})')
        tabular = 'select_features' in dm
        match bool(tabular):
            case True:
                di = _find_param_default(_find_method(dm, dname, 'select_features'), 'drop_initial_columns') or '2'
                ef = _find_param_default(_find_method(dm, dname, 'select_features'), 'exclude_final_columns') or '2'
                ofe = _find_param_default(_find_method(dm, dname, 'select_target'), 'offset_from_end') or '2'
                indent_w(f'X_all = select_features(raw, drop_initial_columns={di}, exclude_final_columns={ef})')
                indent_w(f'Y_all = select_target(raw, offset_from_end={ofe})')
                indent_w('n = len(X_all)')
                indent_w('train_i, valid_i = int(0.6 * n), int(0.2 * n)')
                indent_w('train_x = X_all.iloc[:train_i]')
                indent_w('train_y = Y_all.iloc[:train_i]')
                indent_w('valid_x = X_all.iloc[train_i:train_i + valid_i]')
                indent_w('valid_y = Y_all.iloc[train_i:train_i + valid_i]')
                indent_w('test_x = X_all.iloc[train_i + valid_i:]')
                indent_w('test_y = Y_all.iloc[train_i + valid_i:]')
                indent_w('mins, maxs = np.min(train_x, axis=0), np.max(train_x, axis=0)')
                indent_w('denom = maxs - mins')
                indent_w('denom[denom == 0] = 1')
                indent_w('train_x = ((train_x - mins) / denom).values')
                indent_w('valid_x = ((valid_x - mins) / denom).values')
                indent_w('test_x = ((test_x - mins) / denom).values')
                indent_w('min_t, max_t = np.min(train_y), np.max(train_y)')
                indent_w('train_y = ((train_y - min_t) / (max_t - min_t)).values')
                indent_w('valid_y = ((valid_y - min_t) / (max_t - min_t)).values')
                indent_w('test_y = test_y.values')
            case False:
                train = _find_param_default(_find_method(dm, dname, 'split'), 'train') or '0.6'
                validation = _find_param_default(_find_method(dm, dname, 'split'), 'validation') or '0.2'
                test = _find_param_default(_find_method(dm, dname, 'split'), 'test') or '0.2'
                indent_w(f'train_s, valid_s, test_s = split_data(raw, train={train}, validation={validation}, test={test})')
                match bool('normalize_min_max' in dm):
                    case True:
                        indent_w('train_s, valid_s, test_s, mins, maxs = normalize_min_max(train_s, valid_s, test_s)')
        params = [parameter_name(p) for p in method_parameters(run)] if run else []
        match bool('max_dimension' in params and 'create_lags' in dm):
            case True:
                step = 'int(step_ahead)' if 'step_ahead' in params else '1'
                indent_w('candidates = range(1, int(max_dimension) + 1)')
            case False:
                match bool('hidden_neurons' in params):
                    case True:
                        indent_w('candidates = hidden_neurons')
                    case False:
                        indent_w('candidates = [None]')
        indent_w("best_value = float('inf')")
        indent_w('best = None')
        indent_w('errors = []')
        indent_w('for c in candidates:')
        match bool('create_lags' in dm and 'max_dimension' in params):
            case True:
                indent_w(f'train_x, train_y = create_lags(train_s, c, {step})', 2)
                indent_w(f'valid_x, valid_y = create_lags(valid_s, c, {step})', 2)
                indent_w(f'test_x, test_y = create_lags(test_s, c, {step})', 2)
                match bool('add_intercept' in dm):
                    case True:
                        indent_w('train_x, valid_x, test_x = add_intercept(train_x, valid_x, test_x)', 2)
            case False:
                match bool(not tabular):
                    case True:
                        indent_w('train_x, train_y = train_s, train_s', 2)
                        indent_w('valid_x, valid_y = valid_s, valid_s', 2)
                        indent_w('test_x, test_y = test_s, test_s', 2)
        match bool('hidden_neurons' in params):
            case True:
                indent_w(f'trained = {mname}_train(train_x, train_y, c)', 2)
            case False:
                indent_w(f'trained = {mname}_train(train_x, train_y)', 2)
        indent_w(f'pred_val = {mname}_predict(trained, valid_x)', 2)
        indent_w('err = float(np.mean((pred_val - valid_y) ** 2))', 2)
        indent_w('errors.append(err)', 2)
        indent_w('match err < best_value:', 2)
        indent_w('case True:', 3)
        indent_w('best_value = err', 4)
        indent_w('best = (trained, test_x, test_y)', 4)
        indent_w('trained, test_x, test_y = best')
        indent_w(f'pred_test = {mname}_predict(trained, test_x)')
        match bool(tabular):
            case True:
                indent_w('pred_test = pred_test * (max_t - min_t) + min_t')
        indent_w('mse_test = float(np.mean((pred_test - test_y) ** 2))')
        indent_w("print(f'Best validation MSE = {best_value}')")
        indent_w("print(f'MSE test = {mse_test}')")
        indent_w("return {'mse_test': mse_test, 'best_value': best_value, 'errors': errors}")
        indent_w()

    def _find_method(method_names, dname, mname):
        """Retorna o MethodDecl para `mname` do dataset `dname`, ou None."""
        match bool(mname not in method_names):
            case True:
                return None
        decl = datasets.get(dname)
        match bool(not decl):
            case True:
                return None
        return next((m for m in declaration_methods(decl) if method_name(m) == mname), None)
    for decl in program.children:
        match decl.data:
            case 'dataset_decl':
                datasets[declaration_name(decl)] = decl
                dataset_methods[declaration_name(decl)] = {method_name(method) for method in declaration_methods(decl)}
            case 'model_decl':
                model_names.append(declaration_name(decl))
                model_methods[declaration_name(decl)] = {method_name(method) for method in declaration_methods(decl)}
    w('# Gerado pelo transpiler do DSL de ML (Compilador/compilador.py)')
    w('# Este arquivo depende de numpy, pandas, tensorflow e dos helpers de dataset do ambiente.')
    w('')
    w('import numpy as np')
    w('import pandas as pd')
    w('import tensorflow as tf')
    w('from tensorflow import keras')
    w('from tensorflow.keras import layers')
    w('')
    for decl in program.children:
        match decl.data:
            case 'model_decl':
                _gen_model(decl)
            case 'experiment_decl':
                _gen_experiment(decl)
    return '\n'.join(lines) + '\n'

# 4. Interpretador
# ---------------------------------------------------------------------------
def interpretador(programa):
    ast = parser.parse(programa)
    resultado = analise_semantica(ast)
    match bool(not resultado['ok']):
        case True:
            erros = '\n'.join((f'linha {erro['line']}, coluna {erro['col']}: {erro['code']} {erro['location']}: {erro['message']}' for erro in resultado['errors']))
            raise ValueError(f'{len(resultado['errors'])} erro(s) semântico(s):\n{erros}')
    return avaliador(ast)

prog = """
Dataset TimeSeries: pollution {
    method source(String path = "pollutn.txt") -> TimeSeries;
    method split(Real train = 0.6, Real validation = 0.2, Real test = 0.2) -> Partitions;
    method normalize_min_max(Partition fit_on = train) -> TimeSeries;
    method create_lags(Integer dimension, Integer step_ahead) -> SupervisedDataset;
    method add_intercept(Train train = ones, Validation validation = zeros, Test test = ones) -> Partitions;
}

Model LinearRegression: linear_regression {
    method train(Train X, Target Y) -> LinearRegression;
    method predict(Dataset X) -> Prediction;
}

Experiment ValidationSearch: pollution_forecast {
    method run(
        TimeSeries data = pollution,
        LinearRegression model = linear_regression,
        Integer max_dimension = 30,
        Integer step_ahead = 1,
        Metric validation_metric = MSE
    ) -> TestEvaluation;
}
"""

print(interpretador(prog))