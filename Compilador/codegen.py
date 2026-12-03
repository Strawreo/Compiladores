"""Gerador de código: transpila a AST do DSL de ML para código Python equivalente.

O DSL declara apenas interfaces (sem corpos algorítmicos), então o gerador
mapeia cada método de interface para um modelo de código.

Esta versão simplifica o treinamento delegando-o ao Keras (tensorflow.keras)
em vez de emitir laços de treinamento manuais em NumPy. E/S e pré-processamento
de datasets ficam em um módulo separado (``dsl_datasets``), então cada arquivo
gerado contém apenas modelos e experimentos.

O Python gerado depende de numpy, pandas, tensorflow e dsl_datasets apenas em
*runtime*; este gerador usa somente a biblioteca padrão.
"""

from .ast import (
    Program, DatasetDecl, ModelDecl, ExperimentDecl,
    MethodDecl, Parameter, DefaultValue,
)

DATASET_MODULE = "dsl_datasets"


def _default_to_python(default):
    """Converte um nó DefaultValue da AST em uma string literal Python."""
    if default.kind == "string":
        return repr(default.value)
    if default.kind == "number":
        return str(default.value)
    if default.kind == "ident":
        return repr(default.value)
    if default.kind == "list":
        items = [_default_to_python(it) for it in default.value]
        return "[" + ", ".join(items) + "]"
    raise ValueError(f"Unknown default kind: {default.kind}")


def _strip_quotes(s):
    """Remove aspas ao redor de um padrão de string, se presentes."""
    if s.startswith("'") and s.endswith("'"):
        return s[1:-1]
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    return s


def _param_assignment(param):
    """Renderiza um parâmetro como 'nome=padrão' ou apenas 'nome'."""
    if param.default is None:
        return param.name
    return f"{param.name}={_default_to_python(param.default)}"


def _find_param_default(method, pname):
    """Retorna o literal Python para o parâmetro `pname` de `method`, ou None."""
    for p in method.params:
        if p.name == pname and p.default is not None:
            return _default_to_python(p.default)
    return None


def _block_name(literal):
    """Dado um literal padrão (string ou ident), retorna o nome bloco sem aspas."""
    return _strip_quotes(literal)


class Codegen:
    def __init__(self):
        self.lines = []
        self.model_names = []     # nomes de instâncias de modelos
        self.model_methods = {}
        self.datasets = {}        # nome do dataset -> DatasetDecl
        self.dataset_methods = {}

    def w(self, text=""):
        self.lines.append(text)

    # ------------------------------------------------------------------ #
    # Ponto de entrada
    # ------------------------------------------------------------------ #
    def generate(self, program):
        self.lines = []
        self.model_names = []
        self.model_methods = {}
        self.datasets = {}
        self.dataset_methods = {}
        # Coleta nomes dos blocos para que corpos de experimentos possam referenciá-los.
        for decl in program.declarations:
            if isinstance(decl, DatasetDecl):
                self.datasets[decl.name] = decl
                self.dataset_methods[decl.name] = {m.name for m in decl.methods}
            elif isinstance(decl, ModelDecl):
                self.model_names.append(decl.name)
                self.model_methods[decl.name] = {m.name for m in decl.methods}

        self.w("# Gerado pelo transpiler do DSL de ML (Compilador/codegen.py)")
        self.w("# Este arquivo depende de numpy, pandas, tensorflow e dsl_datasets.")
        self.w("")
        self.w("import numpy as np")
        self.w("import pandas as pd")
        self.w("import tensorflow as tf")
        self.w("from tensorflow import keras")
        self.w("from tensorflow.keras import layers")
        self.w("")
        self.w(f"from {DATASET_MODULE} import (")
        self.w("    load_source, split_data, normalize_min_max, create_lags,")
        self.w("    add_intercept, xor_features, xor_targets,")
        self.w("    select_features, select_target,")
        self.w(")")
        self.w("")

        for decl in program.declarations:
            if isinstance(decl, ModelDecl):
                self._gen_model(decl)
            elif isinstance(decl, ExperimentDecl):
                self._gen_experiment(decl)

        return "\n".join(self.lines) + "\n"

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _dataset_name(self, decl, fallback=None):
        """Retorna o nome do dataset referenciado por uma declaração de experimento."""
        run = decl.methods[0] if decl.methods else None
        if run:
            lit = _find_param_default(run, "data")
            if lit:
                return _block_name(lit)
        if self.datasets:
            return next(iter(self.datasets))
        return fallback or "data"

    def _model_name(self, decl, mtype_hint=None, fallback=None):
        """Retorna o nome do modelo referenciado por uma declaração de experimento."""
        run = decl.methods[0] if decl.methods else None
        if run:
            lit = _find_param_default(run, "model")
            if lit:
                return _block_name(lit)
        if self.model_names:
            return self.model_names[0]
        return fallback or "model"

    def _dataset_source_path(self, dname):
        """Retorna o caminho de origem (path default) do dataset informado."""
        decl = self.datasets.get(dname)
        if not decl:
            return '"data.txt"'
        for m in decl.methods:
            if m.name == "source":
                return _find_param_default(m, "path") or '"data.txt"'
        return '"data.txt"'

    # ------------------------------------------------------------------ #
    # Modelo (Keras)
    # ------------------------------------------------------------------ #
    def _gen_model(self, decl):
        """Gera train/predict para qualquer modelo usando Keras.

        A forma da rede é escolhida pelos parâmetros declarados em `train`:
          * threshold / learning_rate -> pequeno MLP para classificação (XOR)
          * activation / hidden layer -> MLP com aquela largura/ativação
          * hidden_neurons            -> MLP de regressão com aquela largura
          * nada específico           -> único Dense(1), perda MSE
        """
        mname = decl.name
        train = next((m for m in decl.methods if m.name == "train"), None)
        tparams = {p.name for p in train.params} if train else set()

        d = lambda k, v: (_find_param_default(train, k) if train else None) or v

        if tparams & {"threshold", "learning_rate"}:
            kind = "classifier"
        elif tparams & {"activation", "weights", "bias"}:
            kind = "mlp"
        elif "hidden_neurons" in tparams:
            kind = "regressor"
        else:
            kind = "linear"

        self.w(f"def {mname}_build(input_dim):")
        self.w("    model = keras.Sequential([")
        self.w("        layers.Input(shape=(input_dim,)),")
        if kind == "classifier":
            self.w("        layers.Dense(8, activation='relu'),")
        elif kind in ("mlp", "regressor"):
            hidden = d("hidden_neurons", "10")
            activation = d("activation", repr('sigmoid')) if kind == "mlp" else repr('relu')
            self.w(f"        layers.Dense({hidden}, activation={activation}),")
        self.w("        layers.Dense(1),")
        self.w("    ])")
        if kind == "classifier":
            learning_rate = d("learning_rate", "0.01")
            self.w(f"    model.compile(optimizer=keras.optimizers.SGD(learning_rate={learning_rate}),")
            self.w("                  loss='binary_crossentropy', metrics=['accuracy'])")
        else:
            self.w("    model.compile(optimizer='adam', loss='mse')")
        self.w("    return model")
        self.w("")

        if kind == "classifier":
            threshold = d("threshold", "0.6")
            learning_rate = d("learning_rate", "0.01")
            kernel_offset = d("kernel_offset", "1")
            kernel_degree = d("kernel_degree", "2")
            self.w(
                f"def {mname}_train(X, Y, threshold={threshold}, "
                f"learning_rate={learning_rate}, kernel_offset={kernel_offset}, "
                f"kernel_degree={kernel_degree}):"
            )
            self.w("    Xk = (X.dot(X.T) + kernel_offset) ** kernel_degree")
            self.w("    Xk = np.asarray(Xk, dtype='float32')")
            self.w("    Y = np.asarray(Y, dtype='float32').reshape(-1, 1)")
            self.w(f"    model = {mname}_build(Xk.shape[1])")
            self.w("    model.fit(Xk, Y, epochs=200, verbose=0)")
            self.w("    return {'model': model, 'threshold': threshold, "
                 "'kernel_offset': kernel_offset, 'kernel_degree': kernel_degree}")
        else:
            hidden = d("hidden_neurons", "10")
            activation = d("activation", repr('sigmoid')) if kind == "mlp" else repr('relu')
            self.w(
                f"def {mname}_train(X, Y, hidden_neurons={hidden}, activation={activation}):"
            )
            self.w("    X = np.asarray(X, dtype='float32')")
            self.w("    Y = np.asarray(Y, dtype='float32').reshape(-1, 1)")
            self.w(f"    model = {mname}_build(X.shape[1])")
            self.w("    model.fit(X, Y, epochs=100, verbose=0)")
            self.w("    return {'model': model}")
        self.w("")

        self.w(f"def {mname}_predict(model_dict, X):")
        self.w("    model = model_dict['model']")
        self.w("    X = np.asarray(X, dtype='float32')")
        self.w("    preds = model.predict(X, verbose=0)")
        self.w("    return preds.reshape(-1)")
        self.w("")

    # ------------------------------------------------------------------ #
    # Experimento
    # ------------------------------------------------------------------ #
    def _gen_experiment(self, decl):
        """Gera `<experimento>_run` para qualquer experimento.

        O corpo é montado com base no que o DSL declara:
          * métodos de dataset (features/targets, select_features, source,
            split, normalize_min_max, create_lags, add_intercept);
          * parâmetros de run (max_dimension, step_ahead, hidden_neurons,
            python_random_seed);
          * helpers train/predict do modelo.
        """
        run = decl.methods[0] if decl.methods else None
        signature = ", ".join(_param_assignment(p) for p in run.params) if run else ""
        dname = self._dataset_name(decl)
        mname = self._model_name(decl)
        dm = self.dataset_methods.get(dname, set())

        w = lambda line="", ind=1: self.w("    " * ind + line if line else "")
        self.w(f"def {decl.name}_run({signature}):")

        if not dm:
            w("pass  # fluxo do experimento não declarado no DSL")
            w("return None")
            w()
            return

        if "python_random_seed" in [p.name for p in run.params] if run else []:
            w("import random")
            w("random.seed(python_random_seed)")
            w("np.random.seed(python_random_seed)")
            w("tf.random.set_seed(python_random_seed)")

        path = self._dataset_source_path(dname)

        # ---------------- 1. Carregamento de dados ---------------- #
        if "features" in dm and "targets" in dm:
            w("X = xor_features()")
            w("Y = xor_targets()")
            w(f"trained = {mname}_train(X, Y)")
            w(f"preds = {mname}_predict(trained, X)")
            w("print('Predictions:', preds)")
            w("print('Targets:    ', Y)")
            w("acc = float(np.mean((preds > 0.5).astype(int) == Y))")
            w("print(f'Accuracy = {acc}')")
            w("return {'accuracy': acc, 'predictions': preds}")
            w()
            return

        w(f"raw = load_source({path})")
        tabular = "select_features" in dm
        if tabular:
            di = _find_param_default(self._find_method(dm, dname, "select_features"), "drop_initial_columns") or "2"
            ef = _find_param_default(self._find_method(dm, dname, "select_features"), "exclude_final_columns") or "2"
            ofe = _find_param_default(self._find_method(dm, dname, "select_target"), "offset_from_end") or "2"
            w(f"X_all = select_features(raw, drop_initial_columns={di}, exclude_final_columns={ef})")
            w(f"Y_all = select_target(raw, offset_from_end={ofe})")
            w("n = len(X_all)")
            w("train_i, valid_i = int(0.6 * n), int(0.2 * n)")
            w("train_x = X_all.iloc[:train_i]")
            w("train_y = Y_all.iloc[:train_i]")
            w("valid_x = X_all.iloc[train_i:train_i + valid_i]")
            w("valid_y = Y_all.iloc[train_i:train_i + valid_i]")
            w("test_x = X_all.iloc[train_i + valid_i:]")
            w("test_y = Y_all.iloc[train_i + valid_i:]")
            w("mins, maxs = np.min(train_x, axis=0), np.max(train_x, axis=0)")
            w("denom = maxs - mins")
            w("denom[denom == 0] = 1")
            w("train_x = ((train_x - mins) / denom).values")
            w("valid_x = ((valid_x - mins) / denom).values")
            w("test_x = ((test_x - mins) / denom).values")
            w("min_t, max_t = np.min(train_y), np.max(train_y)")
            w("train_y = ((train_y - min_t) / (max_t - min_t)).values")
            w("valid_y = ((valid_y - min_t) / (max_t - min_t)).values")
            w("test_y = test_y.values")
        else:
            train = _find_param_default(self._find_method(dm, dname, "split"), "train") or "0.6"
            validation = _find_param_default(self._find_method(dm, dname, "split"), "validation") or "0.2"
            test = _find_param_default(self._find_method(dm, dname, "split"), "test") or "0.2"
            w(f"train_s, valid_s, test_s = split_data(raw, train={train}, validation={validation}, test={test})")
            if "normalize_min_max" in dm:
                w("train_s, valid_s, test_s, mins, maxs = normalize_min_max(train_s, valid_s, test_s)")

        # ---------------- 2. Busca de hiperparâmetros ---------------- #
        params = [p.name for p in run.params] if run else []
        if "max_dimension" in params and "create_lags" in dm:
            step = "int(step_ahead)" if "step_ahead" in params else "1"
            w("candidates = range(1, int(max_dimension) + 1)")
        elif "hidden_neurons" in params:
            w("candidates = hidden_neurons")
        else:
            w("candidates = [None]")

        w("best_value = float('inf')")
        w("best = None")
        w("errors = []")
        w("for c in candidates:")
        if "create_lags" in dm and "max_dimension" in params:
            w(f"train_x, train_y = create_lags(train_s, c, {step})", 2)
            w(f"valid_x, valid_y = create_lags(valid_s, c, {step})", 2)
            w(f"test_x, test_y = create_lags(test_s, c, {step})", 2)
            if "add_intercept" in dm:
                w("train_x, valid_x, test_x = add_intercept(train_x, valid_x, test_x)", 2)
        elif not tabular:
            w("train_x, train_y = train_s, train_s", 2)
            w("valid_x, valid_y = valid_s, valid_s", 2)
            w("test_x, test_y = test_s, test_s", 2)
        if "hidden_neurons" in params:
            w(f"trained = {mname}_train(train_x, train_y, c)", 2)
        else:
            w(f"trained = {mname}_train(train_x, train_y)", 2)
        w(f"pred_val = {mname}_predict(trained, valid_x)", 2)
        w("err = float(np.mean((pred_val - valid_y) ** 2))", 2)
        w("errors.append(err)", 2)
        w("if err < best_value:", 2)
        w("best_value = err", 3)
        w("best = (trained, test_x, test_y)", 3)

        # ---------------- 3. Avaliação de teste ---------------- #
        w("trained, test_x, test_y = best")
        w(f"pred_test = {mname}_predict(trained, test_x)")
        if tabular:
            w("pred_test = pred_test * (max_t - min_t) + min_t")
        w("mse_test = float(np.mean((pred_test - test_y) ** 2))")
        w("print(f'Best validation MSE = {best_value}')")
        w("print(f'MSE test = {mse_test}')")
        w("return {'mse_test': mse_test, 'best_value': best_value, 'errors': errors}")
        w()

    def _find_method(self, method_names, dname, mname):
        """Retorna o MethodDecl para `mname` do dataset `dname`, ou None."""
        if mname not in method_names:
            return None
        decl = self.datasets.get(dname)
        if not decl:
            return None
        return next((m for m in decl.methods if m.name == mname), None)
