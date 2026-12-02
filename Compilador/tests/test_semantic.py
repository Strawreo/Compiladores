"""Testes do analisador semântico.

Executar a partir da raiz do repositório:
    python -m unittest discover -s Compilador/tests -t .
"""

import json
import os
import unittest

from Compilador.semantic import (
    ENUM_TYPES, SemanticError, analyze, analyze_source,
)
from Compilador.parser import parse_source

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def codes(diags):
    return [d.code for d in diags]


# Programa mínimo válido, usado como base dos casos inválidos.
MODEL = """
Model LinearRegression: lr {
    method train(Train X, Target Y) -> LinearRegression;
    method predict(Dataset X) -> Prediction;
}
"""
DATASET = """
Dataset TimeSeries: ts {
    method source(String path = "a.txt") -> TimeSeries;
}
"""


def experiment(params):
    return f"""
Experiment Search: exp {{
    method run(TimeSeries data = ts, LinearRegression model = lr, {params}) -> Result;
}}
"""


def program(params="Integer step_ahead = 1"):
    return DATASET + MODEL + experiment(params)


class ExamplesTest(unittest.TestCase):
    def analyze_example(self, name):
        return analyze_source(read(os.path.join(ROOT, "GLC", name)))

    def test_pollution_ok_with_w605(self):
        r = self.analyze_example("exemplo_pollutn.lang")
        self.assertTrue(r.ok, r.errors)
        self.assertEqual(codes(r.warnings), ["W605"])
        w = r.warnings[0]
        self.assertEqual((w.line, w.col), (8, 70))
        self.assertEqual(w.location, "pollution.add_intercept(validation)")

    def test_perceptron_ok(self):
        r = self.analyze_example("exemplo_perceptron.lang")
        self.assertTrue(r.ok, r.errors)
        self.assertEqual(r.warnings, [])

    def test_elm_ok(self):
        r = self.analyze_example("exemplo_elm_regressao.lang")
        self.assertTrue(r.ok, r.errors)
        self.assertEqual(r.warnings, [])

    def test_symbol_table_pollution(self):
        t = self.analyze_example("exemplo_pollutn.lang").symbols
        self.assertEqual(
            [(b.category, b.type, b.name) for b in t.blocks.values()],
            [("Dataset", "TimeSeries", "pollution"),
             ("Model", "LinearRegression", "linear_regression"),
             ("Experiment", "ValidationSearch", "pollution_forecast")],
        )
        run = t.get("pollution_forecast").methods["run"]
        self.assertEqual(run.return_type, "TestEvaluation")
        data = run.param("data").default
        self.assertEqual(data.kind, "ref")
        self.assertEqual(data.ref, {"category": "Dataset", "type": "TimeSeries",
                                    "name": "pollution"})
        self.assertEqual(run.param("max_dimension").default.value, 30)
        self.assertEqual(run.param("validation_metric").default.kind, "enum")
        split = t.get("pollution").methods["split"]
        self.assertEqual([p.default.value for p in split.params], [0.6, 0.2, 0.2])
        lags = t.get("pollution").methods["create_lags"]
        self.assertIsNone(lags.param("dimension").default)

    def test_symbol_table_elm_list(self):
        t = self.analyze_example("exemplo_elm_regressao.lang").symbols
        hn = t.get("cpu_elm_experiment").methods["run"].param("hidden_neurons").default
        self.assertEqual((hn.kind, hn.value), ("int_list", [10, 20, 30, 40, 50]))

    def test_json_serializable(self):
        r = self.analyze_example("exemplo_elm_regressao.lang")
        data = json.loads(r.to_json())
        self.assertTrue(data["ok"])
        self.assertIn("cpu_elm", data["symbols"]["blocks"])
        self.assertNotIn("program", data)

    def test_program_is_preserved(self):
        prog = parse_source(read(os.path.join(ROOT, "GLC", "exemplo_pollutn.lang")))
        self.assertIs(analyze(prog).program, prog)


class InvalidFileTest(unittest.TestCase):
    def test_e301_old_perceptron(self):
        r = analyze_source(read(os.path.join(FIXTURES, "referencia_inexistente.lang")))
        self.assertFalse(r.ok)
        self.assertEqual(codes(r.errors), ["E301"])
        e = r.errors[0]
        self.assertEqual((e.line, e.col), (24, 28))
        self.assertIn("xor_truth_table", e.message)
        self.assertEqual(e.location, "xor_experiment.run(features)")
        # Target não é tipo de bloco: xor_labels não é verificável (aviso);
        # e o Dataset xor fica sem referência.
        self.assertEqual(sorted(codes(r.warnings)), ["W601", "W603"])

    def test_raise_if_errors(self):
        r = analyze_source(read(os.path.join(FIXTURES, "referencia_inexistente.lang")))
        with self.assertRaises(SemanticError) as ctx:
            r.raise_if_errors()
        self.assertIn("E301", str(ctx.exception))


class RulesTest(unittest.TestCase):
    def check(self, src, errors=(), warnings=()):
        r = analyze_source(src)
        self.assertEqual(codes(r.errors), list(errors), [str(d) for d in r.errors])
        self.assertEqual(codes(r.warnings), list(warnings), [str(d) for d in r.warnings])
        return r

    def test_valid_base(self):
        self.check(program())

    # --- duplicações -------------------------------------------------
    def test_e101_duplicate_instance(self):
        r = self.check(program() + "Dataset Tabular: lr { method f(Integer a = 1) -> X; }",
                       errors=["E101"])
        self.assertIn("lr", r.errors[0].message)
        # a primeira declaração continua na tabela
        self.assertEqual(r.symbols.get("lr").category, "Model")

    def test_e102_duplicate_method(self):
        src = DATASET + """
Model LinearRegression: lr {
    method train(Train X) -> LinearRegression;
    method predict(Dataset X) -> Prediction;
    method train(Train X) -> LinearRegression;
}""" + experiment("Integer step_ahead = 1")
        r = self.check(src, errors=["E102"])
        self.assertEqual(r.errors[0].line, 9)  # segunda declaração de train

    def test_e103_duplicate_param(self):
        self.check(program("Integer a = 1, Real a = 2.0"), errors=["E103"])

    # --- contratos ---------------------------------------------------
    def test_e201_model_without_predict(self):
        src = DATASET + """
Model LinearRegression: lr { method train(Train X) -> LinearRegression; }
""" + experiment("Integer step_ahead = 1")
        r = self.check(src, errors=["E201"])
        self.assertIn("predict", r.errors[0].message)

    def test_e201_model_without_both(self):
        src = DATASET + """
Model LinearRegression: lr { method fit(Train X) -> LinearRegression; }
""" + experiment("Integer step_ahead = 1")
        self.check(src, errors=["E201", "E201"])

    def test_e202_experiment_without_run(self):
        src = DATASET + MODEL + """
Experiment Search: exp {
    method execute(TimeSeries data = ts, LinearRegression model = lr) -> Result;
}"""
        self.check(src, errors=["E202"])

    # --- referências -------------------------------------------------
    def test_e301_missing_block(self):
        src = DATASET + MODEL + """
Experiment Search: exp {
    method run(TimeSeries data = nada, LinearRegression model = lr) -> Result;
}"""
        self.check(src, errors=["E301"], warnings=["W603"])

    def test_e302_type_mismatch(self):
        src = DATASET + MODEL + """
Experiment Search: exp {
    method run(TimeSeries data = lr, LinearRegression model = lr) -> Result;
}"""
        r = self.check(src, errors=["E302"], warnings=["W603"])
        self.assertIn("Model LinearRegression", r.errors[0].message)

    def test_e302_unknown_type_pointing_to_block(self):
        self.check(program("Target labels = ts"), errors=["E302"])

    def test_forward_reference(self):
        self.check(experiment("Integer step_ahead = 1") + DATASET + MODEL)

    # --- tipos -------------------------------------------------------
    def test_integer_rejects_decimal(self):
        self.check(program("Integer n = 2.5"), errors=["E401"])

    def test_integer_rejects_string_and_ident(self):
        self.check(program('Integer n = "2", Integer m = dois'), errors=["E401", "E401"])

    def test_real_accepts_int_and_decimal(self):
        r = self.check(program("Real a = 1, Real b = -0.5"))
        params = r.symbols.get("exp").methods["run"].params
        self.assertEqual([p.default.value for p in params[2:]], [1.0, -0.5])

    def test_real_rejects_string(self):
        self.check(program('Real a = "0.5"'), errors=["E401"])

    def test_string_rejects_number(self):
        self.check(program("String s = 3"), errors=["E401"])

    def test_integer_list(self):
        self.check(program("IntegerList l = [1, 2, 3]"))
        self.check(program("IntegerList l = [1, 2.5]"), errors=["E401"])
        self.check(program("IntegerList l = 3"), errors=["E401"])
        self.check(program("IntegerList l = []"), warnings=["W604"])

    def test_list_in_scalar_type(self):
        self.check(program("Integer n = [1, 2]"), errors=["E401"])

    # --- enumerados --------------------------------------------------
    def test_enum_valid_and_invalid(self):
        self.check(program("Metric m = MSE, Partition p = validation"))
        r = self.check(program("Metric m = MAE"), errors=["E402"])
        self.assertIn("MSE", r.errors[0].message)
        self.check(program('Metric m = "MSE"'), errors=["E401"])

    def test_enum_config_is_editable(self):
        ENUM_TYPES["Metric"].add("MAE")
        try:
            self.check(program("Metric m = MAE"))
        finally:
            ENUM_TYPES["Metric"].discard("MAE")

    # --- domínio -----------------------------------------------------
    def split_src(self, params):
        return DATASET.replace(
            "-> TimeSeries;",
            f"-> TimeSeries;\n    method split({params}) -> Partitions;",
        ) + MODEL + experiment("Integer step_ahead = 1")

    def test_split_ok_with_float_tolerance(self):
        self.check(self.split_src("Real train = 0.7, Real validation = 0.2, Real test = 0.1"))
        self.check(self.split_src("Real train = 1, Real validation = 0, Real test = 0"))

    def test_split_sum(self):
        r = self.check(self.split_src("Real train = 0.6, Real validation = 0.3, Real test = 0.2"),
                       errors=["E501"])
        self.assertIn("somar 1", r.errors[0].message)

    def test_split_out_of_range(self):
        self.check(self.split_src("Real train = 1.2, Real validation = -0.2, Real test = 0"),
                   errors=["E501"])

    def test_split_missing_default(self):
        self.check(self.split_src("Real train = 0.6, Real validation, Real test = 0.2"),
                   warnings=["W602"])

    def test_positive_params(self):
        self.check(program("Integer step_ahead = 0"), errors=["E502"])
        self.check(program("Integer max_dimension = -3"), errors=["E502"])
        self.check(program("IntegerList hidden_neurons = [10, 0, -5]"),
                   errors=["E502", "E502"])

    def test_w605_only_on_add_intercept(self):
        src = DATASET.replace(
            "-> TimeSeries;",
            "-> TimeSeries;\n    method add_intercept(Train train = ones, "
            "Validation validation = zeros, Test test = ones) -> Partitions;",
        ) + MODEL + experiment("Integer step_ahead = 1")
        self.check(src, warnings=["W605"])
        self.check(program("Validation v = zeros"))

    def test_w603_unused_model(self):
        r = self.check(program() + "Model LinearRegression: lr2 { method train(Train X) -> M; "
                       "method predict(Dataset X) -> P; }", warnings=["W603"])
        self.assertIn("lr2", r.warnings[0].message)

    def test_positions(self):
        r = analyze_source("Model M: m {\n  method train(Integer x = 1.5) -> M;\n}")
        e = next(d for d in r.errors if d.code == "E401")
        self.assertEqual((e.line, e.col), (2, 28))
        e = next(d for d in r.errors if d.code == "E201")
        self.assertEqual((e.line, e.col), (1, 10))


if __name__ == "__main__":
    unittest.main()
