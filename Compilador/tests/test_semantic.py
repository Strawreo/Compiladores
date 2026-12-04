"""Tests for the procedural ML DSL compiler."""

import os
import unittest

from lark import Tree
from lark.exceptions import UnexpectedCharacters, UnexpectedToken

from Compilador.compilador import (
    ENUM_TYPES,
    analise_semantica,
    avaliador,
    interpretador,
    parser,
)


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURES = os.path.join(ROOT, "GLC")


def read_example(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as file:
        return file.read()


def analyze_source(source):
    return analise_semantica(parser.parse(source))


class ParserTests(unittest.TestCase):
    def test_parser_returns_lark_tree_and_keeps_empty_parameters_and_lists(self):
        tree = parser.parse(
            "Dataset Data: data { "
            "method empty() -> Data; "
            "method values(IntegerList items = []) -> Data; "
            "}"
        )
        self.assertIs(type(tree), Tree)
        methods = [node for node in tree.children[0].children if isinstance(node, Tree)]
        self.assertEqual(len(methods[0].children), 2)
        parameter_list = next(
            node for node in methods[1].children
            if isinstance(node, Tree) and node.data == "parameter_list"
        )
        self.assertEqual(parameter_list.children[0].children[2].children, [])

    def test_lexer_and_syntax_errors_are_lark_errors(self):
        with self.assertRaises(UnexpectedCharacters):
            parser.parse("Dataset Data: data { @ }")
        with self.assertRaises(UnexpectedToken):
            parser.parse("Dataset Data: data {")


class SemanticTests(unittest.TestCase):
    def test_examples_are_semantically_valid(self):
        for name in (
            "exemplo_pollutn.lang",
            "exemplo_perceptron.lang",
            "exemplo_elm_regressao.lang",
        ):
            with self.subTest(name=name):
                result = analyze_source(read_example(name))
                self.assertTrue(result["ok"], result["errors"])

    def test_pollution_warning_keeps_position_and_location(self):
        result = analyze_source(read_example("exemplo_pollutn.lang"))
        self.assertEqual([item["code"] for item in result["warnings"]], ["W605"])
        warning = result["warnings"][0]
        self.assertEqual((warning["line"], warning["col"]), (8, 70))
        self.assertEqual(warning["location"], "pollution.add_intercept(validation)")

    def test_semantic_errors_report_duplicate_and_invalid_defaults(self):
        source = """
Model M: m {
    method train(Train X) -> M;
    method predict(Dataset X) -> Prediction;
}
Dataset Data: data { method source(String path = 3) -> Data; }
Dataset Duplicate: m { method source(String path) -> Duplicate; }
"""
        result = analyze_source(source)
        self.assertEqual(
            [item["code"] for item in result["errors"]],
            ["E401", "E101"],
        )
        self.assertEqual(result["errors"][0]["location"], "data.source(path)")

    def test_missing_block_reference_is_rejected(self):
        source = """
Dataset Data: data { method source(String path = "a.txt") -> Data; }
Model M: model {
    method train(Train X) -> M;
    method predict(Dataset X) -> Prediction;
}
Experiment E: experiment {
    method run(Data data = missing, M model = model) -> Result;
}
"""
        result = analyze_source(source)
        self.assertFalse(result["ok"])
        self.assertEqual([item["code"] for item in result["errors"]], ["E301"])

    def test_enum_configuration_remains_editable(self):
        ENUM_TYPES["Metric"].add("MAE")
        try:
            result = analyze_source(
                'Dataset Data: data { method source(String path = "a") -> Data; }'
                'Model M: m { method train(Train X) -> M; method predict(Dataset X) -> P; }'
                'Experiment E: e { method run(Data data = data, M model = m, '
                'Metric metric = MAE) -> R; }'
            )
            self.assertTrue(result["ok"], result["errors"])
        finally:
            ENUM_TYPES["Metric"].discard("MAE")


class CompilerFlowTests(unittest.TestCase):
    def test_keras_activation_defaults_are_python_string_literals(self):
        source = """
Dataset Data: data {
    method source(String path = "data.txt") -> Data;
    method split(Real train = 0.6, Real validation = 0.2, Real test = 0.2) -> Partitions;
}
Model Regressor: model {
    method train(Train X, Target Y, Integer hidden_neurons = 10) -> Regressor;
    method predict(Dataset X) -> Prediction;
}
Experiment Run: experiment {
    method run(Data data = data, Regressor model = model) -> Result;
}
"""
        code = interpretador(source)
        compile(code, "generated.py", "exec")
        self.assertIn("layers.Dense(10, activation='relu')", code)
        self.assertIn("activation='relu'):", code)
        self.assertNotIn("activation=relu", code)

    def test_custom_keras_activation_default_is_quoted(self):
        source = """
Dataset Data: data {
    method source(String path = "data.txt") -> Data;
    method split(Real train = 0.6, Real validation = 0.2, Real test = 0.2) -> Partitions;
}
Model Network: model {
    method train(
        Train X,
        Target Y,
        Integer hidden_neurons = 10,
        ActivationFunction activation = sigmoid
    ) -> Network;
    method predict(Dataset X) -> Prediction;
}
Experiment Run: experiment {
    method run(Data data = data, Network model = model) -> Result;
}
"""
        code = interpretador(source)
        compile(code, "generated.py", "exec")
        self.assertIn("layers.Dense(10, activation='sigmoid')", code)
        self.assertIn("activation='sigmoid'):", code)

    def test_generated_python_compiles_for_all_examples(self):
        for name in (
            "exemplo_pollutn.lang",
            "exemplo_perceptron.lang",
            "exemplo_elm_regressao.lang",
        ):
            with self.subTest(name=name):
                tree = parser.parse(read_example(name))
                result = analise_semantica(tree)
                self.assertTrue(result["ok"], result["errors"])
                code = avaliador(tree)
                compile(code, name, "exec")
                self.assertIn("_run(", code)
                self.assertNotIn("from dsl_datasets import", code)

    def test_interpretador_validates_before_generating_code(self):
        invalid = "Model M: m { method train(Train X) -> M; }"
        with self.assertRaisesRegex(ValueError, "erro\\(s\\) semântico\\(s\\)"):
            interpretador(invalid)

        valid = read_example("exemplo_perceptron.lang")
        generated = interpretador(valid)
        compile(generated, "exemplo_perceptron.py", "exec")

    def test_classifier_generation_uses_cross_kernel_for_prediction(self):
        generated = interpretador(read_example("exemplo_perceptron.lang"))
        compile(generated, "exemplo_perceptron.py", "exec")
        self.assertIn("'X_train': X.copy()", generated)
        self.assertIn("X.dot(X_train.T)", generated)
        self.assertIn("model.predict(Xk, verbose=0)", generated)


if __name__ == "__main__":
    unittest.main()
