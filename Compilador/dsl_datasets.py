"""Helpers de dataset compartilhados por todo programa transpilado.

Este módulo é importado pelo código Python produzido por :mod:`Compilador.codegen`,
então o arquivo gerado precisa conter apenas modelos e experimentos.
"""

import numpy as np
import pandas as pd


def load_source(path):
    """Carrega o dataset de ``path`` (``.xlsx`` -> pandas, senão NumPy)."""
    if path.endswith(".xlsx"):
        return pd.read_excel(path)
    return np.loadtxt(path)


def xor_features(source="xor_truth_table"):
    return np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def xor_targets(source="xor_labels"):
    return np.array([0, 1, 1, 0])


def split_data(data, train=0.6, validation=0.2, test=0.2):
    n = len(data)
    train_i = int(train * n)
    valid_i = int(validation * n)
    return data[:train_i], data[train_i:train_i + valid_i], data[train_i + valid_i:]


def normalize_min_max(train_data, valid_data, test_data):
    mins = np.min(train_data, axis=0)
    maxs = np.max(train_data, axis=0)
    denom = maxs - mins
    denom[denom == 0] = 1
    train_n = (train_data - mins) / denom
    valid_n = (valid_data - mins) / denom
    test_n = (test_data - mins) / denom
    return train_n, valid_n, test_n, mins, maxs


def create_lags(series, dimension, step_ahead):
    df = pd.Series(series)
    shifted = pd.concat([df.shift(i) for i in range(dimension + step_ahead)], axis=1)
    supervised = shifted.iloc[dimension:, 1:]
    target = shifted.iloc[dimension:, 0]
    return supervised.values, target.values


def add_intercept(train_arr, valid_arr, test_arr):
    train_arr = np.hstack([train_arr, np.ones((train_arr.shape[0], 1))])
    valid_arr = np.hstack([valid_arr, np.ones((valid_arr.shape[0], 1))])
    test_arr = np.hstack([test_arr, np.ones((test_arr.shape[0], 1))])
    return train_arr, valid_arr, test_arr


def select_features(data, drop_initial_columns=2, exclude_final_columns=2):
    if exclude_final_columns > 0:
        return data.iloc[:, drop_initial_columns:-exclude_final_columns]
    return data.iloc[:, drop_initial_columns:]


def select_target(data, offset_from_end=2):
    return data.iloc[:, -offset_from_end]
