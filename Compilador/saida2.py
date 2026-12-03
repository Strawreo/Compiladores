# Gerado pelo transpiler do DSL de ML (Compilador/compilador.py)
# Este arquivo depende de numpy, pandas, tensorflow e dsl_datasets.

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from dsl_datasets import (
    load_source, split_data, normalize_min_max, create_lags,
    add_intercept, xor_features, xor_targets,
    select_features, select_target,
)

def linear_regression_build(input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def linear_regression_train(X, Y, hidden_neurons=10, activation=relu):
    X = np.asarray(X, dtype='float32')
    Y = np.asarray(Y, dtype='float32').reshape(-1, 1)
    model = linear_regression_build(X.shape[1])
    model.fit(X, Y, epochs=100, verbose=0)
    return {'model': model}

def linear_regression_predict(model_dict, X):
    model = model_dict['model']
    X = np.asarray(X, dtype='float32')
    preds = model.predict(X, verbose=0)
    return preds.reshape(-1)

def pollution_forecast_run(data='pollution', model='linear_regression', max_dimension=30, step_ahead=1, validation_metric='MSE'):
    raw = load_source('pollutn.txt')
    train_s, valid_s, test_s = split_data(raw, train=0.6, validation=0.2, test=0.2)
    train_s, valid_s, test_s, mins, maxs = normalize_min_max(train_s, valid_s, test_s)
    candidates = range(1, int(max_dimension) + 1)
    best_value = float('inf')
    best = None
    errors = []
    for c in candidates:
        train_x, train_y = create_lags(train_s, c, int(step_ahead))
        valid_x, valid_y = create_lags(valid_s, c, int(step_ahead))
        test_x, test_y = create_lags(test_s, c, int(step_ahead))
        train_x, valid_x, test_x = add_intercept(train_x, valid_x, test_x)
        trained = linear_regression_train(train_x, train_y)
        pred_val = linear_regression_predict(trained, valid_x)
        err = float(np.mean((pred_val - valid_y) ** 2))
        errors.append(err)
        match err < best_value:
            case True:
                best_value = err
                best = (trained, test_x, test_y)
    trained, test_x, test_y = best
    pred_test = linear_regression_predict(trained, test_x)
    mse_test = float(np.mean((pred_test - test_y) ** 2))
    print(f'Best validation MSE = {best_value}')
    print(f'MSE test = {mse_test}')
    return {'mse_test': mse_test, 'best_value': best_value, 'errors': errors}


