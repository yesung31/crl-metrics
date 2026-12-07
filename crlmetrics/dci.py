# Copyright 2018 The DisentanglementLib Authors.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Implementation of Disentanglement, Completeness and Informativeness.

Based on "A Framework for the Quantitative Evaluation of Disentangled
Representations" (https://openreview.net/forum?id=By-7dz-AZ).
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.stats
from sklearn import ensemble, model_selection


def _compute_dci(mus_train, ys_train, mus_test, ys_test, factor_types=None):
    """Computes score based on both training and testing codes and factors."""
    scores = {}
    if factor_types is None:
        factor_types = ["discrete"] * ys_train.shape[0]
    importance_matrix, train_err, test_err = compute_importance_gbt(
        mus_train, ys_train, mus_test, ys_test, factor_types
    )
    assert importance_matrix.shape[0] == mus_train.shape[0]
    assert importance_matrix.shape[1] == ys_train.shape[0]
    scores["informativeness_train"] = train_err
    scores["informativeness_test"] = test_err
    scores["disentanglement"] = disentanglement(importance_matrix)
    scores["completeness"] = completeness(importance_matrix)
    return scores


def compute_importance_gbt(x_train, y_train, x_test, y_test, factor_types):
    """Compute importance based on gradient boosted trees."""
    num_factors = y_train.shape[0]
    assert num_factors == len(factor_types)
    num_codes = x_train.shape[0]
    x_train_t = np.ascontiguousarray(x_train.T)
    x_test_t = np.ascontiguousarray(x_test.T)

    def _fit_factor(i):
        if factor_types[i] == "discrete":
            model = ensemble.GradientBoostingClassifier()
        else:
            model = ensemble.GradientBoostingRegressor()
        model.fit(x_train_t, y_train[i, :])
        imp = np.abs(model.feature_importances_)
        tr_acc = np.mean(model.predict(x_train_t) == y_train[i, :])
        te_acc = np.mean(model.predict(x_test_t) == y_test[i, :])
        return imp, tr_acc, te_acc

    workers = min(num_factors, os.cpu_count() or 1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_fit_factor, range(num_factors)))
    else:
        results = [_fit_factor(i) for i in range(num_factors)]

    importance_matrix = np.zeros(shape=[num_codes, num_factors], dtype=np.float64)
    train_loss = []
    test_loss = []
    for i, (imp, tr_acc, te_acc) in enumerate(results):
        importance_matrix[:, i] = imp
        train_loss.append(tr_acc)
        test_loss.append(te_acc)
    return importance_matrix, np.mean(train_loss), np.mean(test_loss)


def disentanglement_per_code(importance_matrix):
    """Compute disentanglement score of each code."""
    # importance_matrix is of shape [num_codes, num_factors].
    return 1.0 - scipy.stats.entropy(
        importance_matrix.T + 1e-11, base=importance_matrix.shape[1]
    )


def disentanglement(importance_matrix):
    """Compute the disentanglement score of the representation."""
    per_code = disentanglement_per_code(importance_matrix)
    if importance_matrix.sum() == 0.0:
        importance_matrix = np.ones_like(importance_matrix)
    code_importance = importance_matrix.sum(axis=1) / importance_matrix.sum()

    return np.sum(per_code * code_importance)


def completeness_per_factor(importance_matrix):
    """Compute completeness of each factor."""
    # importance_matrix is of shape [num_codes, num_factors].
    return 1.0 - scipy.stats.entropy(
        importance_matrix + 1e-11, base=importance_matrix.shape[0]
    )


def completeness(importance_matrix):
    """ "Compute completeness of the representation."""
    per_factor = completeness_per_factor(importance_matrix)
    if importance_matrix.sum() == 0.0:
        importance_matrix = np.ones_like(importance_matrix)
    factor_importance = importance_matrix.sum(axis=0) / importance_matrix.sum()
    return np.sum(per_factor * factor_importance)


class DCIScore:
    """
    Class interface for DCI Metric, wrapping GBT-based implementation.
    Matches the project's expectation for (N, D) input shapes.
    """

    def __init__(self, train_percentage=0.8, random_state=42):
        self.train_percentage = train_percentage
        self.random_state = random_state

    def __call__(self, z_pred, z_true, factor_types=None):
        return self.compute(z_pred, z_true, factor_types)

    def compute(self, z_pred, z_true, factor_types=None):
        """
        Args:
            z_pred: (N, D_pred)
            z_true: (N, D_true)
            factor_types: List of "discrete" or "continuous" for each true factor.
        Returns:
            dict: {
                'disentanglement': float,
                'completeness': float,
                'informativeness': float,
                'informativeness_train': float,
                'informativeness_test': float
            }
        """
        # Convert to numpy if needed
        if hasattr(z_pred, "detach"):
            z_pred = z_pred.detach().cpu().numpy()
        if hasattr(z_true, "detach"):
            z_true = z_true.detach().cpu().numpy()

        # Split into train and test
        x_train, x_test, y_train, y_test = model_selection.train_test_split(
            z_pred,
            z_true,
            train_size=self.train_percentage,
            random_state=self.random_state,
        )

        # Transpose to (D, N) for _compute_dci
        scores = _compute_dci(x_train.T, y_train.T, x_test.T, y_test.T, factor_types)

        # For backward compatibility
        scores["informativeness"] = scores["informativeness_test"]

        return scores


if __name__ == "__main__":
    import torch

    print("Testing DCIScore (GBT-based)...")
    dci_metric = DCIScore()
    N, D = 200, 3  # Reduced size for faster test

    # Case: Discrete perfect match
    z_true = torch.randint(0, 5, (N, D)).float()
    z_pred = z_true.clone()
    scores = dci_metric(z_pred, z_true, factor_types=["discrete"] * D)
    print(f"Perfect match (discrete): {scores}")
