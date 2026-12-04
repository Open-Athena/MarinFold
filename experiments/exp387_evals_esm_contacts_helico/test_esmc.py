"""Numerical checks for the ESM-C contact-feature adapter."""

import numpy as np
import pytest
import torch

from esmc_pipeline import apc_features


def test_apc_agrees_with_independent_double_precision_reference() -> None:
    """Compare directed attention against the symmetric marginal correction."""
    rng = np.random.default_rng(387)
    attention = rng.random((3, 17, 17))
    attention /= attention.sum(axis=-1, keepdims=True)
    symmetric = attention + attention.transpose(0, 2, 1)
    expected = np.empty_like(symmetric)
    for head, matrix in enumerate(symmetric):
        expected[head] = matrix - np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / matrix.sum()
    actual = apc_features(torch.tensor(attention, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(actual, actual.transpose(0, 2, 1))


def test_zero_attention_mass_is_rejected() -> None:
    """Fail explicitly instead of propagating NaN features into head training."""
    with pytest.raises(ValueError, match="attention mass"):
        apc_features(torch.zeros(2, 7, 7))
