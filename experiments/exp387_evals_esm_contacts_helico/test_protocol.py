"""Exercise contact-coordinate invariants that could silently change the comparison."""

import numpy as np
import pandas as pd
import pytest
import torch
from esm.modules import ContactPredictionHead, apc, symmetrize

from analyze import confidence_select, summarize
from analyze_contacts import score_head
from audit_ground_truth import idealized_cb
from esm_head import eligible_pairs, top_pairs
from prepare import residue_map


def test_apc_features_match_released_head() -> None:
    """Removing BOS/EOS before APC must reproduce fair-esm's public head."""
    torch.manual_seed(387)
    tokens = torch.tensor([[0,5,6,7,8,9,10,11,12,2]])
    attentions = torch.rand(1,3,2,10,10).softmax(-1)
    head = ContactPredictionHead(6, prepend_bos=True, append_eos=True, eos_idx=2)
    expected = head(tokens, attentions)
    features = apc(symmetrize(attentions[0,:,:,1:-1,1:-1].reshape(6,8,8)))
    actual = torch.nn.functional.linear(features.permute(1,2,0),head.regression.weight,head.regression.bias).squeeze(-1).sigmoid()
    torch.testing.assert_close(actual, expected[0])


def test_filter_mapped_separation_before_budget() -> None:
    """Missing residues can make a high-ranked prompt pair too short for Helico."""
    mapping = {0:0, 3:1, 6:2, 9:3, 12:4, 15:5, 18:6, 21:7}
    scores = np.zeros((22,22))
    scores[0,6] = 1
    scores[0,18] = .8
    scores[3,21] = .7
    assert top_pairs(scores,mapping,2) == [[0,18],[3,21]]
    i,j = eligible_pairs(mapping)
    assert all(mapping[b]-mapping[a] >= 6 for a,b in zip(i,j))


def test_mapping_and_ambiguous_insertion() -> None:
    assert residue_map("ACDEFG", "AXCDEFG", [0,2,3,4,5,6]) == {0:0,2:1,3:2,4:3,5:4,6:5}
    with pytest.raises(ValueError, match="Ambiguous"):
        residue_map("AAXCD", "ACD", [0,1,2])


def test_top_pairs_fail_loudly() -> None:
    matrix = np.zeros((8,8))
    matrix[0,7] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        top_pairs(matrix, dict(enumerate(range(8))), 1)
    with pytest.raises(ValueError, match="Insufficient"):
        top_pairs(np.zeros((5,5)), dict(enumerate(range(5))), 2)


def test_sample_selection_does_not_use_native_accuracy() -> None:
    samples=pd.DataFrame([
        {"stem":"target", "arm":"released", "sample_idx":0, "ranking_score":.1, "gdt_ts":.99},
        {"stem":"target", "arm":"released", "sample_idx":1, "ranking_score":.9, "gdt_ts":.30},
        {"stem":"target", "arm":"released", "sample_idx":2, "ranking_score":.9, "gdt_ts":.80},
    ])
    selected=confidence_select(samples)
    assert selected.sample_idx.tolist()==[1]
    assert selected.gdt_ts.tolist()==[.30]


def test_incomplete_paired_cohort_is_rejected() -> None:
    scores=pd.DataFrame([{"stem":"target1", "method":"released", "metric":"gdt_ts", "value":.7}])
    with pytest.raises(ValueError,match="Incomplete paired cohort"):
        summarize(scores,{"all":{"target1","target2"}})


def test_figure3_separation_uses_original_sequence_gaps() -> None:
    """Figure 3 retains a valid full-sequence pair that Helico's mapping excludes."""
    scores = np.zeros((9, 9))
    scores[0, 7] = 1.0  # Unresolved residue: ineligible despite the highest score.
    scores[3, 8] = .95
    scores[0, 8] = .8
    scores[1, 8] = .7
    correct, candidates, pairs = score_head(scores, [0, 1, 2, 3, 4, 8], {(0, 8)}, 1)
    assert pairs == [(0, 8)]
    assert correct == 1
    assert candidates == 3


def test_idealized_cb_matches_reference_and_preserves_missing_atoms() -> None:
    """Preserve ESM's dihedral sign and propagate unobserved backbones as NaN."""
    n = np.array([[1.4, 0.0, 0.0], [np.nan, np.nan, np.nan]])
    ca = np.zeros((2, 3))
    c = np.array([[0.6, 1.4, 0.0], [0.6, 1.4, 0.0]])
    predicted = idealized_cb(n, ca, c)
    # Fixed output from the official notebook's extend(C, N, CA, ...) routine.
    expected = np.array([-0.5307499118059058, -0.7724082119060806, 1.1992389608823064])
    np.testing.assert_allclose(predicted[0], expected, rtol=0, atol=1e-14)
    assert np.isnan(predicted[1]).all()
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    translation = np.array([3., 5., -8.])
    transformed = idealized_cb(n @ rotation + translation, ca @ rotation + translation, c @ rotation + translation)
    np.testing.assert_allclose(transformed[0], expected @ rotation + translation, rtol=0, atol=1e-14)
