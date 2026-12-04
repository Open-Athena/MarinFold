"""Frozen ESM-2 attention features and small logistic contact readouts."""

import datetime as dt
import hashlib
import platform
import socket
import time
from pathlib import Path

import esm
import numpy as np
import torch
from esm.modules import apc, symmetrize

MODEL = "esm2_t33_650M_UR50D"


def eligible_pairs(mapping: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return resolved upper-triangle pairs valid in both residue coordinate systems."""
    positions = np.asarray(sorted(mapping), dtype=np.int64)
    a, b = np.triu_indices(len(positions), 1)
    i, j = positions[a], positions[b]
    mapped = np.asarray([mapping[int(p)] for p in positions])
    keep = (j - i >= 6) & (mapped[b] - mapped[a] >= 6)
    return i[keep], j[keep]


def top_pairs(scores: np.ndarray, mapping: dict[int, int], count: int) -> list[list[int]]:
    """Rank finite scores with stable ties, filtering before imposing the budget."""
    i, j = eligible_pairs(mapping)
    if len(i) < count or not np.isfinite(scores[i, j]).all():
        raise ValueError("Insufficient eligible pairs or nonfinite scores")
    order = np.argsort(-scores[i, j], kind="stable")[:count]
    return [[int(i[k]), int(j[k])] for k in order]


class FrozenESM:
    """Expose the released head's exact APC features without modifying ESM code."""

    def __init__(self) -> None:
        started = time.monotonic()
        torch.set_num_threads(8)
        self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.model = self.model.cuda().eval().requires_grad_(False)
        self.convert = self.alphabet.get_batch_converter()
        props = torch.cuda.get_device_properties(0)
        self.metadata = {"model_load_seconds": time.monotonic() - started,
            "gpu_name": props.name, "gpu_total_memory_gb": props.total_memory / 1e9,
            "gpu_compute_capability": f"{props.major}.{props.minor}", "hostname": socket.gethostname(),
            "platform": platform.platform(), "torch_version": str(torch.__version__), "runner_tag": "local",
            "model_nickname": MODEL}

    @torch.inference_mode()
    def features(self, stem: str, sequence: str) -> tuple[torch.Tensor, dict]:
        """Return [660,L,L] symmetrized/APC attention features and measured timing."""
        _, _, tokens = self.convert([(stem, sequence)])
        tokens = tokens.cuda()
        torch.cuda.synchronize()
        started = time.monotonic()
        output = self.model(tokens, need_head_weights=True)
        length = len(sequence)
        attentions = output["attentions"][0, :, :, 1:-1, 1:-1].reshape(660, length, length)
        # Process one layer at a time to avoid several full-size temporaries for
        # the longest proteins. APC is independent for every attention head.
        features = torch.empty_like(attentions)
        for start in range(0, 660, 20):
            features[start:start + 20] = apc(symmetrize(attentions[start:start + 20]))
        torch.cuda.synchronize()
        timing = dict(stem=stem, n_residues=length, n_pairs=length * (length - 1) // 2,
            mode="esm2_attention_features", elapsed_seconds=time.monotonic() - started,
            total_seconds=self.metadata["model_load_seconds"] + time.monotonic() - started,
            timestamp_utc=dt.datetime.now(dt.UTC).isoformat(), **self.metadata)
        return features, timing

    @torch.inference_mode()
    def released_scores(self, features: torch.Tensor) -> np.ndarray:
        """Apply the official released 660-weight contact regression."""
        scores = torch.nn.functional.linear(
            features.permute(1, 2, 0), self.model.contact_head.regression.weight,
            self.model.contact_head.regression.bias).squeeze(-1).sigmoid()
        return scores.cpu().numpy()

    def provenance(self) -> dict:
        """Identify backbone, released regression weights, and token vocabulary."""
        folder = Path(torch.hub.get_dir()) / "checkpoints"
        paths = [folder / f"{MODEL}.pt", folder / f"{MODEL}-contact-regression.pt"]
        return dict(model=MODEL, fair_esm_version=esm.__version__,
            files_sha256={p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest() for p in paths},
            alphabet=self.alphabet.all_toks, **self.metadata)
