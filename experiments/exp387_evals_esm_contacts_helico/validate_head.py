"""Measure both readouts on the independent validation pairs without reselection."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Record calibration/ranking diagnostics on the frozen 64-protein validation set."""
    torch.set_num_threads(8)
    records=json.loads((ROOT/"scratch/inputs/train.json").read_text())
    training=json.loads((ROOT/"data/training_result.json").read_text())
    saved=np.load(ROOT/training["checkpoint"]/"head.npz")
    released=torch.load(Path(torch.hub.get_dir())/"checkpoints/esm2_t33_650M_UR50D-contact-regression.pt",weights_only=True)["model"]
    weights={"esm2_released":(released["contact_head.regression.weight"].reshape(-1).cuda(),
                              float(released["contact_head.regression.bias"].item())),
             "esm2_confind":(torch.tensor(saved["weight"]/saved["scale"],device="cuda"),
                             float(saved["bias"]-(saved["weight"]*saved["mean"]/saved["scale"]).sum()))}
    values={arm:[] for arm in weights}
    labels=[]
    with torch.inference_mode():
        for row in records:
            if row["split"]!="validation":
                continue
            with np.load(ROOT/"scratch/features"/f"{row['stem']}.npz") as feature:
                x=torch.tensor(feature["x"].astype(np.float32),device="cuda")
                labels.append(feature["y"])
                for arm,(weight,bias) in weights.items():
                    values[arm].append((x@weight+bias).cpu().numpy())
    y=np.concatenate(labels)
    rows=[]
    for arm,parts in values.items():
        logits=np.concatenate(parts).astype(np.float64)
        rows.append({"arm": arm,"n_proteins": 64,"n_pairs": len(y),"positive_fraction": float(y.mean()),
            "bce": log_loss(y,expit(logits)),"roc_auc": roc_auc_score(y,logits),
            "average_precision": average_precision_score(y,logits)})
    pd.DataFrame(rows).to_csv(ROOT/"data/independent_validation.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    main()
