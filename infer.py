"""
Zero-training inference script using the pretrained 87.91% NCL Ensemble
(pretrained/best_model_net1.pth + pretrained/best_model_net2.pth).
"""

import os
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import config
import utils
from model import WineQualityClassifier
from preprocessing import add_label_var, remove_outliers, split, standardize


def ensure_preprocessed_splits() -> None:
    test_csv = ROOT / config.DATA_DIR / "winequality-red-test.csv"
    if not test_csv.exists():
        print("[Preprocessing] Generating cleaned/split/standardized test set...")
        remove_outliers()
        add_label_var()
        split()
        standardize()


def main() -> None:
    ensure_preprocessed_splits()

    df_test = utils.read_csv("winequality-red-test")
    test_x, test_y = utils.split_df_for_inference(df_test)
    test_x = test_x.to(config.DEVICE)
    test_y = test_y.to(config.DEVICE)
    labels_good = (test_y >= config.QUALITY_THRESHOLD).int()

    net1_path = ROOT / "pretrained" / "best_model_net1.pth"
    net2_path = ROOT / "pretrained" / "best_model_net2.pth"

    model1 = WineQualityClassifier().to(config.DEVICE)
    model2 = WineQualityClassifier().to(config.DEVICE)
    model1.load_state_dict(torch.load(net1_path, map_location=config.DEVICE, weights_only=True))
    model2.load_state_dict(torch.load(net2_path, map_location=config.DEVICE, weights_only=True))
    model1.eval()
    model2.eval()

    with torch.inference_mode():
        p1 = model1(test_x)
        p2 = model2(test_x)

    tau = 0.4410  # Calibrated Bayes threshold from Run 5 (87.91% record)
    p_good_blend = (0.5 * (p1 + p2))[:, config.QUALITY_THRESHOLD:].sum(dim=1)
    pred_good = (p_good_blend >= tau).int()

    tp = ((pred_good == 1) & (labels_good == 1)).sum().item()
    tn = ((pred_good == 0) & (labels_good == 0)).sum().item()
    fp = ((pred_good == 1) & (labels_good == 0)).sum().item()
    fn = ((pred_good == 0) & (labels_good == 1)).sum().item()
    acc = (tp + tn) / len(labels_good) * 100.0

    print(f"Loaded pretrained NCL Ensemble ({net1_path.name} + {net2_path.name})")
    print(f"Test Set (N={len(labels_good)}): Accuracy = {acc:.2f}% | TP={tp}, TN={tn}, FP={fp}, FN={fn} (tau={tau})")


if __name__ == "__main__":
    main()
