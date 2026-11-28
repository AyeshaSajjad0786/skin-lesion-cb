"""
Validation-only class-bias tuning for the CB-1 gated model.

Run from the repository root, for example:
python src/tune_biases.py --run_dir runs_texdrop/cb1_lbp_gated_seed42

The script:
1. Tunes additive class biases using validation predictions ONLY.
2. Reports original and tuned validation balanced accuracy.
3. Applies the frozen biases to test predictions, if present.
4. Saves tuned prediction CSVs and a JSON summary.

Biases are added to log probabilities (equivalent to logit offsets).
No test labels are used to select the biases.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score

CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def load_predictions(path):
    df = pd.read_csv(path)

    required = {"y_true"} | {f"prob_{c}" for c in CLASS_NAMES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    y = df["y_true"].to_numpy(dtype=int)
    probs = df[[f"prob_{c}" for c in CLASS_NAMES]].to_numpy(dtype=float)

    if not np.isfinite(probs).all():
        raise ValueError(f"Non-finite probabilities found in {path}")
    if (probs < 0).any():
        raise ValueError(f"Negative probabilities found in {path}")

    probs = np.clip(probs, 1e-12, 1.0)
    return df, y, probs


def predict_with_bias(probs, biases):
    # Adding biases to log probabilities is equivalent to adding
    # class-specific offsets to logits before softmax/argmax.
    adjusted_scores = np.log(np.clip(probs, 1e-12, 1.0)) + biases
    return adjusted_scores.argmax(axis=1)


def tune_biases(y, probs, bound=0.25, step=0.025, passes=4):
    """
    Deterministic coordinate search maximizing validation balanced accuracy.
    Biases are constrained to [-bound, +bound] to limit extreme corrections.
    """
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    biases = np.zeros(len(CLASS_NAMES), dtype=float)
    grid = np.arange(-bound, bound + step / 2, step)

    def score(candidate):
        pred = (log_probs + candidate).argmax(axis=1)
        return balanced_accuracy_score(y, pred)

    for _ in range(passes):
        previous_score = score(biases)

        for class_idx in range(len(CLASS_NAMES)):
            best_bias = biases[class_idx]
            best_score = score(biases)

            for candidate_bias in grid:
                candidate = biases.copy()
                candidate[class_idx] = candidate_bias
                candidate_score = score(candidate)

                # Prefer smaller absolute biases when scores tie.
                if (
                    candidate_score > best_score + 1e-12
                    or (
                        abs(candidate_score - best_score) <= 1e-12
                        and abs(candidate_bias) < abs(best_bias)
                    )
                ):
                    best_score = candidate_score
                    best_bias = candidate_bias

            biases[class_idx] = best_bias

        if score(biases) <= previous_score + 1e-12:
            break

    return biases


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class_recall": [
            float(np.mean(pred[y == i] == i)) if np.any(y == i) else None
            for i in range(len(CLASS_NAMES))
        ],
    }


def save_adjusted_csv(source_df, probs, y, biases, output_path):
    pred = predict_with_bias(probs, biases)
    out = source_df.copy()
    out["y_pred_original"] = out["y_pred"] if "y_pred" in out else probs.argmax(axis=1)
    out["y_pred"] = pred
    out["predicted_class"] = [CLASS_NAMES[int(i)] for i in pred]

    # Store the adjusted scores as normalized probabilities for convenient
    # downstream use. These are not recalibrated confidence estimates.
    scores = np.log(np.clip(probs, 1e-12, 1.0)) + biases
    scores -= scores.max(axis=1, keepdims=True)
    adjusted = np.exp(scores)
    adjusted /= adjusted.sum(axis=1, keepdims=True)

    for i, name in enumerate(CLASS_NAMES):
        out[f"prob_{name}"] = adjusted[:, i]

    out.to_csv(output_path, index=False)
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True,
                        help="Folder containing val_predictions.csv and test_predictions.csv")
    parser.add_argument("--bound", type=float, default=0.25)
    parser.add_argument("--step", type=float, default=0.025)
    parser.add_argument("--passes", type=int, default=4)
    args = parser.parse_args()

    val_path = os.path.join(args.run_dir, "val_predictions.csv")
    test_path = os.path.join(args.run_dir, "test_predictions.csv")

    val_df, val_y, val_probs = load_predictions(val_path)

    original_val_pred = val_probs.argmax(axis=1)
    original_val_metrics = metrics(val_y, original_val_pred)

    biases = tune_biases(
        val_y,
        val_probs,
        bound=args.bound,
        step=args.step,
        passes=args.passes,
    )

    tuned_val_pred = predict_with_bias(val_probs, biases)
    tuned_val_metrics = metrics(val_y, tuned_val_pred)

    save_adjusted_csv(
        val_df, val_probs, val_y, biases,
        os.path.join(args.run_dir, "val_predictions_tuned.csv")
    )

    summary = {
        "class_names": CLASS_NAMES,
        "biases": {name: float(biases[i]) for i, name in enumerate(CLASS_NAMES)},
        "search": {
            "method": "coordinate search on validation balanced accuracy",
            "bound": args.bound,
            "step": args.step,
            "passes": args.passes,
        },
        "validation_original": original_val_metrics,
        "validation_tuned": tuned_val_metrics,
    }

    if os.path.exists(test_path):
        test_df, test_y, test_probs = load_predictions(test_path)

        # Biases are frozen here. Test labels are used only to report final
        # metrics, never to tune or modify the biases.
        original_test_pred = test_probs.argmax(axis=1)
        tuned_test_pred = predict_with_bias(test_probs, biases)

        summary["test_original"] = metrics(test_y, original_test_pred)
        summary["test_tuned"] = metrics(test_y, tuned_test_pred)

        save_adjusted_csv(
            test_df, test_probs, test_y, biases,
            os.path.join(args.run_dir, "test_predictions_tuned.csv")
        )
    else:
        summary["test_note"] = "test_predictions.csv not found; test evaluation skipped"

    with open(os.path.join(args.run_dir, "bias_tuning_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nValidation results")
    print(f"Original BA: {original_val_metrics['balanced_accuracy']:.4%}")
    print(f"Tuned BA:    {tuned_val_metrics['balanced_accuracy']:.4%}")
    print(f"Change:      {(tuned_val_metrics['balanced_accuracy'] - original_val_metrics['balanced_accuracy']) * 100:+.2f} percentage points")

    print("\nLearned biases")
    for name, value in summary["biases"].items():
        print(f"{name:5s}: {value:+.3f}")

    if "test_original" in summary:
        print("\nTest results (biases selected on validation only)")
        print(f"Original BA: {summary['test_original']['balanced_accuracy']:.4%}")
        print(f"Tuned BA:    {summary['test_tuned']['balanced_accuracy']:.4%}")
        print(f"Change:      {(summary['test_tuned']['balanced_accuracy'] - summary['test_original']['balanced_accuracy']) * 100:+.2f} percentage points")

    print(f"\nSaved results in: {args.run_dir}")


if __name__ == "__main__":
    main()
