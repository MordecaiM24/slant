#!/usr/bin/env python3
"""
Evaluation script for SCALE simulation results.
Compares agent predictions against ground truth labels and calculates metrics.
"""

import argparse
import json
import os
import pandas as pd
from typing import Dict, List, Tuple, Any
from collections import Counter
import numpy as np


def load_ground_truth(data_path: str, dataset_name: str) -> pd.DataFrame:
    """Load ground truth labels from the data file."""
    data_file = os.path.join(data_path, dataset_name, "data.xlsx")
    df = pd.read_excel(data_file)
    return df


def load_simulation_results(results_file: str) -> List[Dict[str, Any]]:
    """Load simulation results from JSON file."""
    with open(results_file, "r") as f:
        return json.load(f)


def extract_text_id_number(text_id: str) -> int:
    """Extract the numeric ID from text ID string (e.g., 'Text-1' -> 1)."""
    return int(text_id.split("-")[1])


def calculate_agreement_rate(responses: List[Dict[str, int]]) -> bool:
    """Check if all agents agree on the code."""
    if not responses:
        return False
    codes = [r["code"] for r in responses]
    return len(set(codes)) == 1


def get_majority_code(responses: List[Dict[str, int]]) -> int:
    """Get the majority vote code from agent responses."""
    codes = [r["code"] for r in responses]
    counter = Counter(codes)
    return counter.most_common(1)[0][0]


def normalize_label(label: Any, is_multi_label: bool) -> Any:
    """
    Normalize a label to a set (for multi-label) or int (for multi-class).
    NOTE: This is preliminary and may need adjustment based on actual data formats.
    """
    if is_multi_label:
        if isinstance(label, (list, set, tuple)):
            return set(int(x) for x in label)
        elif isinstance(label, str):
            cleaned = label.strip("[](){}")
            if "," in cleaned:
                return set(int(x.strip()) for x in cleaned.split(","))
            else:
                return {int(cleaned)}
        else:
            return {int(label)}
    else:
        if isinstance(label, (list, set, tuple)):
            return int(list(label)[0])
        return int(label)


def calculate_hamming_loss(
    y_true: List[Any], y_pred: List[Any], is_multi_label: bool = False
) -> float:
    """
    Calculate Hamming loss for classification.
    NOTE: This is preliminary and may need adjustment based on actual data formats.

    For multi-class (single-label): Hamming loss = error rate (1 - accuracy)
    For multi-label: Hamming loss = average fraction of labels that are incorrect
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    if not y_true:
        return 0.0

    if is_multi_label:
        # Multi-label: calculate average Hamming loss across samples
        total_loss = 0.0
        for true, pred in zip(y_true, y_pred):
            true_set = (
                normalize_label(true, True) if not isinstance(true, set) else true
            )
            pred_set = (
                normalize_label(pred, True) if not isinstance(pred, set) else pred
            )

            # Count incorrect labels (symmetric difference)
            incorrect = len(true_set.symmetric_difference(pred_set))
            # Normalize by union size
            union_size = len(true_set.union(pred_set))
            if union_size > 0:
                total_loss += incorrect / union_size
            else:
                total_loss += 0.0

        return total_loss / len(y_true)
    else:
        # Multi-class: simple error rate
        incorrect = sum(1 for true, pred in zip(y_true, y_pred) if true != pred)
        return incorrect / len(y_true)


def evaluate_simulation(
    results_file: str, data_path: str, dataset_name: str, output_file: str = None
) -> Dict[str, Any]:
    """
    Evaluate simulation results against ground truth.

    Returns:
        Dictionary containing evaluation metrics and detailed results.
    """
    # Load data
    df = load_ground_truth(data_path, dataset_name)
    simulation_log = load_simulation_results(results_file)

    # Prepare ground truth mapping: text_id -> label
    # NOTE: This is a preliminary implementation for multi-label support.
    # The actual format detection may need adjustment based on real data formats.
    ground_truth = {}
    is_multi_label = False

    # Check first non-null label to determine format
    sample_label = None
    for idx, row in df.iterrows():
        if pd.notna(row["Label"]):
            sample_label = row["Label"]
            break

    if sample_label is not None:
        # Detect if multi-label
        if isinstance(sample_label, (list, set, tuple)):
            is_multi_label = True
        elif isinstance(sample_label, str) and (
            "," in sample_label or "[" in sample_label
        ):
            is_multi_label = True

        # Load all labels
        for idx, row in df.iterrows():
            text_id = f"Text-{idx+1}"
            label_val = row["Label"]
            if pd.notna(label_val):
                if is_multi_label:
                    if isinstance(label_val, (list, set, tuple)):
                        ground_truth[text_id] = set(int(x) for x in label_val)
                    elif isinstance(label_val, str):
                        cleaned = label_val.strip("[](){}")
                        if "," in cleaned:
                            ground_truth[text_id] = set(
                                int(x.strip()) for x in cleaned.split(",")
                            )
                        else:
                            ground_truth[text_id] = {int(cleaned)}
                    else:
                        ground_truth[text_id] = {int(label_val)}
                else:
                    ground_truth[text_id] = int(label_val)

    # Collect predictions and agreements
    coding_phase_results = []
    discussion_phase_results = []
    coding_agreements = []
    discussion_agreements = []

    all_text_ids = []
    coding_predictions = {}  # text_id -> list of codes from all agents
    final_predictions = {}  # text_id -> final code (after discussion or majority vote)

    # Process each chunk
    for chunk_log in simulation_log:
        chunk_id = chunk_log["chunk_id"]

        # Process coding phase
        coding_results = chunk_log.get("coding_phase", {}).get("results", {})
        coding_phase_agreements = chunk_log.get("coding_phase", {}).get(
            "agreements", {}
        )

        for text_id, responses in coding_results.items():
            if text_id not in ground_truth:
                continue  # Skip if no ground truth available

            all_text_ids.append(text_id)
            codes = [r["code"] for r in responses]
            coding_predictions[text_id] = codes

            # Check agreement
            agreement = calculate_agreement_rate(responses)
            coding_agreements.append(agreement)
            coding_phase_results.append(
                {
                    "text_id": text_id,
                    "ground_truth": ground_truth[text_id],
                    "predictions": codes,
                    "agreement": agreement,
                    "majority_code": get_majority_code(responses),
                }
            )

        # Process discussion phase
        discussion_results = chunk_log.get("discussion_phase", {}).get("results", {})
        discussion_phase_agreements = chunk_log.get("discussion_phase", {}).get(
            "agreements", {}
        )

        for text_id, responses in discussion_results.items():
            if text_id not in ground_truth:
                continue

            codes = [r["code"] for r in responses]

            # Check agreement
            agreement = calculate_agreement_rate(responses)
            discussion_agreements.append(agreement)

            # Use consensus if all agree, otherwise majority vote
            if agreement:
                final_code = codes[0]  # All codes are the same
            else:
                final_code = get_majority_code(responses)

            final_predictions[text_id] = final_code

            discussion_phase_results.append(
                {
                    "text_id": text_id,
                    "ground_truth": ground_truth[text_id],
                    "predictions": codes,
                    "agreement": agreement,
                    "final_code": final_code,
                }
            )

        # For texts without discussion (already agreed in coding phase), use coding phase results
        for text_id in coding_predictions:
            if text_id not in final_predictions:
                # No discussion happened, use coding phase majority vote
                final_predictions[text_id] = get_majority_code(
                    [{"code": c} for c in coding_predictions[text_id]]
                )

    # Calculate metrics
    # Agreement rates
    coding_agreement_rate = (
        sum(coding_agreements) / len(coding_agreements) if coding_agreements else 0.0
    )
    discussion_agreement_rate = (
        sum(discussion_agreements) / len(discussion_agreements)
        if discussion_agreements
        else 0.0
    )

    # Overall agreement rate (final state after discussion or coding phase)
    # Track final agreement status for each text
    final_agreements = {}
    texts_with_discussion = {r["text_id"] for r in discussion_phase_results}

    # For texts that went through discussion, use discussion phase agreement
    for result in discussion_phase_results:
        final_agreements[result["text_id"]] = result["agreement"]

    # For texts that didn't go through discussion, use coding phase agreement
    for result in coding_phase_results:
        if result["text_id"] not in final_agreements:
            final_agreements[result["text_id"]] = result["agreement"]

    overall_agreement_rate = (
        sum(final_agreements.values()) / len(final_agreements)
        if final_agreements
        else 0.0
    )

    # Classification accuracy
    # NOTE: For multi-label, this uses subset accuracy (exact match).
    # For multi-class, this is standard accuracy.
    y_true = []
    y_pred = []

    for text_id in sorted(all_text_ids, key=extract_text_id_number):
        if text_id in ground_truth:
            true_label = ground_truth[text_id]
            y_true.append(true_label)

            pred_label = final_predictions.get(
                text_id,
                get_majority_code(
                    [{"code": c} for c in coding_predictions.get(text_id, [])]
                ),
            )

            # Normalize prediction to match ground truth format
            if is_multi_label:
                # For multi-label, convert single prediction to set
                # NOTE: This assumes agents predict single codes even in multi-label tasks.
                # If agents can predict multiple codes, this would need adjustment.
                pred_label = {pred_label}
            else:
                pred_label = (
                    int(pred_label) if not isinstance(pred_label, int) else pred_label
                )

            y_pred.append(pred_label)

    # Calculate accuracy based on task type
    if is_multi_label:
        # Subset accuracy: exact match of all labels
        accuracy = (
            sum(
                1
                for true, pred in zip(y_true, y_pred)
                if isinstance(true, set) and isinstance(pred, set) and true == pred
            )
            / len(y_true)
            if y_true
            else 0.0
        )
    else:
        # Standard accuracy for multi-class
        accuracy = (
            sum(1 for true, pred in zip(y_true, y_pred) if true == pred) / len(y_true)
            if y_true
            else 0.0
        )

    # Hamming loss
    hamming_loss = calculate_hamming_loss(y_true, y_pred, is_multi_label)
    hamming_score = 1 - hamming_loss

    # Per-class metrics
    # NOTE: For multi-label, this calculates per-label metrics (label appears or not).
    # For multi-class, this is standard per-class metrics.
    if is_multi_label:
        # Collect all unique labels across all samples
        all_unique_labels = set()
        for true_label in y_true:
            if isinstance(true_label, set):
                all_unique_labels.update(true_label)
        for pred_label in y_pred:
            if isinstance(pred_label, set):
                all_unique_labels.update(pred_label)
        unique_labels = sorted(all_unique_labels)
    else:
        unique_labels = sorted(set(y_true))

    per_class_metrics = {}
    for label in unique_labels:
        if is_multi_label:
            # Multi-label: check if label is present in true/pred sets
            true_positives = sum(
                1
                for true, pred in zip(y_true, y_pred)
                if isinstance(true, set)
                and isinstance(pred, set)
                and label in true
                and label in pred
            )
            false_positives = sum(
                1
                for true, pred in zip(y_true, y_pred)
                if isinstance(true, set)
                and isinstance(pred, set)
                and label not in true
                and label in pred
            )
            false_negatives = sum(
                1
                for true, pred in zip(y_true, y_pred)
                if isinstance(true, set)
                and isinstance(pred, set)
                and label in true
                and label not in pred
            )
            support = sum(
                1 for true in y_true if isinstance(true, set) and label in true
            )
        else:
            # Multi-class: standard per-class metrics
            true_positives = sum(
                1
                for true, pred in zip(y_true, y_pred)
                if true == label and pred == label
            )
            false_positives = sum(
                1
                for true, pred in zip(y_true, y_pred)
                if true != label and pred == label
            )
            false_negatives = sum(
                1
                for true, pred in zip(y_true, y_pred)
                if true == label and pred != label
            )
            support = sum(1 for true in y_true if true == label)

        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        per_class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    # Compile results
    evaluation_results = {
        "summary": {
            "task_type": "multi-label" if is_multi_label else "multi-class",
            "total_texts": len(y_true),
            "coding_phase_agreement_rate": coding_agreement_rate,
            "discussion_phase_agreement_rate": discussion_agreement_rate,
            "overall_agreement_rate": overall_agreement_rate,
            "classification_accuracy": accuracy,
            "hamming_loss": hamming_loss,
            "hamming_score": hamming_score,
        },
        "per_class_metrics": per_class_metrics,
        "detailed_results": {
            "coding_phase": coding_phase_results,
            "discussion_phase": discussion_phase_results,
        },
    }

    # Save results if output file specified
    if output_file:
        with open(output_file, "w") as f:
            json.dump(evaluation_results, f, indent=2)
        print(f"Evaluation results saved to {output_file}")

    return evaluation_results


def print_evaluation_summary(results: Dict[str, Any]):
    """Print a formatted summary of evaluation results."""
    summary = results["summary"]
    per_class = results["per_class_metrics"]

    print("\n" + "=" * 70)
    print("SCALE SIMULATION EVALUATION RESULTS")
    print("=" * 70)

    task_type = summary.get("task_type", "multi-class")
    print(f"\nTask Type: {task_type.upper()}")
    print(f"\nTotal Texts Evaluated: {summary['total_texts']}")

    print("\n--- Agreement Rates ---")
    print(
        f"Coding Phase Agreement Rate:     {summary['coding_phase_agreement_rate']:.4f} ({summary['coding_phase_agreement_rate']*100:.2f}%)"
    )
    print(
        f"Discussion Phase Agreement Rate: {summary['discussion_phase_agreement_rate']:.4f} ({summary['discussion_phase_agreement_rate']*100:.2f}%)"
    )
    print(
        f"Overall Agreement Rate:          {summary['overall_agreement_rate']:.4f} ({summary['overall_agreement_rate']*100:.2f}%)"
    )

    print("\n--- Classification Performance ---")
    accuracy_label = (
        "Subset Accuracy (exact match)" if task_type == "multi-label" else "Accuracy"
    )
    print(
        f"{accuracy_label:<35} {summary['classification_accuracy']:.4f} ({summary['classification_accuracy']*100:.2f}%)"
    )
    print(f"Hamming Loss:                    {summary['hamming_loss']:.4f}")
    print(
        f"Hamming Score (1 - Hamming Loss): {summary['hamming_score']:.4f} ({summary['hamming_score']*100:.2f}%)"
    )

    if per_class:
        print("\n--- Per-Class Metrics ---")
        print(
            f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}"
        )
        print("-" * 70)
        for label in sorted(per_class.keys()):
            metrics = per_class[label]
            print(
                f"{label:<10} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} {metrics['f1']:<12.4f} {metrics['support']:<10}"
            )

    print("\n" + "=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SCALE simulation results against ground truth labels"
    )
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to full_simulation_log.json file",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="./data",
        help="Path to data directory (default: ./data)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name (must match folder name in data directory)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save evaluation results JSON file",
    )

    args = parser.parse_args()

    # Evaluate
    results = evaluate_simulation(
        results_file=args.results,
        data_path=args.data_path,
        dataset_name=args.dataset,
        output_file=args.output,
    )

    # Print summary
    print_evaluation_summary(results)


if __name__ == "__main__":
    main()
