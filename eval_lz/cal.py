#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd


BenchmarkName = str
AccuracyValue = Union[float, int, None]

MISSING_CELL = "NA"


ORDERED_METRICS: List[BenchmarkName] = [
    "CV-Bench-2D",
    "CV-Bench-3D",
    "AVG",
    "MathVista_MINI",
    "MathVision_MINI",
    "MathVision",
    "MathVerse_MINI",
    "Dynamath",
    "LogicVista",
    "VisuLogic",
    "AI2D",
    "ScienceQA",
    "AVG",
    "SEEDBench2",
    "MMBench_DEV_EN_V11",
    "RealWorldQA",
    "MMStar",
    "MMMU_VAL",
    "MMMU_DEV",
    "AVG",
    "ChartQA_TEST",
    "OCRBench",
    "CharXiv_reasoning_val",
    "CharXiv_descriptive_val",
    "InfoVQA_TEST",
]

# Map raw dataset names to the desired display names
ALIAS_TO_TARGET: Dict[str, str] = {
    "AI2D_TEST": "AI2D",
    "ScienceQA_TEST": "ScienceQA",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read a JSON file of accuracies, reorder by the specified list, "
        "convert to percentages (2 decimals), and save to results.xlsx beside the JSON."
    )
    parser.add_argument(
        "dir_path",
        type=str,
        help="Directory containing overall_summary.json.",
    )
    return parser.parse_args()


def try_parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        # Convert NaN/Inf to None
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
            if math.isnan(parsed) or math.isinf(parsed):
                return None
            return parsed
        except Exception:
            return None
    return None


def normalize_key(name: str) -> str:
    return ALIAS_TO_TARGET.get(name, name)


def load_accuracy_mapping(json_path: str) -> Dict[BenchmarkName, float]:
    """
    Supports:
    - List[{"dataset": str, "accuracy": number, ...}, ...]
    - Dict[str, number]
    - Dict[str, {"accuracy": number, ...}]
    Returns a mapping of normalized benchmark name -> accuracy (float).
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mapping: Dict[BenchmarkName, float] = {}

    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            raw_name = item.get("dataset") or item.get("name") or item.get("benchmark")
            if not isinstance(raw_name, str):
                continue
            acc = item.get("accuracy") or item.get("acc")
            acc_f = try_parse_float(acc)
            if acc_f is None:
                continue
            mapping[normalize_key(raw_name)] = acc_f
        return mapping

    if isinstance(data, dict):
        # Try dict[str, number] or dict[str, dict{accuracy: number}]
        for raw_name, value in data.items():
            if not isinstance(raw_name, str):
                continue
            acc_f = None
            if isinstance(value, (int, float, str)):
                acc_f = try_parse_float(value)
            elif isinstance(value, dict):
                acc_f = try_parse_float(value.get("accuracy") or value.get("acc"))
            if acc_f is None:
                continue
            mapping[normalize_key(raw_name)] = acc_f
        return mapping

    # Unsupported format
    return {}


def to_percentage_two_decimals(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    # Heuristic: values in [0,1] are fractions; otherwise assume already percent
    scaled = value * 100.0 if 0.0 <= value <= 1.0 else value
    return round(scaled, 2)


def build_ordered_rows(
    mapping: Dict[BenchmarkName, float], ordered_metrics: List[BenchmarkName]
) -> List[Tuple[str, Union[float, str]]]:
    rows: List[Tuple[str, Union[float, str]]] = []
    current_group_values: List[float] = []

    for name in ordered_metrics:
        if name != "AVG":
            val = mapping.get(name)
            percent_val = to_percentage_two_decimals(val) if val is not None else None
            if percent_val is None:
                rows.append((name, MISSING_CELL))
            else:
                rows.append((name, percent_val))
                current_group_values.append(percent_val)
        else:
            # Compute average over current group if any
            if current_group_values:
                avg_val = round(sum(current_group_values) / len(current_group_values), 2)
            else:
                avg_val = MISSING_CELL
            rows.append(("AVG", avg_val))
            current_group_values = []

    return rows


def save_to_excel(rows: List[Tuple[str, Optional[float]]], dest_xlsx: str) -> None:
    # Write as wide-format: one row, each dataset/metric is a column
    cols = [name for name, _ in rows]
    vals = [val for _, val in rows]
    df = pd.DataFrame([vals], columns=cols)
    # Ensure directory exists
    os.makedirs(os.path.dirname(dest_xlsx), exist_ok=True)
    with pd.ExcelWriter(dest_xlsx) as writer:
        df.to_excel(writer, index=False, sheet_name="results")


def main() -> None:
    args = parse_args()
    dir_path = os.path.abspath(args.dir_path)
    if not os.path.isdir(dir_path):
        raise NotADirectoryError(f"Directory not found: {dir_path}")
    json_path = os.path.join(dir_path, "overall_summary.json")
    if not os.path.isfile(json_path):
        print("尚未评测")
        return

    mapping = load_accuracy_mapping(json_path)
    rows = build_ordered_rows(mapping, ORDERED_METRICS)

    dest_xlsx = os.path.join(dir_path, "results.xlsx")
    save_to_excel(rows, dest_xlsx)
    print(f"Saved ordered results to: {dest_xlsx}")


if __name__ == "__main__":
    main()


