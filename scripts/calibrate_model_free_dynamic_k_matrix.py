#!/usr/bin/env python3
"""Generate auditable training-free controller calibration for every ratio.

Inputs may be dynamic-case directories or complete capacity-matrix roots.
Fixed-K profiles are ignored.  Remaining profiles are grouped by their actual
rounded cache ratio, then the existing request-leave-one-out empirical-Bayes
calibrator emits one JSON/TOML pair per capacity.  The directory layout is
consumed directly by ``run_model_free_dynamic_k_capacity_matrix.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Iterable


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.calibrate_model_free_dynamic_k import (
    MODEL_TYPES,
    _parse_candidates,
    _profile_paths,
    _toml,
    calibrate,
)


NUM_EXPERTS = {"qwen": 128, "deepseek": 64}


def _is_dynamic_profile(profile: dict, model_family: str) -> bool:
    measurement = profile.get("verify_cost_measurement", {})
    case = measurement.get("case", {})
    optimized_config = str(case.get("optimized_config", ""))
    if not bool(case.get("acceptance_predictor_enabled", False)):
        return False
    if model_family == "deepseek":
        return "deepseek" in optimized_config
    return "deepseek" not in optimized_config


def _group_profiles(
    inputs: Iterable[Path],
    *,
    model_family: str,
) -> dict[float, list[Path]]:
    grouped: dict[float, list[Path]] = {}
    for path in _profile_paths(inputs):
        profile = json.loads(path.read_text(encoding="utf-8"))
        if not _is_dynamic_profile(profile, model_family):
            continue
        protocol = profile.get("verify_cost_measurement", {}).get(
            "protocol", {}
        )
        if "cache_ratio" not in protocol:
            continue
        ratio = round(float(protocol["cache_ratio"]), 8)
        grouped.setdefault(ratio, []).append(path)
    if not grouped:
        raise ValueError(
            f"no dynamic {model_family} profile JSON files found"
        )
    return grouped


def _identity(model_family: str, ratio: float) -> dict[str, object]:
    experts = NUM_EXPERTS[model_family]
    slots = int(round(float(ratio) * experts))
    rounded_ratio = slots / float(experts)
    label = f"slots_{slots:03d}_ratio_{rounded_ratio:.6f}".replace(".", "p")
    return {
        "slots": slots,
        "cache_ratio": rounded_ratio,
        "label": label,
    }


def calibrate_matrix(
    inputs: Iterable[Path],
    *,
    model_family: str,
    output_root: Path,
    prior_weight_candidates: Iterable[float],
) -> dict:
    groups = _group_profiles(inputs, model_family=model_family)
    cells = []
    for ratio, paths in sorted(groups.items()):
        identity = _identity(model_family, ratio)
        cell_root = (
            output_root / model_family / str(identity["label"])
        )
        report = calibrate(
            paths,
            model_family=model_family,
            prior_weight_candidates=prior_weight_candidates,
        )
        json_path = cell_root / "controller_calibration.json"
        toml_path = cell_root / "controller_calibration.toml"
        cell_root.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        toml_path.write_text(
            _toml(
                report,
                f"{model_family}_{identity['label']}_calibrated",
            ),
            encoding="utf-8",
        )
        cells.append(
            {
                **identity,
                "request_count": report["request_count"],
                "observable_trial_count": report[
                    "observable_trial_count"
                ],
                "recommended": report["recommended"],
                "json_path": str(json_path.resolve()),
                "toml_path": str(toml_path.resolve()),
            }
        )
    manifest = {
        "schema_version": 1,
        "training_free": True,
        "method": "per-cache request_leave_one_out_empirical_bayes",
        "model_family": model_family,
        "model_type": MODEL_TYPES[model_family],
        "cells": cells,
    }
    manifest_path = output_root / f"{model_family}_calibrations.json"
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument(
        "--model-family", required=True, choices=sorted(MODEL_TYPES)
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--prior-weight-candidates",
        default="1,2,4,8,16,32",
        help="comma-separated empirical-Bayes prior weights",
    )
    args = parser.parse_args()
    manifest = calibrate_matrix(
        args.profiles,
        model_family=args.model_family,
        output_root=args.output_root.expanduser().resolve(),
        prior_weight_candidates=_parse_candidates(
            args.prior_weight_candidates
        ),
    )
    print(
        args.output_root.expanduser().resolve()
        / f"{manifest['model_family']}_calibrations.json"
    )


if __name__ == "__main__":
    main()
