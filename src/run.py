"""Rebuild the expert scores, fusion matrix and paper tables from raw PSV files."""

import argparse
import gc
import json
from pathlib import Path
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

from data.physionet2019.completion_brits import BritsCompletion
from data.physionet2019.io import load_patient, read_psv
from eval.seed_summary import write_seed_aggregate
from features.comp_obs_view import build_comp_obs_matrix
from features.signature import build as build_signature
from pipeline.benchmark_train import _oof_lgbm, _stack_tree_and_meta, patient_row_folds
from pipeline.fusion import COMPLETION, NATIVE, SIGNATURE, evaluate
from pipeline.s_primary_matrix import _plot_curves, _plot_utility_bars
from scripts.run_champion_x_main_lgbm import build_row_folds


def select_paths(data_root, hospital, limit):
    paths = sorted((data_root / ("training_set" + hospital)).glob("*.psv"))
    if not paths:
        raise ValueError(f"No PSV files in {data_root / ('training_set' + hospital)}")
    if limit is None:
        return paths
    groups = {False: [], True: []}
    for path in paths:
        if min(map(len, groups.values())) >= limit:
            break
        septic = bool(read_psv(path)["SepsisLabel"].max())
        if len(groups[septic]) < limit:
            groups[septic].append(path)
    if min(map(len, groups.values())) < 5:
        raise ValueError(f"Hospital {hospital} needs at least five patients per class for smoke mode.")
    return sorted(groups[False] + groups[True])


def cohort(paths, hospital, imputer, device, work):
    print(f"Building hospital {hospital} features for {len(paths)} stays", flush=True)
    records = [load_patient(path, hospital) for path in paths]
    meta = _stack_tree_and_meta(records)
    rows = len(meta["labels"])
    views = {
        NATIVE: meta.pop("X_tree"),
        COMPLETION: np.lib.format.open_memmap(work / f"{hospital}_completion.npy", mode="w+",
                                              dtype=np.float32, shape=(rows, 233)),
    }
    signature_stores = {
        "MAP": np.lib.format.open_memmap(work / f"{hospital}_signature_map.npy", mode="w+",
                                        dtype=np.float32, shape=(rows, 276)),
        "SaO2/FiO2": np.lib.format.open_memmap(work / f"{hospital}_signature_oxygenation.npy",
                                            mode="w+", dtype=np.float32, shape=(rows, 276)),
    }
    comp_coverage = np.empty(rows, dtype=np.float64)
    offset = 0
    for idx, rec in enumerate(records):
        take = slice(offset, offset + rec.n_hours)
        completed, disagreement = imputer.complete_with_disagree(rec, device=device)
        views[COMPLETION][take] = build_comp_obs_matrix(rec, completed, disagree=disagreement)
        comp_coverage[take] = np.asarray(rec.mask, dtype=np.float64).mean(axis=1)
        frame = read_psv(paths[idx])
        for third, store in signature_stores.items():
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                store[take] = build_signature(frame, ("SOFA", "BUN/CR", third))
        offset = take.stop
        if (idx + 1) % 1000 == 0:
            print(f"  {hospital}: {idx + 1}/{len(paths)}", flush=True)
    meta["coverage"] = {
        NATIVE: np.isfinite(views[NATIVE]).mean(axis=1),
        COMPLETION: comp_coverage,
        SIGNATURE: np.ones(rows),
    }
    views[SIGNATURE] = signature_stores
    return meta, views


def expert_scores(a, b, a_views, b_views, seed, config, threads):
    a_scores, b_scores = {}, {}
    folds = patient_row_folds(a["patient_id"], a["labels"], n_splits=5, seed=seed)
    ids = np.array([int(pid[1:]) for pid in a["patient_id"]])
    signature_folds, _ = build_row_folds(ids, a["labels"], n_splits=5, seed=seed)
    third_channel = "MAP" if seed == 3 else "SaO2/FiO2"
    for name in (SIGNATURE, NATIVE, COMPLETION):
        print(f"Training seed {seed}, expert {name}", flush=True)
        train, test = a_views[name], b_views[name]
        selected_folds = folds
        if name == SIGNATURE:
            train, test = train[third_channel], test[third_channel]
            selected_folds = signature_folds
        a_scores[name], model = _oof_lgbm(
            train, a["delta_u"].astype(np.float32) if name == SIGNATURE else a["delta_u"],
            selected_folds, config_name=config, nthread=threads, n_splits=5,
        )
        b_scores[name] = model.predict(test)
    return a_scores, b_scores


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(3, 11, 17), default=[3, 11, 17])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Use a small, balanced subset of real stays.")
    parser.add_argument("--run-name", help="Name of a new directory under runs/.")
    args = parser.parse_args()
    name = args.run_name or ("smoke" if args.smoke else "paper")
    if Path(name).name != name or name in {".", "..", ""}:
        parser.error("--run-name must be a single directory name")
    if args.threads < 1:
        parser.error("--threads must be positive")
    root = Path(__file__).resolve().parents[1] / "runs" / name
    root.mkdir(parents=True, exist_ok=False)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    args.data_root = args.data_root.resolve()
    paths_a = select_paths(args.data_root, "A", 12 if args.smoke else None)
    paths_b = select_paths(args.data_root, "B", 12 if args.smoke else None)
    if not args.smoke and (len(paths_a), len(paths_b)) != (20336, 20000):
        parser.error("Full experiments require 20,336 hospital-A and 20,000 hospital-B stays.")
    imputer = BritsCompletion(epochs=1 if args.smoke else 8, device=args.device)
    imputer.fit([load_patient(path, "A") for path in paths_a])
    imputer.save(root / "brits.pt")
    config = "cv100" if args.smoke else "submission1000"
    a, a_views = cohort(paths_a, "A", imputer, args.device, root)
    b, b_views = cohort(paths_b, "B", imputer, args.device, root)
    del imputer
    seed_dirs = {}
    for seed in dict.fromkeys(args.seeds):
        out = root / f"seed{seed}"
        out.mkdir()
        a_scores, b_scores = expert_scores(a, b, a_views, b_views, seed, config, args.threads)
        matrix, experts, curves = evaluate(a, b, a_scores, b_scores)
        write_json(out / "s_primary_eval_matrix.json", matrix)
        write_json(out / "results.json", experts)
        _plot_curves(curves, b["labels"], out)
        _plot_utility_bars(matrix["cells"], out)
        seed_dirs[seed] = out
        del a_scores, b_scores, curves
        gc.collect()
    write_seed_aggregate(output_dir=root / "aggregate", seed_dirs=seed_dirs)
    print(f"Results saved under {root}", flush=True)


if __name__ == "__main__":
    main()

