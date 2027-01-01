"""Train and compare STL-10 Uniform, whole-image Adaptive, and Sample-Adaptive."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision import transforms
from torchvision.datasets import STL10

import image_adaptive_layer4 as routing
import sample_adaptive_corruption as shared


RESULTS_DIR = shared.BASELINE_DIR / "project" / "layer3_layer4_comparison"
LAYER2_RESULTS_DIR = shared.BASELINE_DIR / "project" / "layer2_layer3_layer4_comparison"
LAYER3_REFERENCE = RESULTS_DIR / "run-20261209-080422-401242"
METHODS = {"E1": "Uniform", routing.METHOD: "Whole-image Adaptive", "E4": "Sample-Adaptive"}
REFERENCE_GROUPS = routing.LAYER4_REFERENCE / "E1" / "stl10c_groups.csv"


def archive_layer3_results(run_dir):
    archive = run_dir / "layer3_reference"
    archive.mkdir(exist_ok=True)
    for filename in ("run_config.json", "comparison.csv", "comparison_by_corruption.csv", "comparison_by_severity.csv",
                     "comparison_by_corruption_and_severity.csv"):
        target = archive / filename
        if not target.is_file():
            pending = shared.temporary_path(target)
            pending.write_bytes((LAYER3_REFERENCE / filename).read_bytes())
            pending.replace(target)
    return archive


def write_layer_comparison(run_dir, summaries, archive):
    layer3 = pd.read_csv(archive / "comparison.csv").set_index("experiment")
    layer2 = pd.DataFrame(summaries).set_index("experiment")
    assert layer3.index.is_unique and set(layer3.index) == set(layer2.index) == set(METHODS)
    layer3 = layer3.reindex(layer2.index)
    comparison = pd.DataFrame({
        "layer3_best_epoch": layer3.best_epoch,
        "layer2_best_epoch": layer2.best_epoch,
    })
    for column, label in (("clean_accuracy", "test_accuracy"), ("clean_macro_f1", "test_macro_f1"),
                          ("mCA", "mCA"), ("mCF1", "mF1")):
        comparison[f"layer3_{label}_pct"] = 100 * layer3[column]
        comparison[f"layer2_{label}_pct"] = 100 * layer2[column]
        comparison[f"delta_{label}_pp"] = 100 * (layer2[column] - layer3[column])
    shared.save_csv(comparison.reset_index(), run_dir / "comparison_vs_layer3.csv")


def write_group_comparison(run_dir, groups, *, reference_method="E1"):
    keys = ["corruption_name", "severity"]
    reference = groups[reference_method].set_index(keys).sort_index()
    assert reference.index.is_unique and len(reference) == 75
    table = reference[["n_images"]].copy()
    for metric in ("accuracy", "macro_f1"):
        for method, scores in groups.items():
            indexed = scores.set_index(keys).sort_index()
            assert indexed.index.equals(reference.index) and indexed.n_images.equals(reference.n_images)
            table[f"{method}_{metric}_pct"] = 100 * indexed[metric]
    for method in groups:
        if method != reference_method:
            table[f"{method}_accuracy_vs_{reference_method}_pp"] = (
                table[f"{method}_accuracy_pct"] - table[f"{reference_method}_accuracy_pct"]
            )
    shared.save_csv(table.reset_index(), run_dir / "comparison_by_corruption_and_severity.csv")


def run(run_dir, *, train_layer2=False):
    layer_options = dict(train_layer3=True, train_layer2=train_layer2)
    layers = [prefix.rstrip(".") for prefix in shared.trainable_prefixes(**layer_options)]
    print(f"Run {run_dir} | {shared.device} | {', '.join(layers)} | {', '.join(METHODS.values())}", flush=True)
    archive = archive_layer3_results(run_dir) if train_layer2 else None
    reference_groups = REFERENCE_GROUPS if archive is None else archive / "comparison_by_corruption_and_severity.csv"
    if archive is not None:
        print(f"Saved layer3 reference tables: {archive}", flush=True)
    source = STL10(root=str(shared.DATA_DIR), split="train", download=False)
    test = STL10(root=str(shared.DATA_DIR), split="test", download=False)
    train_ids, val_ids = train_test_split(np.arange(len(source)), test_size=0.2, random_state=shared.TRAIN_SEED,
                                         stratify=source.labels)
    assert (len(train_ids), len(val_ids), len(test)) == (4000, 1000, 8000)
    train_images, train_labels = source.data[train_ids], source.labels[train_ids]
    val_images, val_labels = source.data[val_ids], source.labels[val_ids]
    mean, std = shared.calc_mean_std(train_images)
    eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean.tolist(), std.tolist())])
    clean_datasets = {
        "train": shared.STL10Dataset(train_images, train_labels, eval_transform),
        "validation": shared.STL10Dataset(val_images, val_labels, eval_transform),
        "test": shared.STL10Dataset(test.data, test.labels, eval_transform),
    }
    val_loader = shared.evaluation_loader(clean_datasets["validation"])
    data = (train_images, train_labels, train_ids, eval_transform, val_loader)
    adaptive_data = (train_images, train_labels, train_ids, val_ids, val_labels, eval_transform, val_loader)
    masks = shared.reference_masks(len(train_images))
    digest, initial_weights = shared.preflight(train_images, train_labels, eval_transform, masks[0], **layer_options)
    configuration = {
        "methods": METHODS,
        "trainable_layers": layers,
        "trainable_parameters": sum(weight.numel() for weight in initial_weights.values()),
        "batchnorm_running_stats": "frozen",
        "frozen_parameters_and_buffers_sha256": digest,
        "seed": shared.TRAIN_SEED,
        "epochs": shared.EPOCHS,
        "training_images": len(train_ids),
        "clean_validation_images": len(val_ids),
        "clean_test_images": len(test),
        "train_split_sha256": hashlib.sha256(train_ids.tobytes()).hexdigest(),
        "validation_split_sha256": hashlib.sha256(val_ids.tobytes()).hexdigest(),
        "stl10c_test": str(shared.DATA_DIR / "stl10_c"),
        "stl10c_test_reference_groups": str(reference_groups),
        "routing_validation": str(routing.VAL_C_DIR),
    }
    if archive is not None:
        configuration["layer3_source_run"] = str(LAYER3_REFERENCE)
        configuration["layer3_results_snapshot"] = str(archive)
    shared.save_json(configuration, run_dir / "run_config.json")

    models, summaries = {}, {}
    for method in METHODS:
        print(f"Training {method} | {METHODS[method]}", flush=True)
        if method == routing.METHOD:
            reference_config = json.loads((run_dir / "E1" / "config.json").read_bytes())
            model, summary = routing.train(run_dir, adaptive_data, reference_config, **layer_options)
        else:
            model, summary = shared.train_experiment(
                method, shared.LAYER4_EXPERIMENTS[method], run_dir, data, masks, digest, initial_weights,
                **layer_options,
            )
        models[method], summaries[method] = model.cpu(), summary
        print(f"Training complete {method} | best clean validation {summary['best_validation_accuracy']:.3%} "
              f"at epoch {summary['best_epoch']}", flush=True)

    print("Evaluating all three best checkpoints on clean STL-10 and STL-10-C", flush=True)
    for model in models.values():
        model.to(shared.device)
        assert shared.frozen_digest(model) == digest
    groups = shared.evaluate_experiments(
        run_dir, models, summaries, clean_datasets, eval_transform, pd.read_csv(reference_groups), **layer_options,
    )
    shared.write_comparison(run_dir, list(summaries.values()), groups)
    write_group_comparison(run_dir, groups)
    if archive is not None:
        write_layer_comparison(run_dir, list(summaries.values()), archive)
    print(f"Finished {run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("run-%Y%m%d-%H%M%S-%f"),
                        help="New run name or existing run to resume")
    parser.add_argument("--train-layer2", action="store_true", help="Also train layer2 and compare with the layer3 run")
    args = parser.parse_args()
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be one directory name")
    results_dir = LAYER2_RESULTS_DIR if args.train_layer2 else RESULTS_DIR
    run_dir = results_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir / ".run.lock"), timeout=0):
        run(run_dir, train_layer2=args.train_layer2)


if __name__ == "__main__":
    main()
