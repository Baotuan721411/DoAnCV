"""Train the flip-only STL-10 baseline with a partial or full ResNet-18 fine-tune."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

from filelock import FileLock
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torchvision import transforms
from torchvision.datasets import STL10

from compare_layer3_layer4 import LAYER3_REFERENCE, METHODS, write_group_comparison
from image_adaptive_layer4 import train_epoch
import sample_adaptive_corruption as shared


METHOD = "Clean"
RESULTS_DIR = shared.BASELINE_DIR / "project" / "clean_baseline_layer3"
FULL_RESULTS_DIR = shared.BASELINE_DIR / "project" / "clean_baseline_full_resnet"
FC_ONLY_REFERENCE = shared.E1_DIR.parent / "clean_baseline"


def train(run_dir, train_dataset, val_dataset, train_ids, val_ids, normalization, *, train_all=False):
    directory = run_dir / METHOD
    directory.mkdir(exist_ok=True)
    loader = shared.create_train_loader(train_dataset)
    validation = shared.evaluation_loader(val_dataset)
    model = shared.create_frozen_resnet18(train_layer3=True)
    if train_all:
        model.requires_grad_(True)
        prefixes = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.", "layer4.", "fc.")
    else:
        prefixes = shared.trainable_prefixes(train_layer3=True)
    optimizer, scheduler = shared.create_sgd_schedule(model)
    criterion = nn.CrossEntropyLoss()
    trainable = shared.trainable_parameters(model)
    assert set(trainable) == {name for name, _ in model.named_parameters() if name.startswith(prefixes)}
    initial = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    digest = shared.frozen_digest(model)
    config = {
        "method": METHOD, "seed": shared.TRAIN_SEED, "epochs": shared.EPOCHS, "batch_size": shared.BATCH_SIZE,
        "training_samples": len(train_dataset), "optimizer_steps_per_epoch": len(loader), "num_workers": 0,
        "horizontal_flip_probability": 0.5, "corruption_probability": 0.0,
        "optimizer": "SGD", "learning_rate": optimizer.param_groups[0]["lr"],
        "weight_decay": optimizer.param_groups[0]["weight_decay"], "momentum": optimizer.param_groups[0]["momentum"],
        "scheduler": type(scheduler).__name__, "scheduler_t_max": scheduler.T_max,
        "train_layer3": True, "train_layer4": True, "batchnorm_running_stats": "frozen",
        "trainable_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "frozen_backbone_sha256": digest, "device": str(shared.device),
        "train_split_sha256": hashlib.sha256(train_ids.tobytes()).hexdigest(),
        "validation_split_sha256": hashlib.sha256(val_ids.tobytes()).hexdigest(),
        "normalization_mean": normalization.mean, "normalization_std": normalization.std,
    }
    if train_all:
        config.update(train_all=True, train_layer2=True, trainable_layers=[prefix.rstrip(".") for prefix in prefixes])
        assert config["trainable_parameters"] == sum(parameter.numel() for parameter in model.parameters()) == 11_181_642
    else:
        assert config["trainable_parameters"] == 10_498_570
        for method in METHODS:
            reference = json.loads((LAYER3_REFERENCE / method / "config.json").read_bytes())
            for key in (config.keys() & reference.keys()) - {"method", "corruption_probability"}:
                assert config[key] == reference[key], (method, key)
        archived_run = json.loads((LAYER3_REFERENCE / "run_config.json").read_bytes())
        assert config["validation_split_sha256"] == archived_run["validation_split_sha256"]
    configuration_path = directory / "config.json"
    if configuration_path.is_file():
        assert json.loads(configuration_path.read_bytes()) == config
    else:
        shared.save_json(config, configuration_path)
    print(f"Clean baseline with horizontal flip | {config['trainable_parameters']:,} trainable parameters", flush=True)

    latest_path, best_path = directory / "latest.pth", directory / "best.pth"
    first_epoch, best_epoch, best_acc = 1, 0, -1.0
    history = []
    shared.reset_train_seed(loader)
    if latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        assert state["config"] == config
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        shared.restore_rng(state["rng_states"], loader)
        history = state["history"]
        first_epoch, best_epoch = state["epoch"] + 1, state["best_epoch"]
        best_acc = state["best_validation_accuracy"]
        if state["epoch"] == best_epoch:
            shared.save_checkpoint(state, best_path)
        assert best_path.is_file()
        shared.save_csv(history, directory / "history.csv")
        print(f"Resuming Clean from epoch {first_epoch - 1}", flush=True)

    for epoch in range(first_epoch, shared.EPOCHS + 1):
        start = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_epoch(model, loader, optimizer, criterion)
        if train_all and epoch == first_epoch:
            assert all(parameter.grad is not None for parameter in model.parameters())
        train_seconds = time.perf_counter() - start
        val_loss, val_acc, val_f1 = shared.evaluate(model, validation, criterion, shared.device)
        scheduler.step()
        improved = val_acc > best_acc
        if improved:
            best_epoch, best_acc = epoch, val_acc
        history.append({
            "epoch": epoch, "training_loss": train_loss, "training_accuracy": train_acc,
            "validation_loss": val_loss, "validation_accuracy": val_acc, "validation_macro_f1": float(val_f1),
            "learning_rate": learning_rate, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
            "train_seconds": train_seconds, "epoch_seconds": time.perf_counter() - start,
        })
        state = {
            "epoch": epoch, "config": config, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "rng_states": shared.rng_state(loader), "history": history,
        }
        shared.save_checkpoint(state, latest_path)
        if improved:
            shared.save_checkpoint(state, best_path)
        shared.save_csv(history, directory / "history.csv")
        print(f"Clean epoch {epoch:02d}/{shared.EPOCHS} | train/val loss {train_loss:.4f}/{val_loss:.4f} | val {val_acc:.3%} | "
              f"best {best_acc:.3%} (epoch {best_epoch}) | {history[-1]['epoch_seconds']:.1f}s", flush=True)

    assert len(history) == shared.EPOCHS and shared.frozen_digest(model) == digest
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    assert best["epoch"] == best_epoch
    model.load_state_dict(best["model_state_dict"])
    assert shared.frozen_digest(model) == digest
    for prefix in prefixes:
        assert any(not torch.equal(initial[name], parameter.detach().cpu())
                   for name, parameter in trainable.items() if name.startswith(prefix))
    summary = {
        "experiment": METHOD, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
        "best_checkpoint": str(best_path), "epoch_seconds_total": sum(row["epoch_seconds"] for row in history),
    }
    shared.save_json(summary, directory / "training_summary.json")
    layers = ", ".join(prefix.rstrip(".") for prefix in prefixes)
    print(f"Verified weight updates in {layers} and fixed BatchNorm running statistics.", flush=True)
    return model.eval(), summary


def compare(run_dir, model, summary, clean_datasets, eval_transform):
    archive = pd.read_csv(LAYER3_REFERENCE / "comparison.csv").set_index("experiment")
    assert archive.index.is_unique and set(archive.index) == set(METHODS)
    archived_groups = {method: pd.read_csv(LAYER3_REFERENCE / method / "stl10c_groups.csv") for method in METHODS}
    for method, frame in archived_groups.items():
        assert len(frame) == 75 and frame.n_images.eq(8000).all()
        assert np.isclose(frame.accuracy.mean(), archive.loc[method, "mCA"])
        assert np.isclose(frame.macro_f1.mean(), archive.loc[method, "mCF1"])
    scores = shared.evaluate_experiments(
        run_dir, {METHOD: model}, {METHOD: summary}, clean_datasets, eval_transform, archived_groups["E1"],
        train_layer3=True,
    )
    groups = {**scores, **archived_groups}
    summaries = [summary, *archive.loc[list(METHODS)].reset_index().to_dict("records")]
    shared.write_comparison(run_dir, summaries, groups, reference_method=METHOD)
    write_group_comparison(run_dir, groups, reference_method=METHOD)

    old = pd.read_csv(FC_ONLY_REFERENCE / "summary.csv").iloc[0].to_dict()
    old_validation = pd.read_csv(FC_ONLY_REFERENCE / "clean_metrics.csv").set_index("split").loc["validation"]
    columns = ("best_epoch", "best_validation_accuracy", "clean_accuracy", "clean_macro_f1", "mCA", "mCF1", "best_checkpoint")
    old["best_validation_accuracy"] = old_validation.accuracy
    shared.save_csv([
        {"trainable_layers": layers, **{key: row[key] for key in columns}}
        for layers, row in (("FC", old), ("layer3, layer4, FC", summary))
    ], run_dir / "clean_baseline_by_layers.csv")


def plot_losses(history_path, figure_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    history = pd.read_csv(history_path)
    assert list(history.epoch) == list(range(1, shared.EPOCHS + 1))
    assert np.isfinite(history[["training_loss", "validation_loss"]]).all().all()
    minimum = history.loc[history.validation_loss.idxmin()]
    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(history.epoch, history.training_loss, color="#1d4ed8", linewidth=2.2, label="Train loss")
    axes.plot(history.epoch, history.validation_loss, color="#c2410c", linewidth=2.2, label="Validation loss")
    axes.scatter(minimum.epoch, minimum.validation_loss, color="#c2410c", edgecolor="white", s=60, zorder=3,
                 label=f"Minimum validation loss: {minimum.validation_loss:.4f} (epoch {int(minimum.epoch)})")
    axes.set(title="STL-10 baseline with all ResNet-18 weights trainable", xlabel="Epoch", ylabel="Cross-entropy loss",
             xlim=(1, shared.EPOCHS), ylim=(0, None))
    axes.set_xticks([1, 10, 20, 30, 40, shared.EPOCHS])
    axes.grid(axis="y", alpha=0.25)
    axes.legend(frameon=False, loc="upper right")
    pending = shared.temporary_path(figure_path)
    figure.savefig(pending, format="png", dpi=180)
    pending.replace(figure_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("run-%Y%m%d-%H%M%S-%f"),
                        help="New run name or existing run to resume")
    parser.add_argument("--train-all", action="store_true", help="Train all ResNet-18 parameters and plot the loss curves")
    args = parser.parse_args()
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be one directory name")
    run_dir = (FULL_RESULTS_DIR if args.train_all else RESULTS_DIR) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir / ".run.lock"), timeout=0):
        layers = "all ResNet-18 parameters" if args.train_all else "layer3, layer4, FC"
        print(f"Run {run_dir} | {shared.device} | Clean | {layers}", flush=True)
        source = STL10(root=str(shared.DATA_DIR), split="train", download=False)
        test = None if args.train_all else STL10(root=str(shared.DATA_DIR), split="test", download=False)
        if test is not None:
            assert len(test) == 8000
        train_ids, val_ids = train_test_split(np.arange(len(source)), test_size=0.2, random_state=shared.TRAIN_SEED,
                                             stratify=source.labels)
        assert (len(train_ids), len(val_ids)) == (4000, 1000)
        train_images, train_labels = source.data[train_ids], source.labels[train_ids]
        mean, std = shared.calc_mean_std(train_images)
        normalization = transforms.Normalize(mean.tolist(), std.tolist())
        eval_transform = transforms.Compose([transforms.ToTensor(), normalization])
        train_transform = transforms.Compose([transforms.RandomHorizontalFlip(p=0.5), *eval_transform.transforms])
        training = shared.STL10Dataset(train_images, train_labels, train_transform)
        validation = shared.STL10Dataset(source.data[val_ids], source.labels[val_ids], eval_transform)
        model, summary = train(run_dir, training, validation, train_ids, val_ids, normalization, train_all=args.train_all)
        if args.train_all:
            plot_losses(run_dir / METHOD / "history.csv", run_dir / "loss_curves.png")
        else:
            clean = {
                "train": shared.STL10Dataset(train_images, train_labels, eval_transform),
                "validation": validation,
                "test": shared.STL10Dataset(test.data, test.labels, eval_transform),
            }
            shared.save_json({
                "layer3_comparison": str(LAYER3_REFERENCE / "comparison.csv"),
                "layer3_groups": str(LAYER3_REFERENCE),
                "clean_fc_only": str(FC_ONLY_REFERENCE / "summary.csv"),
            }, run_dir / "comparison_sources.json")
            compare(run_dir, model, summary, clean, eval_transform)
        print(f"Finished {run_dir}", flush=True)


if __name__ == "__main__":
    main()
