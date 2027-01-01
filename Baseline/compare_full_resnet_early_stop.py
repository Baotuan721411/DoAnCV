"""Compare the four STL-10 methods with full fine-tuning and early stopping."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time

from filelock import FileLock
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torchvision import transforms
from torchvision.datasets import STL10

from compare_layer3_layer4 import REFERENCE_GROUPS, write_group_comparison
import image_adaptive_layer4 as routing
import sample_adaptive_corruption as shared


RESULTS_DIR = shared.BASELINE_DIR / "project" / "full_resnet_early_stop"
WARMUP_EPOCHS = 5
PATIENCE = 10
METHODS = {"Clean": "clean", "E1": "single", "Adaptive": "routed", "E4": "adaptive"}
ADAPTIVE_METHODS = ("Adaptive", "E4")
DEFAULT_ADAPTIVE_PARAMETERS = {
    "adaptive_mix": routing.ADAPTIVE_MIX,
    "ema_alpha": routing.EMA_ALPHA,
    "temperature": routing.ROUTING_TEMPERATURE,
    "update_interval": 1,
}


class RoutedDataset(shared.TrainingDataset):
    def set_probabilities(self, probabilities):
        weights = np.asarray([probabilities[pair] for pair in routing.PAIRS], dtype=float)
        assert np.isclose(weights.sum(), 1.0) and np.all(weights > 0)
        self.weights = weights / weights.sum()

    def choose_corruption(self):
        # Match the Python RNG draws of E1/E4 so the clean/corrupt mask stays paired.
        super().choose_corruption()
        index = int(np.random.choice(len(routing.PAIRS), p=self.weights))
        name, severity = routing.PAIRS[index]
        return routing.CORRUPTIONS[name], severity


def refresh_routing(model, loaders, smoothed_losses, epoch, *, adaptive_mix=routing.ADAPTIVE_MIX,
                    ema_alpha=routing.EMA_ALPHA, temperature=routing.ROUTING_TEMPERATURE):
    start = time.perf_counter()
    losses = {}
    model.eval()
    with torch.inference_mode():
        for pair, loader in loaders.items():
            total = torch.zeros((), dtype=torch.float64, device=shared.device)
            for inputs, labels in loader:
                logits = model(inputs.to(shared.device))
                total += nn.functional.cross_entropy(logits, labels.to(shared.device), reduction="sum")
            loss = total.item() / len(loader.dataset)
            losses[pair] = loss
            smoothed_losses[pair] = (1 - ema_alpha) * smoothed_losses.get(pair, loss) + ema_alpha * loss
    probabilities = routing.make_routing_probs(smoothed_losses, adaptive_mix=adaptive_mix, temperature=temperature)
    rows = [{"epoch": epoch, "corruption": name, "severity": severity, "validation_loss": losses[name, severity],
             "smoothed_validation_loss": smoothed_losses[name, severity],
             "next_probability_given_corruption": probabilities[name, severity]}
            for name, severity in routing.PAIRS]
    seconds = time.perf_counter() - start
    print(f"Adaptive routing updated after epoch {epoch} | 30,000 Val-C images | {seconds:.1f}s", flush=True)
    return probabilities, rows, seconds


def save_warmup(run_dir, latest_path, best_path):
    for source, name in ((best_path, "warmup_best.pth"), (latest_path, "warmup_last.pth")):
        path = run_dir / name
        pending = shared.temporary_path(path)
        shutil.copyfile(source, pending)
        pending.replace(path)


def train_method(method, run_dir, clean, val_ids, eval_transform, masks, run_config, *,
                 e4_parameters=None, adaptive_parameters=None, warmup_dir=None, warmup_only=False):
    if warmup_only and method != "E1":
        raise ValueError("Uniform supplies the shared warm-up")
    if adaptive_parameters is not None and method != "Adaptive":
        raise ValueError("Routing parameters require the whole-image Adaptive policy")
    final_epoch = WARMUP_EPOCHS if warmup_only else shared.EPOCHS
    warmup_dir = run_dir if warmup_dir is None else warmup_dir
    directory = run_dir / method
    directory.mkdir(exist_ok=True)
    latest_path, best_path = directory / "latest.pth", directory / "best.pth"
    config = {**run_config, "experiment": method, "policy": METHODS[method],
              "corruption_probability": 0.0 if method == "Clean" else shared.P_CORRUPTION}
    routing_parameters = DEFAULT_ADAPTIVE_PARAMETERS if adaptive_parameters is None else adaptive_parameters
    routing_interval = routing_parameters["update_interval"]
    routing_options = {key: routing_parameters[key] for key in ("adaptive_mix", "ema_alpha", "temperature")}
    if method == "Adaptive":
        config.update(routing_val_c_images=30_000, routing_ema_alpha=routing_options["ema_alpha"],
                      routing_uniform_mix=1 - routing_options["adaptive_mix"],
                      routing_temperature=routing_options["temperature"])
        if adaptive_parameters is not None:
            config.update(adaptive_parameters=adaptive_parameters, adaptive_update_interval=routing_interval)
    elif method == "E4":
        config["historical_loss_beta"] = shared.BETA
    if warmup_only:
        config["warmup_only"] = True
    dataset_options, history_options = {}, {}
    if e4_parameters is not None:
        if method != "E4":
            raise ValueError("E4 parameters require the Sample-Adaptive policy")
        dataset_options = {key: e4_parameters[key] for key in ("composite_probability", "secondary_area")}
        history_options = {key: e4_parameters[key] for key in ("beta", "min_observations")}
        config.update(e4_parameters=e4_parameters, historical_loss_beta=e4_parameters["beta"],
                      adaptive_update_interval=e4_parameters["update_interval"])
    config_path = directory / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_bytes()) == config
    else:
        shared.save_json(config, config_path)

    images, labels = clean["train"].images, clean["train"].labels
    if method == "Clean":
        transform = transforms.Compose([transforms.RandomHorizontalFlip(p=0.5), *eval_transform.transforms])
        dataset = shared.STL10Dataset(images, labels, transform)
    elif method == "Adaptive":
        dataset = RoutedDataset(images, labels, eval_transform)
    else:
        dataset = shared.TrainingDataset(images, labels, eval_transform, **dataset_options)
    loader = shared.create_train_loader(dataset)
    validation = shared.evaluation_loader(clean["validation"])
    model = shared.create_frozen_resnet18(train_layer3=True).requires_grad_(True)
    trainable = shared.trainable_parameters(model)
    initial = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    assert sum(parameter.numel() for parameter in trainable.values()) == run_config["trainable_parameters"]
    frozen_digest = shared.frozen_digest(model)
    optimizer, scheduler = shared.create_sgd_schedule(model)
    criterion, sample_criterion = nn.CrossEntropyLoss(), nn.CrossEntropyLoss(reduction="none")
    record = shared.HistoricalLoss(len(dataset), **history_options)
    warmup_observations = []
    history, frequencies, routing_history = [], [], []
    probabilities, smoothed_losses = {}, {}
    first_epoch, best_epoch, stale_epochs = 1, 0, 0
    best_loss, best_acc = float("inf"), 0.0

    if not latest_path.is_file() and method in ADAPTIVE_METHODS:
        warmup = torch.load(warmup_dir / "warmup_last.pth", map_location="cpu", weights_only=True)
        warmup_best = torch.load(warmup_dir / "warmup_best.pth", map_location="cpu", weights_only=True)
        assert warmup["epoch"] == WARMUP_EPOCHS and warmup["config"]["experiment"] == "E1"
        assert warmup_best["epoch"] == warmup["best_epoch"]
        for checkpoint, path in ((warmup_best, best_path), (warmup, latest_path)):
            if e4_parameters is not None:
                observations = checkpoint.pop("warmup_observations")
                assert len(observations) == checkpoint["epoch"] == len(checkpoint["history"])
                replay = shared.HistoricalLoss(len(dataset), **history_options)
                for row, (sums, counts) in zip(checkpoint["history"], observations):
                    row.update(replay.update(sums.numpy(), counts.numpy()), otsu_recomputed=True)
                checkpoint.update(replay.state_dict())
            shared.save_checkpoint({**checkpoint, "config": config}, path)
        print(f"{method} starts from the shared Uniform checkpoint at epoch {WARMUP_EPOCHS}", flush=True)

    state = None
    if latest_path.is_file():
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        assert state["config"] == config
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        record.load_state_dict(state)
        warmup_observations = state.get("warmup_observations", [])
        history, frequencies, routing_history = state["history"], state["frequencies"], state["routing_history"]
        probabilities, smoothed_losses = state["probabilities"], state["smoothed_losses"]
        first_epoch, best_epoch = state["epoch"] + 1, state["best_epoch"]
        best_loss, best_acc = state["best_validation_loss"], state["best_validation_accuracy"]
        stale_epochs = state["epochs_without_improvement"]
        if state["epoch"] == best_epoch:
            shared.save_checkpoint(state, best_path)
        if method == "E1" and state["epoch"] == WARMUP_EPOCHS and not (run_dir / "warmup_last.pth").exists():
            save_warmup(run_dir, latest_path, best_path)
        assert best_path.is_file()
        shared.save_csv(history, directory / "history.csv")
        if frequencies:
            shared.save_csv(frequencies, directory / "augmentation_frequency.csv")
        if routing_history:
            shared.save_csv(routing_history, directory / "routing_history.csv")
        print(f"{method} continuing from epoch {first_epoch - 1}", flush=True)

    if method == "Adaptive" and first_epoch <= shared.EPOCHS and stale_epochs < PATIENCE:
        val_c = routing.val_c_loaders(model, val_ids, clean["validation"].labels, eval_transform, train_all=True)
    if state is None:
        shared.reset_train_seed(loader)
    else:
        shared.restore_rng(state["rng_states"], loader)
    if method == "Adaptive" and first_epoch == WARMUP_EPOCHS + 1 and not probabilities:
        probabilities, rows, seconds = refresh_routing(model, val_c, smoothed_losses, WARMUP_EPOCHS, **routing_options)
        history[-1].update(routing_updated=True, routing_seconds=seconds)
        routing_history.extend(rows)

    for epoch in range(first_epoch, final_epoch + 1):
        if stale_epochs >= PATIENCE:
            break
        start = time.perf_counter()
        policy = METHODS[method]
        if method == "Clean":
            train_loss, train_acc = routing.train_epoch(model, loader, optimizer, criterion)
            actions = (len(dataset), 0, 0)
            stats = {}
        else:
            dataset.begin_epoch(policy, record.flags)
            if method == "Adaptive":
                dataset.set_probabilities(probabilities)
            train_loss, train_acc, actions, sums, counts = shared.train_epoch(
                model, loader, optimizer, sample_criterion, masks[epoch - 1],
            )
            refresh_flags = e4_parameters is None or (epoch - WARMUP_EPOCHS) % e4_parameters["update_interval"] == 0
            stats = record.update(sums, counts, refresh_flags=refresh_flags)
            if e4_parameters is not None:
                stats["otsu_recomputed"] = refresh_flags
            if warmup_only:
                warmup_observations.append((torch.from_numpy(sums), torch.from_numpy(counts)))
            frequencies.extend({"epoch": epoch, "action": f"A{a}", "corruption": name, "severity": severity,
                                "applications": count}
                               for (a, name, severity), count in sorted(dataset.frequencies.items()))
        if epoch == first_epoch:
            assert all(parameter.grad is not None for parameter in trainable.values())
        clean_count, single_count, composite_count = map(int, actions)
        assert clean_count + single_count + composite_count == len(dataset)
        if method != "E4":
            assert composite_count == 0

        lr = optimizer.param_groups[0]["lr"]
        val_loss, val_acc, val_f1 = shared.evaluate(model, validation, criterion, shared.device)
        scheduler.step()
        assert np.isfinite(val_loss)
        improved = val_loss < best_loss
        if improved:
            best_epoch, best_loss, best_acc, stale_epochs = epoch, val_loss, val_acc, 0
        else:
            stale_epochs += 1

        routing_updated = (method == "Adaptive" and (epoch - WARMUP_EPOCHS) % routing_interval == 0
                           and epoch < shared.EPOCHS and stale_epochs < PATIENCE)
        routing_seconds = 0.0
        if routing_updated:
            probabilities, rows, routing_seconds = refresh_routing(model, val_c, smoothed_losses, epoch, **routing_options)
            routing_history.extend(rows)
        history.append({
            "epoch": epoch, "policy": policy, "train_loss": train_loss, "train_accuracy": train_acc,
            "validation_loss": val_loss, "validation_accuracy": val_acc, "validation_macro_f1": float(val_f1),
            "best_epoch": best_epoch, "best_validation_loss": best_loss, "best_validation_accuracy": best_acc,
            "epochs_without_improvement": stale_epochs, "learning_rate": lr, "clean_count": clean_count,
            "single_count": single_count, "composite_count": composite_count, **stats,
            "routing_updated": routing_updated, "routing_seconds": routing_seconds,
            "epoch_seconds": time.perf_counter() - start,
        })
        state = {
            "epoch": epoch, "config": config, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "rng_states": shared.rng_state(loader), **record.state_dict(), "history": history,
            "frequencies": frequencies, "routing_history": routing_history, "probabilities": probabilities,
            "smoothed_losses": smoothed_losses, "best_epoch": best_epoch, "best_validation_loss": best_loss,
            "best_validation_accuracy": best_acc, "epochs_without_improvement": stale_epochs,
        }
        if warmup_only:
            state["warmup_observations"] = warmup_observations
        shared.save_checkpoint(state, latest_path)
        if improved:
            shared.save_checkpoint(state, best_path)
        if method == "E1" and epoch == WARMUP_EPOCHS:
            save_warmup(run_dir, latest_path, best_path)
        shared.save_csv(history, directory / "history.csv")
        if frequencies:
            shared.save_csv(frequencies, directory / "augmentation_frequency.csv")
        if routing_history:
            shared.save_csv(routing_history, directory / "routing_history.csv")
        print(f"{method} epoch {epoch:02d}/{final_epoch} | val loss {val_loss:.5f} | val ACC {val_acc:.2%} | "
              f"best loss {best_loss:.5f} at {best_epoch} | patience {stale_epochs}/{PATIENCE} | "
              f"{history[-1]['epoch_seconds']:.1f}s", flush=True)

    assert shared.frozen_digest(model) == frozen_digest
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    assert best["epoch"] == best_epoch and shared.frozen_digest(model) == frozen_digest
    assert all(not torch.equal(initial[name], parameter.detach().cpu()) for name, parameter in trainable.items())
    summary = {
        "experiment": method, "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "best_validation_accuracy": best_acc, "epochs_completed": len(history),
        "stopped_early": stale_epochs >= PATIENCE and len(history) < shared.EPOCHS, "best_checkpoint": str(best_path),
        "epoch_seconds_total": sum(row["epoch_seconds"] for row in history),
    }
    shared.save_json(summary, directory / "training_summary.json")
    print(f"{method} finished after {len(history)} epochs | best validation loss {best_loss:.5f} at epoch {best_epoch}",
          flush=True)
    return model.cpu().eval(), summary


def load_experiment_data(*, include_test=True):
    source = STL10(root=str(shared.DATA_DIR), split="train", download=False)
    train_ids, val_ids = train_test_split(np.arange(len(source)), test_size=0.2, random_state=shared.TRAIN_SEED,
                                         stratify=source.labels)
    assert (len(train_ids), len(val_ids)) == (4000, 1000)
    train_images, train_labels = source.data[train_ids], source.labels[train_ids]
    mean, std = shared.calc_mean_std(train_images)
    eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean.tolist(), std.tolist())])
    clean = {
        "train": shared.STL10Dataset(train_images, train_labels, eval_transform),
        "validation": shared.STL10Dataset(source.data[val_ids], source.labels[val_ids], eval_transform),
    }
    if include_test:
        test = STL10(root=str(shared.DATA_DIR), split="test", download=False)
        assert len(test) == 8000
        clean["test"] = shared.STL10Dataset(test.data, test.labels, eval_transform)
    config = {
        "seed": shared.TRAIN_SEED, "max_epochs": shared.EPOCHS, "batch_size": shared.BATCH_SIZE,
        "train_split_sha256": hashlib.sha256(train_ids.tobytes()).hexdigest(),
        "validation_split_sha256": hashlib.sha256(val_ids.tobytes()).hexdigest(),
        "normalization_mean": mean.tolist(), "normalization_std": std.tolist(),
        "horizontal_flip_probability": 0.5, "batchnorm_running_stats": "frozen",
        "trainable_parameters": 11_181_642, "optimizer": "SGD", "learning_rate": 0.001,
        "momentum": 0.0, "weight_decay": 1e-4, "scheduler": "CosineAnnealingLR", "scheduler_t_max": shared.EPOCHS,
        "warmup_epochs": WARMUP_EPOCHS, "adaptive_update_interval": 1, "shared_warmup": ["E1", *ADAPTIVE_METHODS],
        "early_stopping_monitor": "clean_validation_loss", "early_stopping_patience": PATIENCE, "min_delta": 0.0,
        "device": str(shared.device),
    }
    return clean, val_ids, eval_transform, shared.reference_masks(len(train_ids)), config


def run(run_dir):
    print(f"Run {run_dir} | {shared.device} | full ResNet-18 | patience {PATIENCE}", flush=True)
    clean, val_ids, eval_transform, masks, config = load_experiment_data()
    config_path = run_dir / "run_config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_bytes()) == config
    else:
        shared.save_json(config, config_path)
    models, summaries = {}, {}
    for method in METHODS:
        models[method], summaries[method] = train_method(method, run_dir, clean, val_ids, eval_transform, masks, config)
    for model in models.values():
        model.to(shared.device)
    print("Evaluating minimum-validation-loss checkpoints on clean STL-10 and STL-10-C", flush=True)
    groups = shared.evaluate_experiments(run_dir, models, summaries, clean, eval_transform,
                                        pd.read_csv(REFERENCE_GROUPS), train_all=True)
    shared.write_comparison(run_dir, list(summaries.values()), groups, reference_method="Clean",
                            extra_columns=("best_validation_loss", "epochs_completed", "stopped_early"))
    write_group_comparison(run_dir, groups, reference_method="Clean")
    print(f"Finished {run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("run-%Y%m%d-%H%M%S-%f"),
                        help="New run name or existing run to resume")
    args = parser.parse_args()
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be one directory name")
    run_dir = RESULTS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir / ".run.lock"), timeout=0):
        run(run_dir)


if __name__ == "__main__":
    main()
