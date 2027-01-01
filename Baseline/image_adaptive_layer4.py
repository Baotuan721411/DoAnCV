"""Train whole-image Adaptive with layer4 and FC, and compare with E1, E2, E4."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import time

from datasets import load_from_disk
from filelock import FileLock
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.datasets import STL10

import sample_adaptive_corruption as shared


METHOD = "Adaptive"
LAYER4_REFERENCE = shared.LAYER4_RESULTS_DIR / "run-20261209-000420"
FC_ADAPTIVE_REFERENCE = shared.E1_DIR.parent / "adaptive"
RESULTS_DIR = shared.BASELINE_DIR / "project" / "image_adaptive_layer4"
VAL_C_DIR = shared.DATA_DIR / "stl10_val_c"
CORRUPTIONS = {function.__name__: function for function in shared.corruption_methods}
SEVERITIES = range(1, 6)
PAIRS = [(name, severity) for name in CORRUPTIONS for severity in SEVERITIES]
UNIFORM = {pair: 1 / len(PAIRS) for pair in PAIRS}
WARMUP_EPOCHS = 10
ROUTING_INTERVAL = 5
EMA_ALPHA = 0.5
ADAPTIVE_MIX = 0.5
ROUTING_TEMPERATURE = 1.0


class RoutedTrainDataset(shared.STL10Dataset):
    def __init__(self, images, labels, eval_transform):
        super().__init__(images, labels, transform=self.augment)
        self.flip = transforms.RandomHorizontalFlip(p=0.5)
        self.eval_transform = eval_transform
        self.begin_epoch(UNIFORM)

    def begin_epoch(self, probabilities):
        values = np.asarray([probabilities[pair] for pair in PAIRS], dtype=float)
        assert np.isclose(values.sum(), 1.0) and np.all(values > 0)
        self.pair_probs = values / values.sum()
        self.pair_counts = Counter()
        self.clean_count = 0

    def augment(self, image):
        image = self.flip(image)
        if random.random() < shared.P_CORRUPTION:
            pair = PAIRS[int(np.random.choice(len(PAIRS), p=self.pair_probs))]
            name, severity = pair
            image = CORRUPTIONS[name](image, severity=severity)
            self.pair_counts[pair] += 1
        else:
            self.clean_count += 1
        return self.eval_transform(image)


def softmax_scores(scores, *, temperature=ROUTING_TEMPERATURE):
    values = np.asarray(scores, dtype=float)
    scale = max(float(values.std()), 1e-8)
    z = (values - values.mean()) / (scale * temperature)
    exp_z = np.exp(z - z.max())
    return exp_z / exp_z.sum()


def make_routing_probs(smoothed_losses, *, adaptive_mix=ADAPTIVE_MIX, temperature=ROUTING_TEMPERATURE):
    family_scores = [np.mean([smoothed_losses[name, severity] for severity in SEVERITIES]) for name in CORRUPTIONS]
    family_probs = softmax_scores(family_scores, temperature=temperature)
    probabilities = {}
    for name, family_prob in zip(CORRUPTIONS, family_probs):
        severity_scores = [smoothed_losses[name, severity] for severity in SEVERITIES]
        severity_probs = softmax_scores(severity_scores, temperature=temperature)
        for severity, severity_prob in zip(SEVERITIES, severity_probs):
            pair = (name, severity)
            probabilities[pair] = float((1 - adaptive_mix) * UNIFORM[pair] + adaptive_mix * family_prob * severity_prob)
    return probabilities


def val_c_loaders(model, val_ids, val_labels, eval_transform, *, train_layer3=False, train_layer2=False, train_all=False):
    start = time.perf_counter()
    dataset = load_from_disk(str(VAL_C_DIR))
    metadata = dataset.select_columns(["corruption_name", "corruption_level", "source_index", "label"]).to_pandas()
    groups = metadata.groupby(["corruption_name", "corruption_level"]).indices
    assert len(dataset) == 30_000 and set(groups) == set(PAIRS)
    if not train_all:
        stem, tail = shared.evaluation_parts(model, train_layer4=True, train_layer3=train_layer3, train_layer2=train_layer2)
    loaders = {}
    with torch.inference_mode():
        for number, pair in enumerate(PAIRS, start=1):
            indices = groups[pair]
            group_meta = metadata.iloc[indices]
            assert np.array_equal(group_meta.source_index.to_numpy(), val_ids)
            assert np.array_equal(group_meta.label.to_numpy(), val_labels)
            subset = dataset.select(indices.tolist())
            features = []
            for images, _ in shared.corruption_batches(subset, eval_transform.transforms[-1]):
                if train_all:
                    batch_features = images
                else:
                    inputs = images.to(shared.device)
                    batch_features = stem(inputs).cpu()
                if number == 1 and not features:
                    original, labels = next(iter(shared.evaluation_loader(shared.STL10CDataset(subset, eval_transform))))
                    assert torch.equal(original, images) and torch.equal(labels, torch.from_numpy(val_labels[:len(labels)]))
                    if not train_all:
                        torch.testing.assert_close(model.eval()(inputs), tail(batch_features.to(shared.device)), rtol=0, atol=0)
                features.append(batch_features)
            # Cache normalized inputs when every layer can change, otherwise cache the frozen stem.
            loaders[pair] = DataLoader(TensorDataset(torch.cat(features), torch.from_numpy(val_labels).long()),
                                       batch_size=shared.BATCH_SIZE, shuffle=False, num_workers=0,
                                       generator=torch.Generator().manual_seed(shared.TRAIN_SEED))
            if number % 5 == 0:
                cached = "inputs" if train_all else "frozen features"
                print(f"Val-C {cached} {number:02d}/30", flush=True)
    print(f"Val-C ready: {len(dataset):,} images, {time.perf_counter() - start:.1f}s", flush=True)
    return loaders


def train_epoch(model, loader, optimizer, criterion):
    model.eval()
    model.fc.train()
    loss_sum = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(shared.device), labels.to(shared.device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += len(labels)
    assert total == len(loader.dataset) == 4000 and len(loader) == 63
    return loss_sum / total, correct / total


def train(run_dir, data, reference_config, *, train_layer3=False, train_layer2=False):
    train_images, train_labels, train_ids, val_ids, val_labels, eval_transform, validation_loader = data
    directory = run_dir / METHOD
    directory.mkdir(exist_ok=True)
    latest_path, best_path = directory / "latest.pth", directory / "best.pth"
    layer_options = dict(train_layer4=True, train_layer3=train_layer3, train_layer2=train_layer2)
    model = shared.create_frozen_resnet18(**layer_options)
    optimizer, scheduler = shared.create_sgd_schedule(model)
    trainable = shared.trainable_parameters(model)
    prefixes = shared.trainable_prefixes(**layer_options)
    assert set(trainable) == {name for name, _ in model.named_parameters() if name.startswith(prefixes)}
    initial_weights = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    digest = shared.frozen_digest(model)
    configuration = {
        "method": METHOD, "policy_after_warmup": "val_c_routing_whole_image", "train_layer4": True,
        "seed": shared.TRAIN_SEED, "epochs": shared.EPOCHS, "batch_size": shared.BATCH_SIZE,
        "warmup_epochs": WARMUP_EPOCHS, "routing_interval": ROUTING_INTERVAL,
        "adaptive_mix": ADAPTIVE_MIX, "ema_alpha": EMA_ALPHA, "routing_temperature": ROUTING_TEMPERATURE,
        "routing_source": str(VAL_C_DIR), "corruption_probability": shared.P_CORRUPTION,
        "train_split_sha256": hashlib.sha256(train_ids.tobytes()).hexdigest(),
        "validation_split_sha256": hashlib.sha256(val_ids.tobytes()).hexdigest(),
        "normalization_mean": eval_transform.transforms[-1].mean,
        "normalization_std": eval_transform.transforms[-1].std,
        "training_samples": len(train_images), "optimizer_steps_per_epoch": 63,
        "optimizer": "SGD", "learning_rate": optimizer.param_groups[0]["lr"],
        "momentum": optimizer.param_groups[0]["momentum"], "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "scheduler": "CosineAnnealingLR", "scheduler_t_max": scheduler.T_max,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "num_workers": 0, "frozen_backbone_sha256": digest, "device": str(shared.device),
        "batchnorm_running_stats": "frozen", "horizontal_flip_probability": 0.5,
    }
    configuration.update({f"train_{prefix.rstrip('.')}": True for prefix in prefixes if prefix != "fc."})
    matched_keys = (configuration.keys() & reference_config.keys()) - {"method", "policy_after_warmup", "warmup_epochs"}
    for key in matched_keys:
        assert configuration[key] == reference_config[key], f"Training reference differs for {key}"
    assert configuration["trainable_parameters"] == sum(shared.RESNET18_PARAMETER_COUNTS[prefix] for prefix in prefixes)
    config_path = directory / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_bytes()) == configuration
    else:
        shared.save_json(configuration, config_path)

    dataset = RoutedTrainDataset(train_images, train_labels, eval_transform)
    loader = shared.create_train_loader(dataset)
    criterion = nn.CrossEntropyLoss()
    first_epoch, best_epoch, best_acc = 1, 0, -1.0
    history, frequencies = [], []
    probabilities, smoothed_losses, val_c_metrics = UNIFORM, {}, {}
    checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True) if latest_path.is_file() else None
    if checkpoint is not None:
        assert checkpoint["config"] == configuration
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history, frequencies = checkpoint["history"], checkpoint["frequencies"]
        probabilities, smoothed_losses = checkpoint["probabilities"], checkpoint["smoothed_losses"]
        val_c_metrics = checkpoint["val_c_metrics"]
        first_epoch = checkpoint["epoch"] + 1
        best_epoch, best_acc = checkpoint["best_epoch"], checkpoint["best_validation_accuracy"]
        if best_epoch == checkpoint["epoch"]:
            shared.save_checkpoint(checkpoint, best_path)
        assert best_path.is_file()
        shared.write_training_logs(history, frequencies, directory)

    if first_epoch <= shared.EPOCHS:
        routing_loaders = val_c_loaders(model, val_ids, val_labels, eval_transform,
                                        train_layer3=train_layer3, train_layer2=train_layer2)
        _, tail = shared.evaluation_parts(model, **layer_options)
    if checkpoint is None:
        shared.reset_train_seed(loader)
    else:
        shared.restore_rng(checkpoint["rng_states"], loader)
        print(f"{METHOD} continuing from epoch {first_epoch - 1}", flush=True)

    gate = random.Random(shared.TRAIN_SEED)
    expected_counts = [sum(gate.random() < shared.P_CORRUPTION for _ in range(len(dataset)))
                       for _ in range(shared.EPOCHS)]
    for epoch in range(first_epoch, shared.EPOCHS + 1):
        epoch_start = time.perf_counter()
        used = probabilities
        dataset.begin_epoch(used)
        loss, accuracy = train_epoch(model, loader, optimizer, criterion)
        train_seconds = time.perf_counter() - epoch_start
        corrupted = sum(dataset.pair_counts.values())
        assert corrupted == expected_counts[epoch - 1] and dataset.clean_count + corrupted == len(dataset)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        val_loss, val_acc, val_f1 = shared.evaluate(model, validation_loader, criterion, shared.device)
        improved = val_acc > best_acc
        if improved:
            best_acc, best_epoch = val_acc, epoch

        routing_start = time.perf_counter()
        routing_updated = epoch >= WARMUP_EPOCHS and epoch % ROUTING_INTERVAL == 0
        if routing_updated:
            for pair, val_loader in routing_loaders.items():
                loss_c, acc_c, f1_c = shared.evaluate(tail, val_loader, criterion, shared.device)
                smoothed_losses[pair] = (1 - EMA_ALPHA) * smoothed_losses.get(pair, loss_c) + EMA_ALPHA * loss_c
                val_c_metrics[pair] = {"val_c_loss": loss_c, "val_c_accuracy": acc_c,
                                       "val_c_macro_f1": float(f1_c), "val_c_epoch": epoch}
            probabilities = make_routing_probs(smoothed_losses)
        for name, severity in PAIRS:
            pair = (name, severity)
            frequencies.append({
                "epoch": epoch, "corruption": name, "severity": severity,
                "applications": dataset.pair_counts[pair], "used_probability_given_corruption": used[pair],
                "next_probability_given_corruption": probabilities[pair], **val_c_metrics.get(pair, {}),
            })
        history.append({
            "epoch": epoch, "policy": "uniform" if epoch <= WARMUP_EPOCHS else "adaptive",
            "train_loss": loss, "train_accuracy": accuracy, "validation_loss": val_loss,
            "validation_accuracy": val_acc, "validation_macro_f1": float(val_f1), "learning_rate": lr,
            "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
            "clean_count": dataset.clean_count, "corrupted_count": corrupted,
            "routing_updated": routing_updated, "routing_seconds": time.perf_counter() - routing_start if routing_updated else 0.0,
            "train_seconds": train_seconds, "epoch_seconds": time.perf_counter() - epoch_start,
        })
        state = {
            "epoch": epoch, "config": configuration, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "rng_states": shared.rng_state(loader),
            "probabilities": probabilities, "smoothed_losses": smoothed_losses, "val_c_metrics": val_c_metrics,
            "history": history, "frequencies": frequencies,
        }
        shared.save_checkpoint(state, latest_path)
        if improved:
            shared.save_checkpoint(state, best_path)
        shared.write_training_logs(history, frequencies, directory)
        print(f"{METHOD} epoch {epoch:02d}/{shared.EPOCHS} | val {val_acc:.3%} | best {best_acc:.3%} "
              f"(epoch {best_epoch}) | clean/corrupted {dataset.clean_count}/{corrupted} "
              f"| {history[-1]['epoch_seconds']:.1f}s", flush=True)

    assert len(history) == shared.EPOCHS and shared.frozen_digest(model) == digest
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    assert best["epoch"] == best_epoch and shared.frozen_digest(model) == digest
    for prefix in prefixes:
        assert any(not torch.equal(initial_weights[name], parameter.detach().cpu())
                   for name, parameter in trainable.items() if name.startswith(prefix))
    summary = {
        "experiment": METHOD, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
        "best_checkpoint": str(best_path), "train_seconds": sum(row["train_seconds"] for row in history),
        "epoch_seconds_total": sum(row["epoch_seconds"] for row in history),
    }
    shared.save_json(summary, directory / "training_summary.json")
    layers = ", ".join(prefix.rstrip(".") for prefix in prefixes)
    print(f"Verified updates in {layers} and identical frozen parameters and BatchNorm buffers.", flush=True)
    return model.eval(), summary


def compare(run_dir, model, summary, clean_datasets, eval_transform):
    archive = pd.read_csv(LAYER4_REFERENCE / "comparison.csv").set_index("experiment")
    methods = list(shared.LAYER4_EXPERIMENTS)
    assert archive.index.is_unique and set(archive.index) == set(methods)
    layer4_summaries = archive.loc[methods].reset_index().to_dict("records")
    groups = {method: pd.read_csv(LAYER4_REFERENCE / method / "stl10c_groups.csv") for method in methods}
    fc_summaries, fc_groups = shared.load_fc_only_reference(run_dir)
    fc_adaptive = pd.read_csv(FC_ADAPTIVE_REFERENCE / "summary.csv").assign(experiment=METHOD).set_index("experiment")
    fc_summaries = pd.concat([fc_summaries, fc_adaptive])
    fc_groups[METHOD] = pd.read_csv(FC_ADAPTIVE_REFERENCE / "stl10c_groups.csv")
    keys = ["corruption_name", "severity"]
    expected_groups = set(groups["E1"].set_index(keys).index)
    for recorded, recorded_summary in ((groups, archive), (fc_groups, fc_summaries)):
        for method, frame in recorded.items():
            assert len(frame) == 75 and frame.n_images.eq(8000).all()
            assert set(frame.set_index(keys).index) == expected_groups
            assert np.isclose(frame.accuracy.mean(), recorded_summary.loc[method, "mCA"])
            assert np.isclose(frame.macro_f1.mean(), recorded_summary.loc[method, "mCF1"])
    shared.save_json({
        "layer4_comparison": str(LAYER4_REFERENCE / "comparison.csv"),
        "layer4_group_directory": str(LAYER4_REFERENCE),
        "adaptive_fc_only": str(FC_ADAPTIVE_REFERENCE),
    }, run_dir / "comparison_sources.json")
    adaptive_groups = shared.evaluate_experiments(
        run_dir, {METHOD: model}, {METHOD: summary}, clean_datasets, eval_transform, groups["E1"], train_layer4=True,
    )
    shared.write_comparison(run_dir, [*layer4_summaries, summary], {**groups, **adaptive_groups}, (fc_summaries, fc_groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("run-%Y%m%d-%H%M%S"),
                        help="New run name or existing run to resume")
    args = parser.parse_args()
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be one directory name")
    run_dir = RESULTS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir / ".run.lock"), timeout=0):
        print(f"Run {run_dir} | {shared.device} | {METHOD} | layer4 and FC", flush=True)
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
        data = (train_images, train_labels, train_ids, val_ids, val_labels, eval_transform,
                shared.evaluation_loader(clean_datasets["validation"]))
        reference_config = json.loads((LAYER4_REFERENCE / "E1" / "config.json").read_bytes())
        model, summary = train(run_dir, data, reference_config)
        compare(run_dir, model, summary, clean_datasets, eval_transform)
        print(f"Finished {run_dir}", flush=True)


if __name__ == "__main__":
    main()
