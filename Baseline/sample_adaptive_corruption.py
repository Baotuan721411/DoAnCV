"""Train the E2 and E4 STL-10 experiments and compare with the archived E1 run."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
import time

from datasets import load_from_disk
from filelock import FileLock
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from skimage import color
from skimage.filters import threshold_otsu
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import STL10
from torchvision.models import resnet18
from torchvision.transforms import functional as TF


BASELINE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASELINE_DIR.parent / "data"
RESULTS_DIR = BASELINE_DIR / "project" / "sample_adaptive_corruption"
LAYER4_RESULTS_DIR = BASELINE_DIR / "project" / "sample_adaptive_layer4"
FC_ONLY_REFERENCE_DIR = RESULTS_DIR / "run-20261208-233527"
BASELINE_NOTEBOOK = BASELINE_DIR / "base_line.ipynb"
E1_DIR = BASELINE_DIR / "project" / "patch_corruption" / "run-20261207-211854" / "uniform"
TRAIN_SEED = 42
EPOCHS = 50
WARMUP_EPOCHS = EPOCHS // 10
BATCH_SIZE = 64
P_CORRUPTION = 0.5
BETA = 0.8
RESNET18_PARAMETER_COUNTS = {"layer2.": 525_568, "layer3.": 2_099_712, "layer4.": 8_393_728, "fc.": 5_130}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXPERIMENTS = {"E2": "composite", "E4": "adaptive"}
LAYER4_EXPERIMENTS = {"E1": "single", **EXPERIMENTS}


# Definitions from base_line.ipynb.

def calc_mean_std(images, batch_size = 256):
    sum_rgb = np.zeros(3, dtype= np.float64)
    sum_sq_rgb = np.zeros(3, dtype = np.float64)

    for i in range(0, len(images), batch_size):
        batch = images[i: i + batch_size].astype(np.float32)
        batch /= 255.0

        sum_rgb += batch.sum(axis = (0, 2, 3))
        sum_sq_rgb += (batch ** 2).sum(axis = (0, 2 ,3))
    pixels = len(images) * 96 * 96 
    mean = sum_rgb / pixels
    std = np.sqrt(sum_sq_rgb / pixels - mean ** 2)
    return mean, std


class STL10Dataset(Dataset):

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        image = self.images[idx]

        # CHW -> HWC
        image = image.transpose(1, 2, 0)

        image = Image.fromarray(image)

        label = int(self.labels[idx])

        if self.transform:
            image = self.transform(image)

        return image, label


class STL10CDataset(Dataset):

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        sample = self.dataset[idx]

        image = Image.open(
            BytesIO(sample["image"])
        ).convert("RGB")

        label = int(sample["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


def create_train_loader(dataset):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(TRAIN_SEED),
    )


def reset_train_seed(loader):
    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    loader.generator.manual_seed(TRAIN_SEED)


def create_frozen_resnet18(train_layer4=False, *, train_layer3=False, train_layer2=False):
    torch.manual_seed(TRAIN_SEED)
    model = resnet18(weights="DEFAULT")
    model.fc = nn.Sequential(nn.Linear(model.fc.in_features, 10))
    model.requires_grad_(False)
    for prefix in trainable_prefixes(train_layer4, train_layer3=train_layer3, train_layer2=train_layer2):
        getattr(model, prefix.rstrip(".")).requires_grad_(True)
    return model.to(device)


def create_sgd_schedule(model):
    optimizer = optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.001, weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    return optimizer, scheduler


def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    # Lưu nhãn thực tế và nhãn dự đoán
    all_labels = []
    all_preds = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            # Lưu kết quả của từng batch
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predictions.cpu().numpy())

    epoch_loss = total_loss / total
    epoch_acc = correct / total

    # Macro F1-score
    epoch_f1 = f1_score(
        all_labels,
        all_preds,
        labels=list(range(10)),
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_acc, epoch_f1


def gaussian_noise(image, severity=1):

    sigma_levels = [0.04, 0.08, 0.12, 0.18, 0.25]

    sigma = sigma_levels[severity - 1]

    # Chuyển ảnh về khoảng [0, 1]
    image = np.array(image).astype(np.float32) / 255.0

    # Sinh nhiễu Gaussian
    noise = np.random.normal(
        loc=0,
        scale=sigma,
        size=image.shape
    )

    # Thêm nhiễu vào ảnh
    noisy_image = image + noise

    # Giới hạn giá trị pixel
    noisy_image = np.clip(noisy_image, 0, 1)

    # Chuyển về PIL Image
    noisy_image = (noisy_image * 255).astype(np.uint8)

    return Image.fromarray(noisy_image)


def gaussian_blur(image, severity=1):

    sigma_levels = [0.5, 1.0, 1.5, 2.0, 3.0]

    sigma = sigma_levels[severity - 1]

    # Tính kernel size, đảm bảo là số lẻ
    kernel_size = 2 * math.ceil(3 * sigma) + 1

    blurred_image = TF.gaussian_blur(
        image,
        kernel_size=[kernel_size, kernel_size],
        sigma=[sigma, sigma]
    )

    return blurred_image


def brightness(image, severity=1):
    brightness_levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    c = brightness_levels[severity - 1]

    image = np.asarray(image).astype(np.float32) / 255.0
    image = color.rgb2hsv(image)
    image[:, :, 2] = np.clip(image[:, :, 2] + c, 0, 1)
    image = color.hsv2rgb(image)
    image = np.clip(image, 0, 1)

    return Image.fromarray((image * 255).astype(np.uint8))


def contrast(image, severity=1):
    contrast_levels = [0.4, 0.3, 0.2, 0.1, 0.05]
    c = contrast_levels[severity - 1]

    image = np.asarray(image).astype(np.float32) / 255.0
    means = np.mean(image, axis=(0, 1), keepdims=True)
    image = (image - means) * c + means
    image = np.clip(image, 0, 1)

    return Image.fromarray((image * 255).astype(np.uint8))


def jpeg_compression(image, severity=1):
    """
    Áp dụng nén JPEG theo mức độ nghiêm trọng severity từ 1 đến 5 (chuẩn ImageNet-C / STL-10-C).
    Severity càng cao thì quality càng thấp -> ảnh càng bị nhiễu nén khối JPEG.
    """
    quality_levels = [25, 18, 15, 10, 7]
    quality = quality_levels[severity - 1]

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    corrupted_image = Image.open(buffer).convert("RGB")
    return corrupted_image


def pixelation(image, severity=1):
    """
    Áp dụng Pixelation theo mức độ nghiêm trọng severity từ 1 đến 5 (chuẩn ImageNet-C / STL-10-C).
    Severity càng cao thì tỷ lệ thu nhỏ càng lớn -> ảnh càng bị vỡ hạt (pixelated) nhiều.
    """
    scale_levels = [0.6, 0.5, 0.4, 0.3, 0.2]
    scale = scale_levels[severity - 1]

    w, h = image.size
    w_small = max(1, int(w * scale))
    h_small = max(1, int(h * scale))

    # Tương thích với mọi phiên bản Pillow
    resample_box = getattr(Image, "Resampling", Image).BOX
    resample_nearest = getattr(Image, "Resampling", Image).NEAREST

    small_image = image.resize((w_small, h_small), resample_box)
    pixelated_image = small_image.resize((w, h), resample_nearest)
    return pixelated_image


class RandomCorruption:

    def __init__(self, method, p=0.5):

        self.method = method
        self.p = p

    def __call__(self, image):

        if random.random() < self.p:

            severity = random.randint(1, 5)

            image = self.method(
                image,
                severity=severity
            )

        return image


def uniform_corruption(image, severity=1):

    method = random.choice(corruption_methods)

    return method(image, severity=severity)


corruption_methods = [gaussian_noise, gaussian_blur, brightness, contrast, jpeg_compression, pixelation]


def combine_halves(first, second, left_right, secondary_area=0.5):
    width, height = first.size
    boundary = 1 - secondary_area
    region = (int(width * boundary), 0, width, height) if left_right else (0, int(height * boundary), width, height)
    combined = first.copy()
    combined.paste(second.crop(region), region)
    return combined


class TrainingDataset(Dataset):
    def __init__(self, images, labels, eval_transform, *, composite_probability=1.0, secondary_area=0.5):
        if not 0 <= composite_probability <= 1 or not 0 < secondary_area <= 1:
            raise ValueError("Invalid composition probability or secondary area")
        self.images = images
        self.labels = labels
        self.flip = transforms.RandomHorizontalFlip(p=0.5)
        self.transform = eval_transform
        self.composite_rng = random.Random(TRAIN_SEED + 1)
        self.composite_probability = composite_probability
        self.secondary_area = secondary_area
        self.composition_rng = random.Random(TRAIN_SEED + 2) if composite_probability < 1 else None
        self.begin_epoch("single", np.zeros(len(images), dtype=bool))

    def __len__(self):
        return len(self.images)

    def begin_epoch(self, policy, flags):
        self.policy = policy
        self.flags = flags.copy()
        self.frequencies = Counter()

    def choose_corruption(self):
        severity = random.randint(1, 5)
        return random.choice(corruption_methods), severity

    def __getitem__(self, index):
        image = self.flip(Image.fromarray(self.images[index].transpose(1, 2, 0)))
        action = 0
        if random.random() < P_CORRUPTION:
            # Consume the same Python RNG draws as RandomCorruption + uniform_corruption.
            first, severity = self.choose_corruption()
            first_index = corruption_methods.index(first)
            # Draw the extra choices for every corrupted sample so E2 and E4 stay paired.
            second_index = self.composite_rng.randrange(len(corruption_methods) - 1)
            if second_index >= first_index:
                second_index += 1
            second = corruption_methods[second_index]
            left_right = bool(self.composite_rng.getrandbits(1))
            noise_seed = self.composite_rng.getrandbits(32)

            first_image = first(image, severity=severity)
            use_composite = self.policy == "composite" or (self.policy == "adaptive" and self.flags[index])
            if self.composition_rng is not None:
                selected = self.composition_rng.random() < self.composite_probability
                use_composite = use_composite and selected
            if use_composite:
                if second is gaussian_noise:
                    numpy_state = np.random.get_state()
                    try:
                        np.random.seed(noise_seed)
                        second_image = second(image, severity=severity)
                    finally:
                        np.random.set_state(numpy_state)
                else:
                    second_image = second(image, severity=severity)
                image = combine_halves(first_image, second_image, left_right, self.secondary_area)
                action = 2
                self.frequencies[(action, second.__name__, severity)] += 1
            else:
                image = first_image
                action = 1
            self.frequencies[(action, first.__name__, severity)] += 1
        return self.transform(image), int(self.labels[index]), index, action


class HistoricalLoss:
    def __init__(self, sample_count, *, beta=BETA, min_observations=1):
        self.beta = beta
        self.min_observations = min_observations
        self.values = np.zeros(sample_count, dtype=np.float64)
        self.initialized = np.zeros(sample_count, dtype=bool)
        self.observations = np.zeros(sample_count, dtype=np.int64)
        self.flags = np.zeros(sample_count, dtype=bool)
        self.threshold = None

    def update(self, loss_sums, counts, *, refresh_flags=True):
        seen = counts > 0
        repeated = seen & self.initialized
        first = seen & ~self.initialized
        self.values[repeated] = (
            self.beta * self.values[repeated] + (1 - self.beta) * (loss_sums[repeated] / counts[repeated])
        )
        self.values[first] = loss_sums[first] / counts[first]
        self.initialized |= seen
        self.observations += counts

        old_flags = self.flags.copy()
        observed = self.values[self.initialized]
        assert np.isfinite(observed).all()
        if refresh_flags:
            self.flags.fill(False)
            self.threshold = None
            if len(observed) >= 2 and observed.min() < observed.max():
                self.threshold = float(threshold_otsu(observed))
                enough_observations = self.observations[self.initialized] >= self.min_observations
                self.flags[self.initialized] = (observed <= self.threshold) & enough_observations
        return {
            "otsu_threshold": self.threshold,
            "historical_loss_mean": float(observed.mean()) if len(observed) else None,
            "historical_loss_median": float(np.median(observed)) if len(observed) else None,
            "historical_loss_std": float(observed.std()) if len(observed) else None,
            "initialized_count": int(self.initialized.sum()),
            "flagged_count": int(self.flags.sum()),
            "flags_changed": int(np.count_nonzero(self.flags != old_flags)),
        }

    def state_dict(self):
        return {
            "historical_losses": torch.from_numpy(self.values.copy()),
            "initialized": torch.from_numpy(self.initialized.copy()),
            "observations": torch.from_numpy(self.observations.copy()),
            "sample_flags": torch.from_numpy(self.flags.copy()),
            "otsu_threshold": self.threshold,
        }

    def load_state_dict(self, state):
        self.values = state["historical_losses"].numpy().copy()
        self.initialized = state["initialized"].numpy().copy()
        observations = state.get("observations")
        self.observations = self.initialized.astype(np.int64) if observations is None else observations.numpy().copy()
        self.flags = state["sample_flags"].numpy().copy()
        self.threshold = state.get("otsu_threshold")


def reference_masks(sample_count):
    rng = random.Random(TRAIN_SEED)
    masks = []
    for _ in range(EPOCHS):
        mask = []
        for _ in range(sample_count):
            corrupted = rng.random() < P_CORRUPTION
            mask.append(corrupted)
            if corrupted:
                rng.randint(1, 5)
                rng.choice(corruption_methods)
        masks.append(np.asarray(mask, dtype=bool))
    return masks


def trainable_parameters(model):
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}


def trainable_prefixes(train_layer4=False, *, train_layer3=False, train_layer2=False):
    if train_layer2:
        return ("layer2.", "layer3.", "layer4.", "fc.")
    if train_layer3:
        return ("layer3.", "layer4.", "fc.")
    if train_layer4:
        return ("layer4.", "fc.")
    return ("fc.",)


def frozen_digest(model):
    digest = hashlib.sha256()
    trainable = trainable_parameters(model)
    for name, tensor in model.state_dict().items():
        if name not in trainable:
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluation_parts(model, train_layer4=False, *, train_layer3=False, train_layer2=False):
    layers = list(model.children())
    prefixes = trainable_prefixes(train_layer4, train_layer3=train_layer3, train_layer2=train_layer2)
    if len(prefixes) == 1:
        return nn.Sequential(*layers[:-1], nn.Flatten(1)).eval(), model.fc.eval()
    first_block = getattr(model, prefixes[0].rstrip("."))
    tail_start = layers.index(first_block)
    stem = nn.Sequential(*layers[:tail_start]).eval()
    tail = nn.Sequential(*layers[tail_start:-1], nn.Flatten(1), model.fc).eval()
    return stem, tail


def preflight(images, labels, eval_transform, mask, train_layer4=False, *, train_layer3=False, train_layer2=False):
    baseline_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5), RandomCorruption(uniform_corruption, p=P_CORRUPTION),
        *eval_transform.transforms,
    ])
    old_loader = create_train_loader(STL10Dataset(images, labels, transform=baseline_transform))
    dataset = TrainingDataset(images, labels, eval_transform)
    new_loader = create_train_loader(dataset)
    reset_train_seed(old_loader)
    old_images, old_labels = next(iter(old_loader))
    reset_train_seed(new_loader)
    new_images, new_labels, ids, actions = next(iter(new_loader))
    assert new_images.shape == (64, 3, 96, 96) and new_labels.shape == (64,)
    assert len(ids.unique()) == 64 and ids.min() >= 0 and ids.max() < len(dataset)
    assert torch.equal(new_images, old_images) and torch.equal(new_labels, old_labels)
    assert np.array_equal(actions.numpy() != 0, mask[:BATCH_SIZE])
    assert torch.equal(new_labels, torch.from_numpy(labels[ids.numpy()]).long())

    dataset.begin_epoch("composite", np.zeros(len(images), dtype=bool))
    dataset.composite_rng.seed(TRAIN_SEED + 1)
    reset_train_seed(new_loader)
    composite_images, composite_labels, composite_ids, composite_actions = next(iter(new_loader))
    assert torch.equal(composite_ids, ids) and torch.equal(composite_labels, new_labels)
    assert composite_images.shape == new_images.shape and torch.equal(composite_actions, 2 * actions)
    assert torch.equal(composite_images[actions == 0], new_images[actions == 0])

    flags = np.arange(len(images)) % 2 == 0
    dataset.begin_epoch("adaptive", flags)
    dataset.composite_rng.seed(TRAIN_SEED + 1)
    reset_train_seed(new_loader)
    adaptive_images, adaptive_labels, adaptive_ids, adaptive_actions = next(iter(new_loader))
    flagged = torch.from_numpy(flags[ids.numpy()])
    assert torch.equal(adaptive_ids, ids) and torch.equal(adaptive_labels, new_labels)
    assert torch.equal(adaptive_actions, actions + (flagged & (actions == 1)))
    assert torch.equal(adaptive_images[adaptive_actions == 2], composite_images[adaptive_actions == 2])
    assert torch.equal(adaptive_images[adaptive_actions != 2], new_images[adaptive_actions != 2])

    first, second = Image.new("RGB", (96, 96), "red"), Image.new("RGB", (96, 96), "blue")
    for left_right in (True, False):
        expected = np.asarray(first).copy()
        selector = (slice(None), slice(48, None)) if left_right else (slice(48, None), slice(None))
        expected[selector] = np.asarray(second)[selector]
        assert np.array_equal(np.asarray(combine_halves(first, second, left_right)), expected)

    record = HistoricalLoss(4)
    losses, counts = np.zeros(4), np.zeros(4, dtype=int)
    np.add.at(losses, [0, 0, 1], [1.0, 3.0, 2.0])
    np.add.at(counts, [0, 0, 1], 1)
    assert record.update(losses, counts)["otsu_threshold"] is None and not record.flags.any()
    record.update(np.array([1., 0., 4., 0.]), np.array([1, 0, 1, 0]))
    np.testing.assert_allclose(record.values, [1.8, 2.0, 4.0, 0.0])
    assert record.initialized.tolist() == [True, True, True, False]
    assert not record.flags[2] and not record.flags[3]

    layer_options = dict(train_layer4=train_layer4, train_layer3=train_layer3, train_layer2=train_layer2)
    model = create_frozen_resnet18(**layer_options)
    optimizer, scheduler = create_sgd_schedule(model)
    prefixes = trainable_prefixes(**layer_options)
    trainable = trainable_parameters(model)
    assert set(trainable) == {name for name, _ in model.named_parameters() if name.startswith(prefixes)}
    parameter_count = sum(parameter.numel() for parameter in trainable.values())
    assert parameter_count == sum(RESNET18_PARAMETER_COUNTS[prefix] for prefix in prefixes)
    digest = frozen_digest(model)
    initial_weights = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    model.eval()
    model.fc.train()
    assert all(not layer.training for layer in model.modules() if isinstance(layer, nn.BatchNorm2d))
    assert len(optimizer.param_groups) == 1 and scheduler.get_last_lr() == [0.001] and scheduler.T_max == EPOCHS
    inputs = new_images.to(device)
    nn.CrossEntropyLoss()(model(inputs), new_labels.to(device)).backward()
    assert all(parameter.grad is not None for parameter in trainable.values())
    assert all(parameter.grad is None for name, parameter in model.named_parameters() if name not in trainable)
    optimizer.step()
    for prefix in prefixes:
        assert any(not torch.equal(initial_weights[name], parameter.detach().cpu())
                   for name, parameter in trainable.items() if name.startswith(prefix))
    assert frozen_digest(model) == digest
    model.eval()
    with torch.inference_mode():
        stem, tail = evaluation_parts(model, **layer_options)
        torch.testing.assert_close(model(inputs), tail(stem(inputs)), rtol=0, atol=0)
    print(f"Preflight passed: A1/A2 pixels and IDs, EMA/Otsu, {parameter_count:,} trainable parameters, frozen BN buffers.", flush=True)
    return digest, initial_weights


def rng_state(loader):
    name, keys, position, has_gauss, gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "shuffle": loader.generator.get_state(),
    }
    if hasattr(loader.dataset, "composite_rng"):
        state["composite"] = loader.dataset.composite_rng.getstate()
    if getattr(loader.dataset, "composition_rng", None) is not None:
        state["composition"] = loader.dataset.composition_rng.getstate()
    return state


def restore_rng(state, loader):
    name, keys, position, has_gauss, gaussian = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, gaussian))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    loader.generator.set_state(state["shuffle"])
    if "composite" in state:
        loader.dataset.composite_rng.setstate(state["composite"])
    if "composition" in state:
        loader.dataset.composition_rng.setstate(state["composition"])


def temporary_path(path):
    return path.with_name(path.name + ".tmp")


def save_checkpoint(state, path):
    pending = temporary_path(path)
    torch.save(state, pending)
    pending.replace(path)


def save_csv(table, path):
    pending = temporary_path(path)
    pd.DataFrame(table).to_csv(pending, index=False)
    pending.replace(path)


def save_json(value, path):
    pending = temporary_path(path)
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def train_epoch(model, loader, optimizer, criterion, expected_mask):
    model.eval()
    model.fc.train()
    sample_count = len(loader.dataset)
    sums = np.zeros(sample_count, dtype=np.float64)
    counts = np.zeros(sample_count, dtype=np.int64)
    actions_by_batch, ids_by_batch = [], []
    loss_sum = correct = steps = 0
    for images, labels, ids, actions in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        losses = criterion(logits, labels)
        loss = losses.mean()
        loss.backward()
        optimizer.step()

        corrupted = actions.numpy() != 0
        sample_ids = ids.numpy()[corrupted]
        np.add.at(sums, sample_ids, losses.detach().cpu().numpy()[corrupted])
        np.add.at(counts, sample_ids, 1)
        actions_by_batch.append(actions.numpy())
        ids_by_batch.append(ids.numpy())
        loss_sum += float(loss.item()) * labels.size(0)
        correct += int((logits.argmax(1) == labels).sum().item())
        steps += 1
    actions = np.concatenate(actions_by_batch)
    assert steps == len(loader) == 63
    assert np.array_equal(np.sort(np.concatenate(ids_by_batch)), np.arange(sample_count))
    assert np.array_equal(actions != 0, expected_mask)
    return loss_sum / sample_count, correct / sample_count, np.bincount(actions, minlength=3), sums, counts


def write_training_logs(history, frequencies, directory):
    save_csv(history, directory / "history.csv")
    save_csv(frequencies, directory / "augmentation_frequency.csv")


def train_experiment(method, policy_after_warmup, run_dir, data, masks, expected_digest, initial_weights,
                     train_layer4=False, *, train_layer3=False, train_layer2=False):
    images, labels, source_indices, eval_transform, validation_loader = data
    directory = run_dir / method
    directory.mkdir(exist_ok=True)
    latest_path, best_path = directory / "latest.pth", directory / "best.pth"
    config_path = directory / "config.json"
    configuration = {
        "method": method, "policy_after_warmup": policy_after_warmup, "seed": TRAIN_SEED,
        "epochs": EPOCHS, "warmup_epochs": WARMUP_EPOCHS, "batch_size": BATCH_SIZE,
        "training_samples": len(images), "optimizer_steps_per_epoch": 63,
        "corruption_probability": P_CORRUPTION, "corruption_gate": "baseline_sample_bernoulli",
        "augmentation_probability": [1 / 6] * 6, "severity": [1, 2, 3, 4, 5],
        "historical_beta": BETA, "optimizer": "SGD", "learning_rate": 0.001, "weight_decay": 0.0001,
        "momentum": 0, "scheduler": "CosineAnnealingLR", "scheduler_t_max": 50,
        "trainable_parameters": sum(weight.numel() for weight in initial_weights.values()), "num_workers": 0,
        "frozen_backbone_sha256": expected_digest, "device": str(device),
        "train_split_sha256": hashlib.sha256(source_indices.tobytes()).hexdigest(),
        "normalization_mean": eval_transform.transforms[-1].mean,
        "normalization_std": eval_transform.transforms[-1].std,
    }
    layer_options = dict(train_layer4=train_layer4, train_layer3=train_layer3, train_layer2=train_layer2)
    prefixes = trainable_prefixes(**layer_options)
    configuration.update({f"train_{prefix.rstrip('.')}": True for prefix in prefixes if prefix != "fc."})
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == configuration
    else:
        save_json(configuration, config_path)

    dataset = TrainingDataset(images, labels, eval_transform)
    loader = create_train_loader(dataset)
    model = create_frozen_resnet18(**layer_options)
    assert frozen_digest(model) == expected_digest
    trainable = trainable_parameters(model)
    assert set(trainable) == set(initial_weights)
    assert all(torch.equal(parameter.detach().cpu(), initial_weights[name]) for name, parameter in trainable.items())
    optimizer, scheduler = create_sgd_schedule(model)
    criterion, val_criterion = nn.CrossEntropyLoss(reduction="none"), nn.CrossEntropyLoss()
    record = HistoricalLoss(len(dataset))
    history, frequencies = [], []
    best_acc, best_epoch, first_epoch = float("-inf"), 0, 1
    reset_train_seed(loader)

    if latest_path.is_file():
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
        assert checkpoint["config"] == configuration
        assert torch.equal(checkpoint["train_source_indices"], torch.from_numpy(source_indices))
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        record.load_state_dict(checkpoint)
        restore_rng(checkpoint["rng_states"], loader)
        history, frequencies = checkpoint["history"], checkpoint["frequencies"]
        best_acc, best_epoch = checkpoint["best_validation_accuracy"], checkpoint["best_epoch"]
        first_epoch = checkpoint["epoch"] + 1
        if checkpoint["epoch"] == best_epoch:
            saved_best = torch.load(best_path, map_location="cpu", weights_only=True) if best_path.is_file() else None
            if saved_best is None or saved_best["epoch"] != best_epoch:
                save_checkpoint(checkpoint, best_path)
        assert best_path.is_file()
        write_training_logs(history, frequencies, directory)
        print(f"{method} continuing from epoch {first_epoch - 1}", flush=True)

    for epoch in range(first_epoch, EPOCHS + 1):
        start = time.perf_counter()
        policy = "single" if epoch <= WARMUP_EPOCHS else policy_after_warmup
        dataset.begin_epoch(policy, record.flags)
        train_loss, train_acc, actions, sums, counts = train_epoch(
            model, loader, optimizer, criterion, masks[epoch - 1],
        )
        train_seconds = time.perf_counter() - start
        clean_count, single_count, composite_count = map(int, actions)
        corrupted_count = single_count + composite_count
        assert clean_count + corrupted_count == len(dataset) == 4000
        assert corrupted_count == int(masks[epoch - 1].sum())
        assert counts.sum() == corrupted_count
        assert sum(dataset.frequencies.values()) == single_count + 2 * composite_count
        if policy == "single":
            assert composite_count == 0
        if policy == "composite":
            assert single_count == 0
        stats = record.update(sums, counts)
        val_loss, val_acc, val_f1 = evaluate(model, validation_loader, val_criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        improved = val_acc > best_acc
        if improved:
            best_acc, best_epoch = val_acc, epoch

        severity_counts = Counter()
        for (action, name, severity), count in sorted(dataset.frequencies.items()):
            frequencies.append({
                "epoch": epoch, "action": f"A{action}", "corruption": name, "severity": severity,
                "applications": count,
            })
            severity_counts[severity] += count
        history.append({
            "epoch": epoch, "policy": policy, "train_loss": train_loss, "train_accuracy": train_acc,
            "validation_loss": val_loss, "validation_accuracy": val_acc, "validation_macro_f1": float(val_f1),
            "learning_rate": lr, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
            "clean_count": clean_count, "single_count": single_count, "composite_count": composite_count,
            "corrupted_count": corrupted_count, "e1_replayed_corrupted_count": int(masks[epoch - 1].sum()),
            "composite_fraction_all": composite_count / len(dataset),
            "composite_fraction_corrupted": composite_count / corrupted_count,
            **{f"severity_{s}_applications": severity_counts[s] for s in range(1, 6)},
            **stats, "train_seconds": train_seconds, "epoch_seconds": time.perf_counter() - start,
        })
        state = {
            "epoch": epoch, "seed": TRAIN_SEED, "config": configuration,
            "val_acc": val_acc, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "train_source_indices": torch.from_numpy(source_indices),
            "rng_states": rng_state(loader), **record.state_dict(), "history": history, "frequencies": frequencies,
        }
        save_checkpoint(state, latest_path)
        if improved:
            save_checkpoint(state, best_path)
        write_training_logs(history, frequencies, directory)
        print(f"{method} epoch {epoch:02d}/{EPOCHS} | val {val_acc:.3%} | best {best_acc:.3%} "
              f"(epoch {best_epoch}) | A0/A1/A2={clean_count}/{single_count}/{composite_count} "
              f"| {history[-1]['epoch_seconds']:.1f}s", flush=True)

    assert len(history) == EPOCHS and frozen_digest(model) == expected_digest
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    assert best["epoch"] == best_epoch and frozen_digest(model) == expected_digest
    for prefix in prefixes:
        assert any(not torch.equal(initial_weights[name], parameter.detach().cpu())
                   for name, parameter in trainable.items() if name.startswith(prefix))
    summary = {
        "experiment": method, "best_epoch": best_epoch, "best_validation_accuracy": best_acc,
        "best_checkpoint": str(best_path), "train_seconds": sum(row["train_seconds"] for row in history),
        "epoch_seconds_total": sum(row["epoch_seconds"] for row in history),
    }
    save_json(summary, directory / "training_summary.json")
    return model.eval(), summary


def evaluation_loader(dataset):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


def corruption_batches(dataset, normalize):
    for start in range(0, len(dataset), BATCH_SIZE):
        examples = dataset[start:start + BATCH_SIZE]
        images = []
        for raw in examples["image"]:
            with Image.open(BytesIO(raw)) as image:
                images.append(np.asarray(image.convert("RGB")))
        pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
        yield normalize(pixels.to(torch.float32).div_(255.0)), torch.tensor(examples["label"], dtype=torch.long)


def score_batches(backbone, heads, batches):
    criterion = nn.CrossEntropyLoss()
    losses = {method: 0.0 for method in heads}
    predictions = {method: [] for method in heads}
    labels_seen = []
    with torch.inference_mode():
        for images, labels in batches:
            labels_seen.extend(labels.numpy())
            features = backbone(images.to(device))
            targets = labels.to(device)
            for method, head in heads.items():
                logits = head(features)
                losses[method] += criterion(logits, targets).item() * len(labels)
                predictions[method].extend(logits.argmax(1).cpu().numpy())
    truth = np.asarray(labels_seen)
    return {
        method: {
            "loss": losses[method] / len(truth),
            "accuracy": float((truth == predicted).mean()),
            "macro_f1": float(f1_score(truth, predicted, labels=list(range(10)), average="macro", zero_division=0)),
        }
        for method, predicted in predictions.items()
    }


def evaluate_experiments(run_dir, models, summaries, clean_datasets, eval_transform, reference_groups,
                         train_layer4=False, *, train_layer3=False, train_layer2=False, train_all=False):
    layer_options = dict(train_layer4=train_layer4, train_layer3=train_layer3, train_layer2=train_layer2)
    if train_all:
        parts = {method: (nn.Identity(), model.eval()) for method, model in models.items()}
    else:
        parts = {method: evaluation_parts(model, **layer_options) for method, model in models.items()}
    backbone = next(iter(parts.values()))[0]
    heads = {method: tail for method, (_, tail) in parts.items()}
    clean_rows = {method: [] for method in models}
    for split, dataset in clean_datasets.items():
        scores = score_batches(backbone, heads, evaluation_loader(dataset))
        for method, row in scores.items():
            clean_rows[method].append({"split": split, **row})
            if split == "test":
                summaries[method].update(clean_accuracy=row["accuracy"], clean_macro_f1=row["macro_f1"])
    for method, rows in clean_rows.items():
        save_csv(rows, run_dir / method / "clean_metrics.csv")

    dataset = load_from_disk(str(DATA_DIR / "stl10_c"))
    keys = ["corruption_name", "severity"]
    metadata = dataset.select_columns(["corruption_name", "corruption_level"]).to_pandas()
    groups = metadata.groupby(["corruption_name", "corruption_level"]).indices
    assert len(groups) == 75 and set(groups) == set(reference_groups.set_index(keys).index)
    assert all(len(indices) == 8000 for indices in groups.values())
    records = {}
    for method in heads:
        path = run_dir / method / "stl10c_groups.csv"
        saved = pd.read_csv(path).to_dict("records") if path.is_file() else []
        records[method] = {(row["corruption_name"], row["severity"]): row for row in saved}
        assert len(records[method]) == len(saved) and set(records[method]).issubset(groups)
        assert all(row["n_images"] == 8000 for row in saved)
    print("STL-10-C saved groups:", {method: len(rows) for method, rows in records.items()}, flush=True)

    normalize = eval_transform.transforms[-1]
    checked_preprocessing = False
    for number, ((name, severity), indices) in enumerate(sorted(groups.items()), 1):
        missing = {method: head for method, head in heads.items() if (name, severity) not in records[method]}
        if missing:
            subset = dataset.select(indices.tolist())
            if not checked_preprocessing:
                original, original_labels = next(iter(evaluation_loader(STL10CDataset(subset, transform=eval_transform))))
                batched, batched_labels = next(corruption_batches(subset, normalize))
                assert torch.equal(original, batched) and torch.equal(original_labels, batched_labels)
                checked_preprocessing = True
            scores = score_batches(backbone, missing, corruption_batches(subset, normalize))
            for method, row in scores.items():
                records[method][(name, severity)] = {
                    "corruption_name": name, "severity": int(severity), "n_images": len(subset), **row,
                }
                frame = pd.DataFrame(records[method].values()).sort_values(keys)
                save_csv(frame, run_dir / method / "stl10c_groups.csv")
        print(f"STL-10-C {number:02d}/75 | {name} {severity}", flush=True)

    results = {}
    for method, rows in records.items():
        assert set(rows) == set(groups)
        scores = pd.DataFrame(rows.values())
        results[method] = scores
        summary = summaries[method]
        summary["mCA"] = scores.accuracy.mean()
        summary["mCF1"] = scores.macro_f1.mean()
        summary["accuracy_gap"] = summary["clean_accuracy"] - summary["mCA"]
        summary["f1_gap"] = summary["clean_macro_f1"] - summary["mCF1"]
        output_dir = run_dir / method
        save_csv([summary], output_dir / "summary.csv")
        for key, filename in (
            ("corruption_name", "stl10c_by_corruption.csv"), ("severity", "stl10c_by_severity.csv"),
        ):
            save_csv(scores.groupby(key, as_index=False)[["accuracy", "macro_f1"]].mean(), output_dir / filename)
    return results


def e1_reference(run_dir, expected_digest):
    summary = pd.read_csv(E1_DIR / "summary.csv").iloc[0].to_dict()
    checkpoint = torch.load(summary["best_checkpoint"], map_location="cpu", weights_only=True)
    assert checkpoint["seed"] == TRAIN_SEED and checkpoint["epoch"] == summary["best_epoch"]
    assert checkpoint["scheduler_state_dict"]["T_max"] == EPOCHS
    optimizer_groups = checkpoint["optimizer_state_dict"]["param_groups"]
    assert len(optimizer_groups) == 1 and len(optimizer_groups[0]["params"]) == 2
    model = create_frozen_resnet18()
    model.load_state_dict(checkpoint["model_state_dict"])
    assert frozen_digest(model) == expected_digest
    reference_groups = pd.read_csv(E1_DIR / "stl10c_groups.csv")
    assert len(reference_groups) == 75 and reference_groups.n_images.eq(8000).all()
    assert np.isclose(reference_groups.accuracy.mean(), summary["mCA"])
    assert np.isclose(reference_groups.macro_f1.mean(), summary["mCF1"])
    notebook = json.loads(BASELINE_NOTEBOOK.read_bytes())
    times = []
    for cell in notebook["cells"]:
        if "reset_train_seed(train_uniform_loader)" in "".join(cell.get("source", [])):
            streams = "".join("".join(output.get("text", [])) for output in cell.get("outputs", []))
            times.extend(re.findall(r"Epoch \[(\d+)/50\].*?Time: ([\d.]+)s", streams))
    assert [int(epoch) for epoch, _ in times] == list(range(1, EPOCHS + 1))
    summary["experiment"] = "E1"
    summary["epoch_seconds_total"] = sum(float(seconds) for _, seconds in times)
    summary["best_validation_accuracy"] = float(
        pd.read_csv(E1_DIR / "clean_metrics.csv").set_index("split").loc["validation", "accuracy"]
    )
    save_json({
        "experiment": "E1", "source_summary": str(E1_DIR / "summary.csv"),
        "source_groups": str(E1_DIR / "stl10c_groups.csv"), "epoch_seconds_total": summary["epoch_seconds_total"],
        "seed": TRAIN_SEED, "trainable_parameters": 5130,
    }, run_dir / "E1_reference.json")
    return summary, reference_groups


def load_fc_only_reference(run_dir):
    summary_path = FC_ONLY_REFERENCE_DIR / "comparison.csv"
    summary = pd.read_csv(summary_path).set_index("experiment")
    assert summary.index.is_unique and set(summary.index) == set(LAYER4_EXPERIMENTS)
    group_paths = {
        "E1": E1_DIR / "stl10c_groups.csv",
        **{method: FC_ONLY_REFERENCE_DIR / method / "stl10c_groups.csv" for method in EXPERIMENTS},
    }
    groups = {method: pd.read_csv(path) for method, path in group_paths.items()}
    for method, frame in groups.items():
        assert len(frame) == 75 and frame.n_images.eq(8000).all()
        assert np.isclose(frame.accuracy.mean(), summary.loc[method, "mCA"])
        assert np.isclose(frame.macro_f1.mean(), summary.loc[method, "mCF1"])
        if method != "E1":
            config = json.loads((FC_ONLY_REFERENCE_DIR / method / "config.json").read_bytes())
            assert config["seed"] == TRAIN_SEED and config["epochs"] == EPOCHS
            assert config["trainable_parameters"] == 5130
    save_json({
        "source_comparison": str(summary_path),
        "source_groups": {method: str(path) for method, path in group_paths.items()},
    }, run_dir / "fc_only_reference.json")
    return summary, groups


def write_comparison(run_dir, summaries, groups, fc_only_reference=None, *, reference_method="E1", extra_columns=()):
    columns = ["experiment", "best_epoch", "best_validation_accuracy", "clean_accuracy", "clean_macro_f1",
               "mCA", "mCF1", "accuracy_gap", "f1_gap", "epoch_seconds_total", "best_checkpoint"]
    comparison = pd.DataFrame(summaries)[[*columns, *extra_columns]]
    reference = comparison.set_index("experiment").loc[reference_method]
    reference_label = reference_method.lower()
    metrics = ("clean_accuracy", "clean_macro_f1", "mCA", "mCF1")
    for metric in metrics:
        comparison[f"delta_{metric}_vs_{reference_label}_pp"] = 100 * (comparison[metric] - reference[metric])
        if fc_only_reference is not None:
            reference_summary, _ = fc_only_reference
            previous = comparison["experiment"].map(reference_summary[metric])
            comparison[f"fc_only_{metric}"] = previous
            comparison[f"delta_{metric}_vs_fc_only_pp"] = 100 * (comparison[metric] - previous)
    save_csv(comparison, run_dir / "comparison.csv")
    for key, filename in (
        ("corruption_name", "comparison_by_corruption.csv"), ("severity", "comparison_by_severity.csv"),
    ):
        tables = {method: scores.groupby(key)[["accuracy", "macro_f1"]].mean() for method, scores in groups.items()}
        rows = []
        for method, scores in tables.items():
            values = scores.reset_index().assign(experiment=method)
            delta = (scores - tables[reference_method]) * 100
            values[f"delta_accuracy_vs_{reference_label}_pp"] = delta.accuracy.to_numpy()
            values[f"delta_macro_f1_vs_{reference_label}_pp"] = delta.macro_f1.to_numpy()
            if fc_only_reference is not None:
                _, reference_groups = fc_only_reference
                previous = reference_groups[method].groupby(key)[["accuracy", "macro_f1"]].mean().reindex(scores.index)
                assert not previous.isna().any().any()
                delta_fc = (scores - previous) * 100
                values["fc_only_accuracy"] = previous.accuracy.to_numpy()
                values["fc_only_macro_f1"] = previous.macro_f1.to_numpy()
                values["delta_accuracy_vs_fc_only_pp"] = delta_fc.accuracy.to_numpy()
                values["delta_macro_f1_vs_fc_only_pp"] = delta_fc.macro_f1.to_numpy()
            rows.append(values)
        save_csv(pd.concat(rows, ignore_index=True), run_dir / filename)
    print(comparison.drop(columns=["best_checkpoint"]).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("run-%Y%m%d-%H%M%S-%f"),
                        help="New run name or the existing run to resume")
    parser.add_argument("--train-layer4", action="store_true",
                        help="Train layer4 and FC for E1/E2/E4 and compare with archived FC-only scores")
    args = parser.parse_args()
    if not args.run_id or args.run_id in {".", ".."} or Path(args.run_id).name != args.run_id:
        parser.error("run ID must be one directory name")
    experiments = LAYER4_EXPERIMENTS if args.train_layer4 else EXPERIMENTS
    mode = "layer4 and FC" if args.train_layer4 else "FC only"
    run_dir = (LAYER4_RESULTS_DIR if args.train_layer4 else RESULTS_DIR) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    with FileLock(str(run_dir / ".run.lock"), timeout=0):
        print(f"Run {run_dir} | {device} | {', '.join(experiments)} | {mode}", flush=True)
        source = STL10(root=str(DATA_DIR), split="train", download=False)
        test = STL10(root=str(DATA_DIR), split="test", download=False)
        train_ids, val_ids = train_test_split(
            np.arange(len(source)), test_size=0.2, random_state=TRAIN_SEED, stratify=source.labels,
        )
        assert (len(train_ids), len(val_ids), len(test)) == (4000, 1000, 8000)
        train_images, train_labels = source.data[train_ids], source.labels[train_ids]
        mean, std = calc_mean_std(train_images)
        eval_transform = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
        ])
        clean_datasets = {
            "train": STL10Dataset(train_images, train_labels, transform=eval_transform),
            "validation": STL10Dataset(source.data[val_ids], source.labels[val_ids], transform=eval_transform),
            "test": STL10Dataset(test.data, test.labels, transform=eval_transform),
        }
        data = (train_images, train_labels, train_ids, eval_transform, evaluation_loader(clean_datasets["validation"]))
        masks = reference_masks(len(train_images))
        digest, initial_weights = preflight(train_images, train_labels, eval_transform, masks[0], args.train_layer4)
        archived_summaries, archived_groups = [], {}
        fc_only_reference = None
        if args.train_layer4:
            fc_only_reference = load_fc_only_reference(run_dir)
            reference_groups = fc_only_reference[1]["E1"]
        else:
            reference_summary, reference_groups = e1_reference(run_dir, digest)
            archived_summaries.append(reference_summary)
            archived_groups["E1"] = reference_groups
        models, summaries = {}, {}
        for method, policy in experiments.items():
            models[method], summaries[method] = train_experiment(
                method, policy, run_dir, data, masks, digest, initial_weights, args.train_layer4,
            )
        results = evaluate_experiments(
            run_dir, models, summaries, clean_datasets, eval_transform, reference_groups, args.train_layer4,
        )
        write_comparison(
            run_dir, [*archived_summaries, *summaries.values()], {**archived_groups, **results}, fc_only_reference,
        )
        print(f"Finished {run_dir}", flush=True)


if __name__ == "__main__":
    main()
