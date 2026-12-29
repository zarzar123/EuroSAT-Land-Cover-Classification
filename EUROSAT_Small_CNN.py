# ESS 5420 - Deep Learning for Earth and Space
# Project: EuroSAT Land Cover Classification
# Model 3: Small CNN

# Install the required dependencies:

import argparse
import csv
import json
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


PROJECT_DIR = Path.home() / "Documents" / "ESS5480_Project"


class SmallCNN(nn.Module):
    # Benchmark CNN for 64 x 64 RGB EuroSAT images.

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_DIR / "EuroSAT_RGB")
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: <data-root parent>/results/small_cnn_benchmark_retrained "
                             "(train) or small_cnn_benchmark_restored (restore).")
    parser.add_argument("--mode", choices=("train", "restore"), default="train")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Default: <data-root parent>/models/small_cnn_benchmark_retrained_best.pth")
    parser.add_argument("--overwrite-checkpoint", action="store_true",
                        help="Explicitly allow replacing an existing checkpoint in train mode.")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-project", default="EuroSAT-CNN-Classification")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(requested="auto"):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def read_manifest(path):
    # Read TXT or CSV, which contains the image identifiers (path, filename or stem).
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        if not rows:
            raise ValueError(f"Empty manifest: {path}")
        headers = [v.strip().lower() for v in rows[0]]
        names = ("path", "filepath", "file_path", "image_path", "filename",
                 "file_name", "image", "image_id", "sample")
        col = next((headers.index(n) for n in names if n in headers), None)
        if col is not None:
            return [r[col].strip() for r in rows[1:] if len(r) > col and r[col].strip()]
        return [r[0].strip() for r in rows if r and r[0].strip()]
    return [
        line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def find_manifest(directory, split):
    # Use the exact same TorchGeo file as the ResNet-18 script first.
    preferred = directory / f"eurosat-{split}.txt"
    if preferred.is_file():
        print(f"{split} manifest: {preferred}")
        return preferred

    if not directory.is_dir():
        raise FileNotFoundError(f"Split directory not found: {directory}")

    # Inspect actual directory entries rather than testing strings that differ
    # only in case. On case-insensitive macOS filesystems, those strings can
    # refer to the same physical file.
    aliases = ("val", "validation", "valid") if split == "val" else (split,)
    supported_names = {
        f"{prefix}{alias}{extension}".casefold()
        for alias in aliases
        for extension in (".txt", ".csv")
        for prefix in ("", "eurosat-", "eurosat_")
    }
    matches = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.name.casefold() in supported_names
    )
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {split} manifest in {directory}, found {matches}. "
            f"Use the original eurosat-{split}.txt file."
        )
    print(f"{split} manifest: {matches[0]}")
    return matches[0]


def manifest_indices(base, root, manifest):
    # Resolve the identifiers. Don't create random replacement splits.
    lookup = {}
    for i, (filename, _) in enumerate(base.samples):
        p = Path(filename)
        keys = {p.relative_to(root).as_posix(), p.name, p.stem}
        for key in keys:
            lookup.setdefault(key, set()).add(i)

    indices = []
    for raw in read_manifest(manifest):
        key = raw.strip().replace(chr(92), "/")
        while key.startswith("./"):
            key = key[2:]
        candidates = lookup.get(key)
        if candidates is None:
            candidates = lookup.get(Path(key).name, set())
        if len(candidates) != 1:
            raise ValueError(f"Unresolved or ambiguous image {raw!r} in {manifest}")
        indices.append(next(iter(candidates)))

    if not indices or len(set(indices)) != len(indices):
        raise ValueError(f"Empty split or duplicate image identifiers in {manifest}")
    # Match the sorted ImageFolder indices used by the ResNet-18 script.
    return sorted(indices)


def image_paths(dataset):
    if isinstance(dataset, Subset):
        return [Path(dataset.dataset.samples[i][0]).resolve() for i in dataset.indices]
    return [Path(p).resolve() for p, _ in dataset.samples]


def build_datasets(data_root, splits_dir):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_root}")

    val_folder = next((data_root / d for d in ("val", "validation", "valid")
                       if (data_root / d).is_dir()), data_root / "val")
    folders = [data_root / "train", val_folder, data_root / "test"]

    if splits_dir is None and all(p.is_dir() for p in folders):
        train, val, test = [datasets.ImageFolder(str(p), transform=transform) for p in folders]
        if not (train.class_to_idx == val.class_to_idx == test.class_to_idx):
            raise ValueError("Class mappings differ among split folders.")
        class_names = train.classes
    else:
        base = datasets.ImageFolder(str(data_root), transform=transform)
        if len(base) != 27000:
            raise ValueError(f"Expected 27,000 EuroSAT images; found {len(base)}.")
        sibling_splits = data_root.parent / "splits"
        split_directory = splits_dir or (sibling_splits if sibling_splits.is_dir() else data_root)
        manifests = [find_manifest(split_directory, s) for s in ("train", "val", "test")]
        all_indices = [manifest_indices(base, data_root, f) for f in manifests]
        train, val, test = [Subset(base, ids) for ids in all_indices]
        class_names = base.classes

    if len(class_names) != 10:
        raise ValueError(f"Expected 10 EuroSAT classes; found {class_names}")

    path_lists = [image_paths(d) for d in (train, val, test)]
    # EuroSAT image filenames have to be unique. Check across the various partitions.
    name_sets = [{p.name for p in paths} for paths in path_lists]
    if any(len(names) != len(paths) for names, paths in zip(name_sets, path_lists)):
        raise ValueError("Duplicate filenames detected within a split.")
    for i in range(3):
        for j in range(i + 1, 3):
            if name_sets[i] & name_sets[j]:
                raise ValueError("Image filename overlap detected between splits.")

    observed = (len(train), len(val), len(test))
    print(f"Split counts - train: {observed[0]}, validation: {observed[1]}, test: {observed[2]}")
    if observed != (16200, 5400, 5400):
        raise ValueError(
            f"Unexpected split counts {observed}; expected (16200, 5400, 5400) "
            "to match the ResNet-18 experiment."
        )
    expected_classes = [
        "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
        "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
    ]
    if list(class_names) != expected_classes:
        raise ValueError(f"Unexpected EuroSAT class order: {class_names}")
    for name, split_dataset in zip(("train", "val", "test"), (train, val, test)):
        image, _ = split_dataset[0]
        if tuple(image.shape) != (3, 64, 64):
            raise ValueError(f"{name} image has shape {tuple(image.shape)}; expected (3, 64, 64).")
    print("Class mapping:", dict(enumerate(class_names)))
    return train, val, test, class_names, path_lists


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            n = labels.size(0)
            total_loss += loss.item() * n
            correct += (logits.argmax(1) == labels).sum().item()
            count += n
    return total_loss / count, correct / count


def evaluate(model, loader, device, class_names, output_dir):
    model.eval()
    matrix = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    total_time, total_images = 0.0, 0
    result_rows = []

    # Warmup is excluded from the timing. Do one pass over the held-out test loader then produces fixed predictions and timing.
    warmup_images, _ = next(iter(loader))
    with torch.inference_mode():
        _ = model(warmup_images.to(device))
        synchronize(device)

        for batch_index, (images, labels) in enumerate(loader):
            images = images.to(device)
            synchronize(device)
            start = time.perf_counter()
            probabilities = torch.softmax(model(images), dim=1)
            synchronize(device)
            total_time += time.perf_counter() - start

            confidence, predictions = probabilities.max(dim=1)
            actual = labels.tolist()
            predicted = predictions.cpu().tolist()
            confidence = confidence.cpu().tolist()
            for a, p, c in zip(actual, predicted, confidence):
                matrix[a, p] += 1
                result_rows.append((class_names[a], class_names[p], c))
            total_images += len(actual)
            if (batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader):
                print(f"Test batch {batch_index + 1}/{len(loader)} | "
                      f"CNN inference: {total_time:.2f}s", flush=True)

    tp = np.diag(matrix).astype(float)
    actual_totals = matrix.sum(axis=1)
    predicted_totals = matrix.sum(axis=0)
    precision = np.divide(tp, predicted_totals, out=np.zeros_like(tp),
                          where=predicted_totals != 0)
    recall = np.divide(tp, actual_totals, out=np.zeros_like(tp), where=actual_totals != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) != 0)
    accuracy = float(tp.sum() / total_images)
    supported = actual_totals > 0
    metrics = {
        "test_images": total_images,
        "accuracy": accuracy,
        "balanced_accuracy": float(recall[supported].mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=actual_totals)),
        "inference_seconds": total_time,
        "milliseconds_per_image": 1000 * total_time / total_images,
        "images_per_second": total_images / total_time if total_time > 0 else None,
    }
    with (output_dir / "test_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    with (output_dir / "classwise_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        writer.writerows(zip(class_names, precision, recall, f1, actual_totals))
    with (output_dir / "confusion_matrix.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual\\predicted", *class_names])
        writer.writerows([[name, *row] for name, row in zip(class_names, matrix)])
    with (output_dir / "test_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual", "predicted", "confidence"])
        writer.writerows(result_rows)
    print("\nTest results:")
    print(json.dumps(metrics, indent=2))
    return metrics


def setup_wandb(args, device):
    if args.no_wandb:
        print("W&B disabled explicitly. Document this in the experiment declaration.")
        return None
    try:
        import wandb
        run = wandb.init(project=args.wandb_project, name=f"small-cnn-benchmark-{args.mode}-seed-{args.seed}",
                         config={"epochs": args.epochs, "batch_size": args.batch_size,
                                 "lr": args.lr, "seed": args.seed,
                                 "device": device.type, "architecture": "benchmark SmallCNN (8x8)",
                                 "augmentation": False, "trainable_parameters": 1143242})
        return run
    except Exception as exc:
        print(f"WARNING: W&B unavailable: {exc}. Report disabled tracking in the declaration.")
        return None



def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata_path(checkpoint):
    return checkpoint.with_suffix(checkpoint.suffix + ".json")


def save_benchmark_checkpoint(model, checkpoint, metadata):
    """Write a raw CPU state_dict for the existing local evaluation scripts."""
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    temporarily = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    torch.save(weights, temporarily)
    temporarily.replace(checkpoint)

    info = dict(metadata)
    info["checkpoint_format"] = "raw_state_dict"
    info["checkpoint_sha256"] = sha256_file(checkpoint)
    sidecar = metadata_path(checkpoint)
    sidecar_tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    sidecar_tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    sidecar_tmp.replace(sidecar)


def restore_benchmark_checkpoint(model, checkpoint, class_names, device):
    """Accept compatible raw weights and structured checkpoints, never partial loads."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    sidecar = metadata_path(checkpoint)
    if sidecar.is_file():
        info = json.loads(sidecar.read_text(encoding="utf-8"))
        if info.get("checkpoint_sha256") and info["checkpoint_sha256"] != sha256_file(checkpoint):
            raise ValueError(f"Checkpoint checksum does not match its metadata: {checkpoint}")
        if info.get("class_names") is not None and info["class_names"] != list(class_names):
            raise ValueError("Checkpoint class mapping does not match the dataset.")

    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint_data, dict):
        raise TypeError("Expected a raw state_dict or a structured checkpoint dictionary.")
    if checkpoint_data.get("class_names") is not None and checkpoint_data["class_names"] != list(class_names):
        raise ValueError("Checkpoint class mapping does not match the dataset.")

    state_dict = checkpoint_data
    for key in ("model_state_dict", "state_dict", "model"):
        candidate = checkpoint_data.get(key)
        if isinstance(candidate, dict):
            state_dict = candidate
            break
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key[7:]: value for key, value in state_dict.items()}
    if not sidecar.is_file() and checkpoint_data.get("class_names") is None:
        print("WARNING: Checkpoint does not contain class-order metadata. "
              "Verify the original label mapping before interpreting results.")

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint is incompatible with the benchmark SmallCNN. "
            "Expected classifier.1.weight dimensions (128, 8192), not the "
            "(128, 2048) dimensions of the proposed 4x4 model. "
            "Use the exact architecture and original compatible checkpoint."
        ) from exc

    model.to(device).eval()
    with torch.inference_mode():
        test_shape = tuple(model(torch.zeros(1, 3, 64, 64, device=device)).shape)
    if test_shape != (1, len(class_names)):
        raise RuntimeError(f"Unexpected model output shape: {test_shape}")
    print(f"Strict checkpoint loading and output shape {test_shape}: PASS")
    return model


def save_training_curves(history, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    epochs = [row["epoch"] for row in history]
    best_epoch = min(history, key=lambda row: row["val_loss"])["epoch"]
    for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        ax.plot(epochs, [row[f"train_{metric}"] for row in history], label="Training")
        ax.plot(epochs, [row[f"val_{metric}"] for row in history], label="Validation")
        ax.axvline(best_epoch, color="grey", linestyle="--", label="Best validation loss")
        ax.set(xlabel="Epoch", ylabel=title, title=f"Small CNN: {title}")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        raise ValueError("Epochs, batch size and learning rate must be positive; workers nonnegative.")

    args.data_root = args.data_root.expanduser().resolve()
    if args.splits_dir is not None:
        args.splits_dir = args.splits_dir.expanduser().resolve()
    project_dir = args.data_root.parent
    checkpoint_path = (args.checkpoint or
                       project_dir / "models" / "small_cnn_benchmark_retrained_best.pth").expanduser().resolve()
    default_output_name = ("small_cnn_benchmark_retrained" if args.mode == "train"
                           else "small_cnn_benchmark_restored")
    args.output_dir = (args.output_dir or
                       project_dir / "results" / default_output_name).expanduser().resolve()

    # Do not overwrite any existing checkpoint, especially historical benchmark weights.
    if args.mode == "train" and (
        checkpoint_path.exists() or metadata_path(checkpoint_path).exists()
    ) and not args.overwrite_checkpoint:
        raise FileExistsError(
            f"Refusing to overwrite an existing checkpoint or metadata: {checkpoint_path}. "
            "Use a different --checkpoint path, --mode restore, or "
            "--overwrite-checkpoint only if intentionally replacing that artifact."
        )
    if args.mode == "restore" and not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = select_device(args.device)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output directory: {args.output_dir}")

    run = None
    try:
        train, val, test, class_names, paths = build_datasets(args.data_root, args.splits_dir)
        run = setup_wandb(args, device)

        with (args.output_dir / "dataset_splits.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "path"])
            for split, path_list in zip(("train", "val", "test"), paths):
                writer.writerows((split, str(p)) for p in path_list)

        generator = torch.Generator().manual_seed(args.seed)
        common = {"batch_size": args.batch_size, "num_workers": args.workers,
                  "pin_memory": device.type == "cuda", "drop_last": False}
        train_loader = DataLoader(train, shuffle=True, generator=generator, **common)
        val_loader = DataLoader(val, shuffle=False, **common)
        test_loader = DataLoader(test, shuffle=False, **common)

        small = SmallCNN(num_classes=len(class_names)).to(device)
        count = sum(p.numel() for p in small.parameters() if p.requires_grad)
        if count != 1_143_242:
            raise RuntimeError(f"Unexpected parameter count {count:,}; expected 1,143,242.")
        print(small)
        print(f"Trainable parameters: {count:,}")
        criterion = nn.CrossEntropyLoss()

        configuration = {
            "model": "Benchmark SmallCNN",
            "architecture": "32/64/128 channels, 8x8 feature map, 128-unit FC, 10 outputs",
            "trainable_parameters": count,
            "dataset": "EuroSAT RGB",
            "partition_counts": {"train": len(train), "validation": len(val), "test": len(test)},
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
            "class_names": class_names,
            "mode": args.mode,
            "seed": args.seed if args.mode == "train" else None,
            "epochs": args.epochs if args.mode == "train" else None,
            "batch_size": args.batch_size,
            "learning_rate": args.lr if args.mode == "train" else None,
            "optimizer": "Adam",
            "criterion": "CrossEntropyLoss",
            "augmentation": False,
            "device": device.type,
            "pytorch_version": str(torch.__version__),
            "checkpoint": str(checkpoint_path),
        }
        (args.output_dir / "experiment_configuration.json").write_text(
            json.dumps(configuration, indent=2) + "\n", encoding="utf-8")

        if args.mode == "train":
            optimizer = torch.optim.Adam(small.parameters(), lr=args.lr)
            best_loss = float("inf")
            best_epoch = None
            history = []

            for epoch in range(1, args.epochs + 1):
                train_loss, train_acc = run_epoch(small, train_loader, criterion, device, optimizer)
                val_loss, val_acc = run_epoch(small, val_loader, criterion, device)
                if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                    raise RuntimeError("Non-finite loss during training or validation.")
                row = {"epoch": epoch, "train_loss": train_loss,
                       "train_accuracy": train_acc, "val_loss": val_loss,
                       "val_accuracy": val_acc}
                history.append(row)
                print(f"Epoch {epoch:02d}/{args.epochs} | "
                      f"Train loss {train_loss:.4f}, acc {train_acc:.4f} | "
                      f"Val loss {val_loss:.4f}, acc {val_acc:.4f}", flush=True)
                if run is not None:
                    run.log(row)

                # Only validation loss selects the checkpoint; test labels are not used.
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_epoch = epoch
                    save_benchmark_checkpoint(
                        small, checkpoint_path,
                        {**configuration, "best_epoch": best_epoch,
                         "best_validation_loss": val_loss,
                         "validation_accuracy_at_best_epoch": val_acc}
                    )
                    print(f"Saved best validation-loss checkpoint: {checkpoint_path}")

            if best_epoch is None:
                raise RuntimeError("No valid checkpoint was created.")
            with (args.output_dir / "training_history.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
            save_training_curves(history, args.output_dir)
            print(f"Best epoch: {best_epoch} | Validation loss: {best_loss:.6f}")
            if run is not None:
                run.summary["best_epoch"] = best_epoch
                run.summary["best_validation_loss"] = best_loss

        # Test once with the selected restored checkpoint.
        restore_benchmark_checkpoint(small, checkpoint_path, class_names, device)
        metrics = evaluate(small, test_loader, device, class_names, args.output_dir)
        print("Timing is synchronized forward-pass + softmax time, excluding data loading, "
              "host/device transfer, and warm-up. Use adaptive_evaluation.py for a common "
              "repeated timing protocol across models.")
        if run is not None:
            run.log({f"test/{k}": v for k, v in metrics.items() if v is not None})
        print(f"Results saved in {args.output_dir.resolve()}")
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
