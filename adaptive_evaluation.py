"""
EuroSAT RGB: confidence-guided Small CNN / ResNet-18 evaluation.

Standalone executable. Uses existing trained checkpoints and unchanged
TorchGeo validation/test splits. The exact Small CNN architecture is read
from your original training script WITHOUT running its training loop.
Run: python adaptive_evaluation.py --help
"""

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
)


METHODS = ("Small CNN", "ResNet-18", "Ensemble", "Adaptive")


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def metrics(labels, predictions):
    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(labels, predictions),
        "Macro_F1": f1_score(labels, predictions, average="macro", zero_division=0),
        "Weighted_F1": f1_score(labels, predictions, average="weighted", zero_division=0),
    }


def expected_calibration_error(labels, predictions, confidences, n_bins=15):
    """Top-label ECE; lower values indicate better confidence calibration."""
    correct = (labels == predictions).astype(float)
    indices = np.minimum((confidences * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for i in range(n_bins):
        mask = indices == i
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def predict_batch(method, small, resnet, images, threshold):
    """Returns predictions, confidence, and a mask of ResNet-routed images."""
    n = images.shape[0]
    used_resnet = torch.zeros(n, dtype=torch.bool, device=images.device)

    if method == "Small CNN":
        probs = torch.softmax(small(images), dim=1)

    elif method == "ResNet-18":
        probs = torch.softmax(resnet(images), dim=1)
        used_resnet[:] = True

    elif method == "Ensemble":
        small_probs = torch.softmax(small(images), dim=1)
        resnet_probs = torch.softmax(resnet(images), dim=1)
        probs = (small_probs + resnet_probs) / 2
        used_resnet[:] = True

    elif method == "Adaptive":
        probs = torch.softmax(small(images), dim=1)
        confidence = probs.max(dim=1).values
        used_resnet = confidence < threshold

        # Crucially, do NOT evaluate ResNet on confident CNN images.
        if used_resnet.any().item():
            probs[used_resnet] = torch.softmax(
                resnet(images[used_resnet]), dim=1
            )
    else:
        raise ValueError(f"Unknown method: {method}")

    confidence, predictions = probs.max(dim=1)
    return predictions, confidence, used_resnet


def get_validation_predictions(small, resnet, val_loader, device):
    labels_all, cnn_all, rn_all, conf_all = [], [], [], []

    print("\n=== Validation inference ===", flush=True)
    with torch.inference_mode():
        for i, (images, labels) in enumerate(val_loader, start=1):
            images = images.to(device)
            probs = torch.softmax(small(images), dim=1)
            conf, cnn_pred = probs.max(dim=1)
            rn_pred = resnet(images).argmax(dim=1)

            labels_all.append(labels.cpu().numpy())
            cnn_all.append(cnn_pred.cpu().numpy())
            rn_all.append(rn_pred.cpu().numpy())
            conf_all.append(conf.cpu().numpy())

            if i % 25 == 0 or i == len(val_loader):
                print(f"Validation: {i}/{len(val_loader)} batches", flush=True)

    return tuple(np.concatenate(x) for x in
                 (labels_all, cnn_all, rn_all, conf_all))


def select_threshold(labels, cnn_pred, rn_pred, confidences,
                     accuracy_tolerance=0.01):
    """Tune on validation only; minimize ResNet usage within accuracy budget."""
    rn_acc = accuracy_score(labels, rn_pred)
    # 0 = CNN-only; >1 = route every image to ResNet (fallback).
    thresholds = np.r_[0.0, np.round(np.arange(0.50, 1.00, 0.05), 2),
                       0.97, 0.99, 1.0, 1.000001]
    rows = []

    for threshold in thresholds:
        routed = confidences < threshold
        predictions = np.where(routed, rn_pred, cnn_pred)
        rows.append({
            "Threshold": float(threshold),
            **metrics(labels, predictions),
            "CNN_Acceptance": float((~routed).mean()),
            "ResNet_Usage": float(routed.mean()),
        })

    table = pd.DataFrame(rows)
    table["Eligible"] = table["Accuracy"] >= rn_acc - accuracy_tolerance - 1e-12
    chosen = table[table["Eligible"]].sort_values(
        ["ResNet_Usage", "Accuracy", "Macro_F1", "Threshold"],
        ascending=[True, False, False, True],
    ).iloc[0]

    return float(chosen["Threshold"]), table, rn_acc


def evaluate_method(method, small, resnet, loader, device, threshold,
                    repeat, warmup_batches=2):
    """End-to-end time: loader, CPU/device transfer, inference and output copies."""
    labels_all, predictions_all, confidence_all, routing_all = [], [], [], []

    with torch.inference_mode():
        # Warm up each actual prediction path before its measured pass.
        for i, (images, _) in enumerate(loader):
            if i >= warmup_batches:
                break
            predict_batch(method, small, resnet, images.to(device), threshold)

        synchronize(device)
        start = time.perf_counter()

        for i, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            predictions, confidence, routed = predict_batch(
                method, small, resnet, images, threshold
            )
            labels_all.append(labels.cpu().numpy())
            predictions_all.append(predictions.cpu().numpy())
            confidence_all.append(confidence.cpu().numpy())
            routing_all.append(routed.cpu().numpy())
            if i % 50 == 0 or i == len(loader):
                print(f"{method} | Repeat {repeat} | Batch {i}/{len(loader)}",
                      flush=True)

        synchronize(device)
        elapsed = time.perf_counter() - start

    result = {
        "labels": np.concatenate(labels_all),
        "predictions": np.concatenate(predictions_all),
        "confidence": np.concatenate(confidence_all),
        "routed": np.concatenate(routing_all),
        "elapsed": elapsed,
    }
    print(f"{method} | Repeat {repeat} | {len(result['labels'])} images | "
          f"{elapsed:.2f}s | Accuracy "
          f"{accuracy_score(result['labels'], result['predictions']):.4f}",
          flush=True)
    return result


def plot_results(validation, threshold, summary, first_results, class_names,
                 output_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    # Exclude sentinel threshold above 1 from plot; it is retained in CSV.
    v = validation[validation["Threshold"] <= 1]
    ax.plot(v["Threshold"], v["Accuracy"] * 100, "o-", label="Accuracy")
    ax.plot(v["Threshold"], v["Macro_F1"] * 100, "s-", label="Macro F1")
    ax.plot(v["Threshold"], v["ResNet_Usage"] * 100, "^-", label="ResNet usage")
    ax.axvline(min(threshold, 1), color="black", linestyle="--",
               label=f"Selected threshold ({threshold:.4f})")
    ax.set(xlabel="Confidence threshold", ylabel="Percentage (%)",
           title="EuroSAT: validation threshold sensitivity")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "validation_threshold_sensitivity.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(summary["Model"], summary["Accuracy"] * 100)
    axes[0].set(ylabel="Test accuracy (%)", title="Classification performance", ylim=(0, 100))
    axes[1].bar(summary["Model"], summary["Median_ms_per_image"])
    axes[1].set(ylabel="Milliseconds per image", title="End-to-end inference time")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_and_inference_time.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    for method, ax in zip(METHODS, axes.flat):
        r = first_results[method]
        cm = confusion_matrix(r["labels"], r["predictions"],
                              labels=np.arange(len(class_names)))
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
            ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
        )
        ax.set_title(method)
    fig.tight_layout()
    fig.savefig(output_dir / "test_confusion_matrices.png", dpi=300)
    plt.close(fig)


def run_experiment(small, resnet, val_loader, test_loader, device, class_names,
                   output_dir="results/adaptive_evaluation", repeats=3,
                   accuracy_tolerance=0.01):
    """
    Evaluate frozen trained models. Set repeats=1 for a trial run.
    Use deterministic, unshuffled, non-dropping validation and test loaders.
    Accuracy tolerance is an absolute fraction: 0.01 = one percentage point.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    if not 0 <= accuracy_tolerance <= 1:
        raise ValueError("accuracy_tolerance must be between 0 and 1.")
    if len(class_names) != 10:
        raise ValueError("Expected EuroSAT's ten class names in dataset index order.")
    if val_loader is test_loader:
        raise ValueError("Validation and test loaders must be distinct.")
    for name, loader in (("validation", val_loader), ("test", test_loader)):
        if getattr(loader, "drop_last", False):
            raise ValueError(f"{name} loader must not drop the final batch.")
        if not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
            raise ValueError(f"{name} loader must use sequential sampling (shuffle=False).")

    device = torch.device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    small.to(device).eval()
    resnet.to(device).eval()

    print(f"Device: {device}\nValidation samples: {len(val_loader.dataset)}"
          f"\nTest samples: {len(test_loader.dataset)}", flush=True)

    # 1. Tune threshold exclusively on validation data.
    val_y, val_cnn, val_rn, val_conf = get_validation_predictions(
        small, resnet, val_loader, device
    )
    if len(val_y) != len(val_loader.dataset):
        raise ValueError("Validation loader did not cover every sample.")
    threshold, validation, rn_val_accuracy = select_threshold(
        val_y, val_cnn, val_rn, val_conf, accuracy_tolerance
    )
    validation.to_csv(output_dir / "validation_threshold_results.csv", index=False)
    print("\n=== Validation threshold search ===")
    print(validation.round(4).to_string(index=False))
    print(f"ResNet validation accuracy: {rn_val_accuracy:.4f}")
    print(f"Locked threshold: {threshold:.6f}", flush=True)
    if threshold > 1:
        print("No selective routing threshold met the accuracy target; all images are routed.", flush=True)
    pd.DataFrame([{"Selected_Threshold": threshold,
                   "Accuracy_Tolerance": accuracy_tolerance,
                   "ResNet_Validation_Accuracy": rn_val_accuracy}]).to_csv(
        output_dir / "selected_threshold.csv", index=False
    )

    # 2. Final evaluation with fixed threshold: actual conditional execution.
    # Rotate evaluation order across timed passes to reduce order bias.
    first_results, timing_rows = {}, []
    print("\n=== Independent test evaluation ===", flush=True)
    for repeat in range(repeats):
        offset = repeat % len(METHODS)
        order = METHODS[offset:] + METHODS[:offset]
        for method in order:
            r = evaluate_method(method, small, resnet, test_loader, device,
                                threshold, repeat + 1)
            if len(r["labels"]) != len(test_loader.dataset):
                raise ValueError("Test loader did not cover every sample.")
            if repeat == 0:
                first_results[method] = r
            else:
                if not np.array_equal(first_results[method]["labels"], r["labels"]):
                    raise ValueError("Test ordering changed across repeats.")
            timing_rows.append({
                "Model": method,
                "Repeat": repeat + 1,
                "Elapsed_seconds": r["elapsed"],
                "ms_per_image": r["elapsed"] * 1000 / len(r["labels"]),
            })

    timings = pd.DataFrame(timing_rows)
    timings.to_csv(output_dir / "timing_repeats.csv", index=False)

    reference_labels = first_results["Small CNN"]["labels"]
    rows = []
    for method in METHODS:
        r = first_results[method]
        if not np.array_equal(r["labels"], reference_labels):
            raise ValueError("Test ordering differs across methods.")
        t = timings[timings["Model"] == method]
        rows.append({
            "Model": method,
            **metrics(r["labels"], r["predictions"]),
            "ECE": expected_calibration_error(r["labels"], r["predictions"], r["confidence"]),
            "CNN_Evaluated_Fraction": float(method != "ResNet-18"),
            "ResNet_Usage": float(r["routed"].mean()),
            "Median_seconds": float(t["Elapsed_seconds"].median()),
            "Median_ms_per_image": float(t["ms_per_image"].median()),
            "Std_ms_per_image": float(t["ms_per_image"].std(ddof=0)),
        })

        report = classification_report(
            r["labels"], r["predictions"], labels=np.arange(len(class_names)),
            target_names=class_names, output_dict=True, zero_division=0
        )
        slug = method.lower().replace(" ", "_").replace("-", "_")
        pd.DataFrame(report).transpose().to_csv(output_dir / f"{slug}_classification_report.csv")

    summary = pd.DataFrame(rows)
    baseline_time = summary.loc[summary["Model"] == "ResNet-18", "Median_seconds"].iloc[0]
    summary["Speedup_vs_ResNet"] = baseline_time / summary["Median_seconds"]
    summary.to_csv(output_dir / "test_model_comparison.csv", index=False)

    # 3. Investigate which land-cover classes require ResNet most frequently.
    adaptive = first_results["Adaptive"]
    per_class = []
    for index, name in enumerate(class_names):
        mask = reference_labels == index
        n = int(mask.sum())
        if n == 0:
            continue
        row = {
            "Class": name,
            "Test_Samples": n,
            "CNN_Acceptance": float((~adaptive["routed"][mask]).mean()),
            "ResNet_Usage": float(adaptive["routed"][mask].mean()),
        }
        for method in METHODS:
            row[f"{method}_Recall"] = float(
                (first_results[method]["predictions"][mask] == index).mean()
            )
        per_class.append(row)

    routing_table = pd.DataFrame(per_class)
    routing_table.to_csv(output_dir / "class_specific_routing.csv", index=False)

    # Per-image outputs for paired error analysis.
    predictions = pd.DataFrame({"True_Label": reference_labels})
    for method in METHODS:
        predictions[f"{method}_Prediction"] = first_results[method]["predictions"]
        predictions[f"{method}_Confidence"] = first_results[method]["confidence"]
    predictions["Adaptive_Used_ResNet"] = adaptive["routed"]
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    plot_results(validation, threshold, summary, first_results, class_names, output_dir)

    print("\n=== Final test comparison ===")
    print(summary.round(4).to_string(index=False))
    print("\n=== Class-specific routing ===")
    print(routing_table.round(4).to_string(index=False))
    print(f"\nResults saved to: {output_dir.resolve()}", flush=True)
    return summary, validation, routing_table



# ============================================================
# STANDALONE DATA AND CHECKPOINT LOADING
# ============================================================

import argparse
import ast
import inspect
import __future__
from collections.abc import Mapping
import math


def resolve_project_dir(requested):
    if requested is not None:
        root = Path(requested).expanduser().resolve()
    else:
        candidates = [
            Path.home() / "Documents" / "ESS5480_Project",
            Path.cwd(),
            Path(__file__).resolve().parent,
        ]
        root = next(
            (p for p in candidates if (p / "EuroSAT_RGB").is_dir()
             and (p / "splits").is_dir() and (p / "models").is_dir()),
            candidates[0],
        )
    for folder in ("EuroSAT_RGB", "splits", "models"):
        if not (root / folder).is_dir():
            raise FileNotFoundError(
                f"Missing directory: {root / folder}\n"
                "Specify your actual project directory with --project-dir."
            )
    return root


def make_data_loaders(root, batch_size):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader, Subset

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    dataset = datasets.ImageFolder(root / "EuroSAT_RGB", transform=transform)
    if len(dataset) != 27000 or len(dataset.classes) != 10:
        raise ValueError(
            f"Expected 27,000 EuroSAT RGB images and 10 classes; "
            f"found {len(dataset)} images and {len(dataset.classes)} classes."
        )

    image_lookup = {Path(path).name: i for i, (path, _) in enumerate(dataset.samples)}
    if len(image_lookup) != len(dataset):
        raise ValueError("Dataset contains duplicate image filenames.")

    def read_split(name):
        path = root / "splits" / f"eurosat-{name}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing original TorchGeo split: {path}")
        names = [Path(line.strip()).name for line in path.read_text().splitlines()
                 if line.strip()]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate filenames in {path}")
        return set(names)

    train, val, test = (read_split(name) for name in ("train", "val", "test"))
    if (len(train), len(val), len(test)) != (16200, 5400, 5400):
        raise ValueError("Expected the original 16,200 / 5,400 / 5,400 partitions.")
    if train & val or train & test or val & test:
        raise ValueError("The splits overlap.")
    if train | val | test != set(image_lookup):
        raise ValueError("The split filenames do not exactly match the dataset.")

    def loader(names):
        indices = sorted(image_lookup[name] for name in names)
        return DataLoader(
            Subset(dataset, indices), batch_size=batch_size,
            shuffle=False, num_workers=0, drop_last=False
        )

    print("Verified original EuroSAT 60/20/20 partitions.")
    print("Classes (checkpoint index order):", dataset.classes)
    return dataset, loader(val), loader(test)


def read_state_dict(checkpoint):
    # Only load tensor weights; never unpickle an arbitrary full model object.
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise TypeError(f"{checkpoint}: expected a saved model.state_dict().")
    for key in ("model_state_dict", "state_dict", "model"):
        if key in raw and isinstance(raw[key], Mapping):
            raw = raw[key]
            break
    if not raw or not all(isinstance(k, str) and torch.is_tensor(v)
                          for k, v in raw.items()):
        raise TypeError(f"{checkpoint}: could not identify a tensor state_dict.")
    if all(k.startswith("module.") for k in raw):
        raw = {k[len("module."):]: v for k, v in raw.items()}
    return raw


def resolve_cnn_source(root, requested):
    if requested is not None:
        path = Path(requested).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Small CNN source not found: {path}")
        return path

    # This filename is from the earlier EuroSAT Small CNN training workflow.
    locations = [Path.cwd(), root, root / "scripts",
                 Path(__file__).resolve().parent]
    candidates = list(dict.fromkeys(
        (folder / "EuroSAT_SmallCNN_WandB.py").resolve()
        for folder in locations
        if (folder / "EuroSAT_SmallCNN_WandB.py").is_file()
    ))
    if len(candidates) == 1:
        return candidates[0]

    # Look for local architecture sources, but do not silently select an
    # alternative architecture if its provenance has not been confirmed.
    local_py = sorted(set(
        str(p.resolve()) for folder in locations if folder.is_dir()
        for p in folder.glob("*.py")
        if p.resolve() != Path(__file__).resolve()
        and ("cnn" in p.name.lower() or "eval" in p.name.lower())
    ))
    listing = "\n".join(f"  {name}" for name in local_py) or "  (none found)"
    raise FileNotFoundError(
        "Cannot uniquely locate the original Small CNN training script.\n"
        "Use --cnn-source with the Python file that trained your checkpoint.\n"
        f"Possible local files:\n{listing}"
    )


def extract_model_classes(source):
    """
    Extract class definitions and literal constants from the original Python
    source. Do not import or run the entire training script (it may train
    immediately at import time). Use only a trusted local source file.
    """
    import torch.nn as nn
    import torch.nn.functional as F
    import typing

    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    namespace = {
        "__name__": "original_cnn_architecture",
        "torch": torch, "nn": nn, "F": F, "np": np, "math": math,
        "typing": typing, "Tensor": torch.Tensor, "Path": Path,
        "Optional": typing.Optional, "Tuple": typing.Tuple,
        "List": typing.List, "Dict": typing.Dict,
    }

    # Import only model-related PyTorch, torchvision, typing and math imports.
    allowed = {"torch", "torchvision", "typing", "math", "numpy", "collections"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in allowed:
                    module = ast.Module(body=[ast.Import(names=[alias])], type_ignores=[])
                    exec(compile(ast.fix_missing_locations(module), str(source), "exec"),
                         namespace)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").split(".")[0] in allowed:
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             str(source), "exec"), namespace)

    # Capture literal architecture hyperparameters without running setup code.
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    namespace[target.id] = value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                try:
                    namespace[node.target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass

    # Definitions only: do not run any top-level training/data loading.
    defs = [node for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    if not defs:
        raise ValueError(f"No model class/functions found in {source}")
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(source), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)

    classes = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            obj = namespace.get(node.name)
            if inspect.isclass(obj) and issubclass(obj, nn.Module):
                classes[node.name] = obj

    if not classes:
        raise ValueError(
            f"No top-level torch.nn.Module subclass found in {source}. "
            "Provide the source containing the original Small CNN class."
        )
    return classes


def instantiate_candidate(cls, num_classes):
    sig = inspect.signature(cls)
    kwargs = {}
    for name in ("num_classes", "n_classes", "num_labels", "n_labels", "num_outputs", "out_classes"):
        if name in sig.parameters:
            kwargs[name] = num_classes
            break
    return cls(**kwargs)


def load_small_cnn(root, source, checkpoint_arg, class_arg, num_classes):
    classes = extract_model_classes(source)
    if class_arg is not None:
        if class_arg not in classes:
            raise ValueError(
                f"Class {class_arg!r} absent from source. Available: {list(classes)}"
            )
        classes = {class_arg: classes[class_arg]}

    if checkpoint_arg is not None:
        checkpoints = [Path(checkpoint_arg).expanduser().resolve()]
    else:
        model_dir = root / "models"
        checkpoints = sorted(set(
            path for ext in ("*.pth", "*.pt")
            for path in model_dir.glob(ext)
            if "resnet" not in path.name.lower()
        ))
        if not checkpoints:
            raise FileNotFoundError(
                f"No candidate Small CNN checkpoint in {model_dir}. "
                "Provide --cnn-checkpoint."
            )

    matches, errors = [], []
    for checkpoint in checkpoints:
        try:
            state = read_state_dict(checkpoint)
        except Exception as error:
            errors.append(f"{checkpoint.name}: {error}")
            continue
        for class_name, cls in classes.items():
            try:
                candidate = instantiate_candidate(cls, num_classes)
                # Strict loading verifies all parameter names and dimensions.
                candidate.load_state_dict(state, strict=True)
                candidate.eval()
                with torch.inference_mode():
                    output = candidate(torch.zeros(2, 3, 64, 64))
                if not torch.is_tensor(output) or tuple(output.shape) != (2, num_classes):
                    raise ValueError(f"Expected logits with shape (2, {num_classes}).")
                matches.append((class_name, checkpoint, candidate))
            except Exception as error:
                errors.append(f"{class_name} / {checkpoint.name}: {error}")

    if not matches:
        details = "\n".join(f"  {error}" for error in errors[:12])
        raise RuntimeError(
            "None of the original model classes could strictly load a checkpoint.\n"
            f"{details}\n"
            "Use --cnn-source, --cnn-class and --cnn-checkpoint to identify "
            "the original trained Small CNN. Do not modify the architecture."
        )
    if len(matches) != 1:
        details = "\n".join(f"  {name}: {path}" for name, path, _ in matches)
        raise RuntimeError(
            f"Multiple compatible checkpoints/classes:\n{details}\n"
            "Specify --cnn-checkpoint and, if needed, --cnn-class to identify "
            "the exact best-validation-loss checkpoint used previously."
        )
    class_name, checkpoint, cnn = matches[0]
    print(f"Small CNN source: {source}")
    print(f"Small CNN class: {class_name}")
    print(f"Small CNN checkpoint: {checkpoint}")
    print("Strict weight loading and 64x64 forward shape: PASS")
    return cnn, class_name, checkpoint


def load_resnet(root, requested, num_classes):
    import torch.nn as nn
    from torchvision import models

    path = (Path(requested).expanduser().resolve() if requested
            else root / "models" / "resnet18_best.pth")
    # No ImageNet download: the existing checkpoint contains all weights.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(read_state_dict(path), strict=True)
    model.eval()
    print(f"ResNet-18 checkpoint: {path}")
    return model, path


def main():
    parser = argparse.ArgumentParser(
        description="Standalone confidence-guided EuroSAT model evaluation."
    )
    parser.add_argument("--project-dir", help="Directory with EuroSAT_RGB, splits, models")
    parser.add_argument("--cnn-source", help="Original Small CNN training/evaluation Python file")
    parser.add_argument("--cnn-checkpoint", help="Exact Small CNN best checkpoint (.pth/.pt)")
    parser.add_argument("--cnn-class", help="Exact original Small CNN class name if ambiguous")
    parser.add_argument("--resnet-checkpoint", help="Override models/resnet18_best.pth")
    parser.add_argument("--output-dir", help="Results directory (default: project/results/adaptive_evaluation)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--accuracy-tolerance", type=float, default=0.01)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    if args.batch_size < 1 or args.repeats < 1:
        parser.error("batch size and repeats must be >= 1.")
    if not 0 <= args.accuracy_tolerance <= 1:
        parser.error("accuracy tolerance must be between 0 and 1.")

    device = torch.device(
        ("mps" if torch.backends.mps.is_available() else
         "cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    root = resolve_project_dir(args.project_dir)
    source = resolve_cnn_source(root, args.cnn_source)
    dataset, val_loader, test_loader = make_data_loaders(root, args.batch_size)
    small, class_name, cnn_path = load_small_cnn(
        root, source, args.cnn_checkpoint, args.cnn_class, len(dataset.classes)
    )
    resnet, rn_path = load_resnet(root, args.resnet_checkpoint, len(dataset.classes))
    output_dir = (Path(args.output_dir).expanduser().resolve() if args.output_dir
                  else root / "results" / "adaptive_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "Project_Directory": str(root),
        "Small_CNN_Source": str(source),
        "Small_CNN_Class": class_name,
        "Small_CNN_Checkpoint": str(cnn_path),
        "ResNet_Checkpoint": str(rn_path),
        "Device": str(device),
        "Batch_Size": args.batch_size,
        "Timing_Repeats": args.repeats,
        "Accuracy_Tolerance": args.accuracy_tolerance,
        "Small_CNN_Parameters": sum(p.numel() for p in small.parameters()),
        "ResNet_Parameters": sum(p.numel() for p in resnet.parameters()),
        "Class_Order": " | ".join(dataset.classes),
    }]).to_csv(output_dir / "experiment_configuration.csv", index=False)

    run_experiment(
        small, resnet, val_loader, test_loader, device, dataset.classes,
        output_dir=output_dir, repeats=args.repeats,
        accuracy_tolerance=args.accuracy_tolerance,
    )


if __name__ == "__main__":
    main()
