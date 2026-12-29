# EuroSAT Land-Cover Classification

**Zarrin Tasneem**  
December 28, 2026  
GS/ESS 5420 A – Advanced Geospatial Information Technology  
York University

## Overview

This project investigates land use and land cover (LULC) classification using the EuroSAT RGB dataset. It compares a Small Convolutional Neural Network (CNN) trained from scratch with an ImageNet-pretrained ResNet-18 and evaluates a confidence-guided adaptive inference framework.

The adaptive framework accepts high-confidence Small CNN predictions and routes uncertain images to ResNet-18. Its objective is to reduce large-model evaluations while maintaining classification accuracy close to that of standalone ResNet-18.

The accompanying paper, *Evaluating Transfer Learning and Confidence-Guided Adaptive Inference for EuroSAT Land-Cover Classification*, also examines confidence calibration, synthetic spatial degradation, and geographic source–target evaluation. The repository scripts and Google Colab notebook implement the benchmark workflow; the additional research experiments require their corresponding separate implementations and experimental records.

## Dataset and experimental protocols

EuroSAT contains 27,000 labelled Sentinel-2 image patches representing ten land-cover classes. This project uses the RGB version: 64 × 64 pixels per patch, three channels, and a nominal 10 m spatial resolution.

The benchmark uses the predefined TorchGeo 60/20/20 split, which is used for the original benchmark and the separate Colab reproduction.

| Partition | Benchmark | Geographic source–target (My paper) |
| --- | ---: | ---: |
| Training | 16,200 | 14,524 |
| Validation | 5,400 | 3,005 |
| Source/benchmark test | 5,400 | 3,431 |
| Target test | — | 5,192 |
| **Total assigned** | **27,000** | **26,152** |
| Excluded | 0 | 848 |

The geographic protocol described in the paper reserves France as the target region, uses 50 × 50 km source blocks, and incorporates a 2 km separation criterion. The geographic partitioning and five-seed evaluation are not implemented in the supplied benchmark scripts or notebook. Filename disjointness and checksums alone do not establish geographic independence; the underlying spatial footprints and separation must also be verified.

All benchmark inputs are normalized using ImageNet channel statistics:

```text
mean: [0.485, 0.456, 0.406]
std:  [0.229, 0.224, 0.225]
```

## Models

| Model | Architecture | Trainable parameters |
| --- | --- | ---: |
| Benchmark Small CNN | Three convolutional blocks (32, 64, 128 channels); 8 × 8 feature map; 128-unit fully connected layer; 10 outputs | 1,143,242 |
| Proposed compact Small CNN (local training script) | Three convolutional blocks; adaptive average pooling to 4 × 4; 128-unit fully connected layer; dropout of 0.3; 10 outputs | 356,810 |
| Pretrained ResNet-18 | ImageNet-1K V1 initialization; fine-tuning of all layers; 10-class output layer | 11,181,642 |

**Checkpoint compatibility:** The benchmark Small CNN and the proposed compact Small CNN are different architectures. The original benchmark evaluation scripts and the training section of the Colab notebook use the 8 × 8 architecture. The current local `EUROSAT_Small_CNN.py` trains the 4 × 4 architecture instead. The separate 94,538-parameter compact CNN described in the paper's geographic experiment is another model; it is not the 356,810-parameter local implementation.

Do not overwrite or interchange these checkpoints. Use the exact architecture and checkpoint format corresponding to each experiment.

The notebook also contains a preliminary MobileNetV3-Small initialization cell. The subsequent benchmark training and checkpoint evaluation cells use the three-block Small CNN defined in the notebook, not MobileNetV3-Small. The preliminary parameter-count output therefore should not be reported as the benchmark Small CNN's parameter count.

## Benchmark results

The original results below are reported in the paper. The Colab column is the saved output of a separate training and evaluation execution on an NVIDIA Tesla T4 GPU. The original trained checkpoints and complete experimental records are required to independently reproduce the original numerical results.

| Metric | Original benchmark (My paper) | Colab reproduction |
| --- | ---: | ---: |
| Small CNN accuracy | 88.65% | 89.43% |
| ResNet-18 accuracy | 96.98% | 96.52% |
| Fixed ensemble accuracy | 96.98% | 96.96% |
| Adaptive accuracy | 96.31% | 95.85% |
| Adaptive ResNet-18 usage | 33.52% | 29.22% |
| Validation-selected threshold | 0.95 | 0.95 |
| Adaptive accuracy difference from ResNet-18 | 0.67 pp | 0.67 pp |

### Colab classification metrics

These values are from the saved adaptive evaluation outputs (all four methods evaluated on the same 5,400 benchmark test images). ECE is on a 0–1 scale.

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small CNN | 89.43% | 89.17% | 89.23% | 89.48% | 0.0338 |
| ResNet-18 | 96.52% | 96.41% | 96.42% | 96.51% | 0.0133 |
| Fixed ensemble | 96.96% | 96.92% | 96.90% | 96.96% | 0.0467 |
| Adaptive | 95.85% | 95.75% | 95.76% | 95.86% | 0.0216 |

### Inference timing

| Configuration | Original Apple MPS experiment (My paper) | Colab NVIDIA Tesla T4 |
| --- | ---: | ---: |
| Timing repetitions | 5 | 3 |
| Standalone ResNet-18 median elapsed time | 3.271 s | 4.706 s |
| Standard adaptive median elapsed time | 3.482 s | 4.107 s |
| Optimized batched adaptive median elapsed time | 1.980 s | Not implemented |
| Standard adaptive speedup vs. ResNet-18 | 0.94× | 1.15× |
| Optimized adaptive speedup vs. ResNet-18 | 1.65× | Not implemented |

The Colab standard adaptive policy evaluates ResNet-18 for 29.22% of test images (1,578 of 5,400), reducing large-model evaluations by 70.78%. Its recorded median elapsed time is approximately 12.74% lower than standalone ResNet-18.

The paper's separate optimized Apple MPS experiment reports a 39.46% decrease in median inference time. Timing depends on hardware, batch size, implementation, and measurement scope. These experiments should not be interpreted as a controlled hardware comparison.

## Repository structure

| File | Purpose |
| --- | --- |
| `EUROSAT_Data_Split.py` | Dataset checks, TorchGeo split preparation, normalization, loaders, dataset reporting |
| `EUROSAT_ResNet18.py` | ImageNet-pretrained ResNet-18 training and validation-loss checkpoint selection |
| `EUROSAT_Small_CNN.py` | Standalone training, checkpoint restoration, and testing of the proposed 356,810-parameter Small CNN |
| `EUROSAT_Final_Evaluation.py` | Original 8 × 8 benchmark Small CNN and ResNet-18 test evaluation using compatible saved weights |
| `EuroSAT_Visual_Error_Analysis.py` | Visual error analysis, confidence distributions, confusion pairs, and image-level predictions |
| `EuroSAT_test-result comparison.py` | Comparison of saved class-wise evaluation results |
| `Identify_Large_Differences.py` | Ranking of precision, recall, and F1 differences by class |
| `adaptive_evaluation.py` | Standalone evaluation of both models, their fixed ensemble, and confidence-guided routing |
| `Zarrin_Tasneem_ESS_5420_—_EuroSAT_Land_Cover_Classification.ipynb` | Colab benchmark training, testing, visual analysis, adaptive evaluation, and saved execution outputs |

The `.bak` file is a backup, not a required execution step.

## Project layout

The local scripts expect a project directory with this structure:

```text
<PROJECT_DIR>/
├── EuroSAT_RGB/
│   ├── AnnualCrop/
│   ├── Forest/
│   ├── HerbaceousVegetation/
│   ├── Highway/
│   ├── Industrial/
│   ├── Pasture/
│   ├── PermanentCrop/
│   ├── Residential/
│   ├── River/
│   └── SeaLake/
├── splits/
│   ├── eurosat-train.txt
│   ├── eurosat-val.txt
│   └── eurosat-test.txt
├── models/
│   ├── small_cnn_best.pth
│   ├── small_cnn_proposed_best.pth
│   └── resnet18_best.pth
└── results/
```

The first Small CNN checkpoint is the historical benchmark checkpoint (if available). The second is generated by the local proposed Small CNN trainer. They are not interchangeable.

Several scripts use the original macOS path `/Users/zarrintasneem/Documents/ESS5480_Project`. Update their `PROJECT_DIR` constants for your environment. The proposed Small CNN trainer defaults to `~/Documents/ESS5480_Project` and accepts command-line path overrides; `adaptive_evaluation.py` accepts `--project-dir`. The Colab notebook uses `/content/ESS5480_Project`.

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision
- NumPy, pandas, Matplotlib, Pillow, scikit-learn
- Weights & Biases (`wandb`) for experiment tracking
- tqdm (optional)

```bash
python -m pip install torch torchvision numpy pandas matplotlib pillow scikit-learn wandb tqdm
```

Select the PyTorch installation appropriate for your CPU, Apple MPS, or NVIDIA CUDA environment. Run `wandb login` before using scripts that require W&B. The local proposed Small CNN trainer supports `--no-wandb`, and the Colab notebook has a `USE_WANDB` setting.

## Prepare the EuroSAT dataset

Obtain the EuroSAT RGB dataset and arrange the ten class directories under `<PROJECT_DIR>/EuroSAT_RGB/`. Run:

```bash
python EUROSAT_Data_Split.py
```

The script verifies the 27,000-image dataset and class count; checks for duplicate filenames; obtains the predefined TorchGeo split files when needed; verifies that the splits are disjoint and cover the dataset; builds normalized PyTorch datasets and data loaders; saves example imagery; and logs dataset statistics.

The dataset check is not a spatial independence audit.

## Training and checkpoint restoration

### Benchmark experiment configuration

| Setting | Small CNN | Pretrained ResNet-18 |
| --- | --- | --- |
| Random seed | 42 | 42 |
| Epochs | 20 | 20 |
| Batch size | 32 | 32 |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.0001 |
| Loss | Cross-entropy | Cross-entropy |
| Initialization | Random | ImageNet-1K V1 |
| Checkpoint selection | Minimum validation loss | Minimum validation loss |

The configured Colab settings are listed above. The notebook notes that the historical Small CNN training hyperparameters have not been independently verified; exact reproduction requires the original records and checkpoint.

### Train ResNet-18 locally

```bash
python EUROSAT_ResNet18.py
```

The script fine-tunes all layers, selects the checkpoint with the lowest validation loss, saves the model weights to `models/resnet18_best.pth`, and exports training history and learning curves to `results/`.

### Benchmark Small CNN (original 8 × 8 architecture)

Use the Colab notebook's Small CNN training section to retrain the benchmark architecture, or use the original compatible checkpoint if available. `EUROSAT_Final_Evaluation.py` and `EuroSAT_Visual_Error_Analysis.py` reconstruct this architecture to load saved weights.

The supplied local `EUROSAT_Small_CNN.py` is **not** the original benchmark training script. A newly trained model may produce results different from those in the paper.

### Proposed compact Small CNN (local 4 × 4 architecture)

Train the separate proposed model without overwriting the original benchmark checkpoint:

```bash
python EUROSAT_Small_CNN.py --mode train \
  --data-root /path/to/project/EuroSAT_RGB \
  --splits-dir /path/to/project/splits \
  --output-dir /path/to/project/results/small_cnn \
  --checkpoint /path/to/project/models/small_cnn_proposed_best.pth \
  --epochs 20 --batch-size 32 --lr 0.001 --seed 42
```

Restore and evaluate its own compatible checkpoint:

```bash
python EUROSAT_Small_CNN.py --mode restore \
  --data-root /path/to/project/EuroSAT_RGB \
  --splits-dir /path/to/project/splits \
  --output-dir /path/to/project/results/small_cnn \
  --checkpoint /path/to/project/models/small_cnn_proposed_best.pth
```

The local trainer supports train/validation/test manifests or pre-separated dataset folders, checks the class mapping, and saves a structured checkpoint containing `model_state_dict`, class names, epoch, validation loss, and seed. Historical raw state dictionaries can only be restored by a matching model definition.

## Google Colab reproduction

Open the supplied notebook in Google Colab and select a GPU runtime, such as NVIDIA T4.

1. Install dependencies and configure W&B.
2. Choose the dataset source: automatic download, ZIP upload, Google Drive, or existing Colab folder.
3. Prepare and verify the TorchGeo partitions.
4. Select whether to train each benchmark model or restore its compatible checkpoint.
5. Run model training/restoration, held-out evaluation, visual error analysis, result comparison, and adaptive evaluation in sequence.
6. Export checkpoints, split files, training histories, figures, and results before the temporary Colab runtime ends.

The notebook retrained the benchmark models for the saved Colab execution. The saved numerical results therefore represent a separate reproduction of the benchmark methodology, not a byte-for-byte recreation of the original Apple MPS experiment.

## Evaluation

### Final benchmark test evaluation

The following scripts expect compatible benchmark Small CNN and ResNet-18 raw state-dictionary checkpoints in `models/`. Do not run them with the proposed compact checkpoint. A structured checkpoint must be correctly unpacked and the exact network architecture used before it can be evaluated.

```bash
python EUROSAT_Final_Evaluation.py
python EuroSAT_Visual_Error_Analysis.py
python "EuroSAT_test-result comparison.py"
python Identify_Large_Differences.py
```

The evaluation produces overall accuracy, class-wise precision/recall/F1, confusion matrices, directional confusion comparisons, confidence distributions, image-level predictions, representative correct and incorrect images, and timing measurements.

The visual error analysis writes to `results/visual_error_analysis/`. The comparison script writes to `results/final_test_comparison/`, and the ranking script reads the comparison CSV produced by it.

### Adaptive confidence-guided evaluation

The standalone adaptive script evaluates four methods:

1. Small CNN alone.
2. ResNet-18 alone.
3. A fixed ensemble averaging both models' softmax probabilities.
4. Confidence-guided adaptive routing.

For the benchmark architecture, use its exact model definition and compatible weights:

```bash
python adaptive_evaluation.py \
  --project-dir /path/to/project \
  --cnn-source EUROSAT_Final_Evaluation.py \
  --cnn-class SmallCNN \
  --cnn-checkpoint /path/to/project/models/small_cnn_best.pth \
  --resnet-checkpoint /path/to/project/models/resnet18_best.pth \
  --repeats 3 --accuracy-tolerance 0.01
```

For an additional experiment with the proposed compact model, use `--cnn-source EUROSAT_Small_CNN.py` and `--cnn-checkpoint /path/to/project/models/small_cnn_proposed_best.pth`, and use a separate `--output-dir` to avoid overwriting benchmark results. Do not present that experiment as a reproduction of the original benchmark.

The script extracts the trusted model class, checks checkpoint names and tensor shapes with strict loading, and verifies the output dimensions. It accepts raw weights and several structured checkpoint formats. No architecture can be recovered reliably from a filename alone.

| Option | Purpose | Default |
| --- | --- | --- |
| `--project-dir` | Project directory containing dataset, splits, and models | Auto-detected |
| `--cnn-source` | Trusted Python file defining the exact Small CNN | Auto-detected only when unambiguous |
| `--cnn-class` | Exact model class name | Optional |
| `--cnn-checkpoint` | Compatible Small CNN checkpoint | Must resolve to a unique compatible candidate if omitted |
| `--resnet-checkpoint` | Compatible ResNet-18 checkpoint | `models/resnet18_best.pth` |
| `--output-dir` | Output directory | `results/adaptive_evaluation/` |
| `--batch-size` | Test batch size | 32 |
| `--repeats` | Number of timed test passes | 3 |
| `--accuracy-tolerance` | Maximum allowed absolute validation accuracy decrease | 0.01 (one percentage point) |
| `--device` | `auto`, `mps`, `cuda`, or `cpu` | `auto` |

The threshold is selected using validation predictions only, minimizing ResNet-18 usage subject to the accuracy constraint. The selected threshold is locked before test evaluation. During adaptive testing, ResNet-18 is actually executed only on images whose Small CNN confidence falls below that threshold.

The script records predictions, routing decisions, raw top-label ECE, classification metrics, class-specific routing, and repeated timing. **ECE is a diagnostic; computing ECE is not temperature scaling or confidence calibration.**

## Device support

The scripts support Apple MPS, NVIDIA CUDA, and CPU execution. Their automatic device-selection priority can differ by script. The adaptive evaluation script allows an explicit `--device` override.

Record the accelerator, versions, batch size, model architecture, checkpoint, and timing procedure for each experiment before comparing results.

## Experiment coverage and reproducibility

| Experiment | Supplied benchmark code / Colab notebook |
| --- | --- |
| TorchGeo data preparation and integrity checks | Included |
| Benchmark Small CNN training | Colab training cells |
| Proposed compact CNN training | Separate local training script |
| Pretrained ResNet-18 training | Included |
| Held-out classification and class-wise error analysis | Included |
| Fixed probability-averaging ensemble | Included |
| Validation-only threshold selection and standard adaptive inference | Included |
| Raw confidence ECE and repeated timing | Included |
| Temperature scaling and fine threshold reselection | Separate implementation required |
| Optimized batched routing | Separate implementation required |
| Synthetic spatial degradation | Separate implementation required |
| Geographic split construction and footprint audit | Separate implementation required |
| Geographic five-seed evaluation, including scratch ResNet-18 and the 94,538-parameter model | Separate implementation required |
| Grad-CAM analysis reported in the paper | Separate implementation required |

For reproducibility:

- Keep the training, validation, and test partitions fixed across models within each protocol.
- Use training data for weight updates, validation data for checkpoint and threshold selection, and test data only for final evaluation.
- Record the random seed, exact model definition, class ordering, software and hardware versions.
- Preserve the original trained checkpoints and distinguish them from retrained checkpoints.
- Archive split files, training histories, prediction CSV files, temperature parameters where applicable, experiment configurations, and timing results.
- Do not claim exact numerical reproducibility based solely on similar results from retraining, or geographic independence based solely on filename checks.
- The original paper's additional experiments cannot be fully reproduced from the supplied benchmark scripts alone.

## Output directories

Typical output locations include:

```text
<PROJECT_DIR>/results/
├── eurosat_sample_images.png
├── resnet18_training_history.csv
├── resnet18_training_curves.png
├── final_model_comparison.csv
├── classwise_comparison.csv
├── misclassification_analysis/
├── small_cnn/
├── visual_error_analysis/
├── final_test_comparison/
└── adaptive_evaluation/
    ├── experiment_configuration.csv
    ├── selected_threshold.csv
    ├── validation_threshold_results.csv
    ├── test_model_comparison.csv
    ├── class_specific_routing.csv
    ├── test_predictions.csv
    ├── timing_repeats.csv
    ├── validation_threshold_sensitivity.png
    ├── accuracy_and_inference_time.png
    └── test_confusion_matrices.png
```

Exact output paths depend on the script and configuration used. Checkpoints are stored separately from result summaries.

## References and resources

- Helber et al. (2019), [EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification](https://arxiv.org/abs/1709.00029).
- He et al. (2016), *Deep Residual Learning for Image Recognition*.
- [EuroSAT dataset repository](https://github.com/phelber/EuroSAT)
- [TorchGeo EuroSAT split files](https://huggingface.co/datasets/torchgeo/eurosat)
- [Project GitHub repository](https://github.com/zarzar123/EuroSAT-Land-Cover-Classification)
- [Original W&B project](https://forge.coreweave.com/wandb/zarrin-tasneem-york-university/EuroSAT-CNN-Classification)
- [Colab W&B adaptive evaluation run](https://forge.coreweave.com/wandb/zarrin-tasneem-york-university/ess5420-lab2/runs/h331i8rk)
