# EuroSAT Land Cover Classification
Zarrin Tasneem

December 28, 2026

GS/ESS 5420 A - Adv. Geospatial Information Technology

This project applies deep learning to classify 64 x 64 RGB satellite images from the EuroSAT dataset into 10 land cover categories. It includes dataset preparation, model training, test set evaluation, visual error analysis, and a confidence guided comparison of a small CNN and ResNet-18.

The scripts use the original Helber/TorchGeo 60/20/20 train, development, and test partitions:

| Partition | Images |
| --- | ---: |
| Training | 16,200 |
| Validation | 5,400 |
| Test | 5,400 |
| **Total** | **27,000** |

## Models

- **Small CNN:** a three block convolutional network trained for EuroSAT classification.
- **ResNet-18:** an ImageNet pretrained ResNet-18 fine tuned on EuroSAT RGB images.
- **Adaptive evaluation:** routes low confidence Small CNN predictions to ResNet-18, while keeping confident CNN predictions unchanged.

## Project layout

The scripts expect a project directory containing the following structure:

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
│   └── resnet18_best.pth
└── results/
```

Most scripts use `/Users/zarrintasneem/Documents/ESS5480_Project` as their default project directory. Update `PROJECT_DIR` in a script or use `--project-dir` with `adaptive_evaluation.py`.

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision
- NumPy
- pandas
- Matplotlib
- Pillow
- scikit-learn
- Weights & Biases (`wandb`)
- tqdm, optional

Install the Python dependencies with:

```bash
python -m pip install torch torchvision numpy pandas matplotlib pillow scikit-learn wandb tqdm
```

PyTorch installation may vary by operating system and accelerator. Use the installation command recommended for your Python, macOS/Windows/Linux, and CUDA/MPS setup.

## Prepare the EuroSAT dataset

Place the EuroSAT RGB dataset under:

```text
<PROJECT_DIR>/EuroSAT_RGB
```

Then run:

```bash
python EUROSAT_Data_Split.py
```

This script:

- verifies that the dataset contains 27,000 RGB images and 10 classes,
- checks for duplicate filenames,
- downloads the predefined TorchGeo train/development/test split files when needed,
- verifies that all splits are disjoint and cover the complete dataset,
- creates normalized PyTorch `Subset` and `DataLoader` objects,
- saves a sample image figure, and
- logs dataset statistics to Weights & Biases.

The scripts normalize images with ImageNet statistics:

```text
mean: [0.485, 0.456, 0.406]
std:  [0.229, 0.224, 0.225]
```

Authentication is only required for scripts that log to Weights & Biases. Run `wandb login` before using them.

## Training

### Train ResNet-18

```bash
python EUROSAT_ResNet18.py
```

The ResNet-18 script:

- Uses a fixed seed of 42,
- loads ImageNet-1K V1 pretrained weights,
- fine tunes all model parameters,
- uses Adam with a learning rate of `0.0001`,
- trains for 20 epochs,
- uses cross entropy loss,
- saves the lowest validation loss checkpoint to `models/resnet18_best.pth`, and
- writes training history and curves under `results/`.

### Small CNN

`EUROSAT_Small_CNN.py` contains the test inference loop for a previously constructed Small CNN workflow. It expects the model, test loader, and device variables to already exist in that workflow.

For standalone evaluation, provide the original Small CNN training/evaluation source containing the exact architecture class to `adaptive_evaluation.py`. `EUROSAT_Final_Evaluation.py` also recreates a Small CNN architecture before loading its saved checkpoint.

## Evaluation

### Final test evaluation
After creating both saved checkpoints, run:

```bash
python EUROSAT_Final_Evaluation.py
```
This compares the Small CNN and ResNet-18 on the held-out test split and exports accuracy, per class metrics, confusion matrices, and result figures.

### Comprehensive visual error analysis
```bash
python EuroSAT_Visual_Error_Analysis.py
```

This evaluates both saved checkpoints and produces:

- per model class metrics,
- confusion matrix and pair count data,
- confidence distributions,
- class error counts,
- representative correct and incorrect predictions,
- timing and throughput information,
- a class specific performance report, and
- visual error analysis figures.

Results are written to `results/visual_error_analysis/`.

The first script creates the final model comparison and comparison figures. The second identifies classes with the largest metric differences and the lowest ResNet-18 F1 scores.

## Adaptive confidence-guided evaluation
`adaptive_evaluation.py` is the standalone benchmark for evaluating the two models and an adaptive ensemble:

```bash
python adaptive_evaluation.py \
  --project-dir /path/to/project \
  --cnn-source /path/to/original_small_cnn_source.py \
  --cnn-checkpoint /path/to/small_cnn_best.pth \
  --resnet-checkpoint /path/to/resnet18_best.pth \
  --repeats 3
```

Without `--project-dir`, the script searches:

1. `~/Documents/ESS5480_Project`,
2. the current working directory, and
3. the script's directory,

for a directory containing `EuroSAT_RGB`, `splits`, and `models`.

Key options:

| Option | Purpose | Default |
| --- | --- | --- |
| `--project-dir` | Project root containing data, splits, models, and results | Auto-detected |
| `--cnn-source` | Trusted source file defining the original Small CNN architecture | Auto-detected |
| `--cnn-class` | CNN class name, when the source contains more than one candidate | Optional |
| `--cnn-checkpoint` | Exact Small CNN checkpoint | First compatible checkpoint |
| `--resnet-checkpoint` | ResNet-18 checkpoint | `models/resnet18_best.pth` |
| `--output-dir` | Adaptive evaluation output directory | `PROJECT_DIR/results/adaptive_evaluation` |
| `--batch-size` | DataLoader batch size | 32 |
| `--repeats` | Number of timed test passes | 3 |
| `--accuracy-tolerance` | Minimum acceptable accuracy as a fraction of ResNet-18 accuracy | 0.01 |
| `--device` | `auto`, `mps`, `cuda`, or `cpu` | `auto` |

The adaptive script:
1. tunes a confidence threshold only on the validation split,
2. locks the threshold before test evaluation,
3. evaluates Small CNN, ResNet-18, averaging, and adaptive routing,
4. records test predictions and per class routing, and
5. exports benchmark, classification, routing, and visualization outputs.

## Device support
The scripts automatically select:
1. Apple MPS when it is available,
2. CUDA when it is available, and
3. CPU otherwise.

This provides native acceleration on Apple Silicon Macs and CUDA capable systems.

## Reproducibility
- The ResNet-18 training script sets NumPy and PyTorch seeds to 42.
- Training data is shuffled with a seeded generator.
- Validation and test loaders continue to be unshuffled.
- Held-out test data is reserved from training and development.
- The adaptive threshold is selected exclusively from development data.

## Output directories
Typical output locations include:
```text
<PROJECT_DIR>/results/
├── eurosat_sample_images.png
├── resnet18_training_history.csv
├── resnet18_training_curves.png
├── visual_error_analysis/
└── final_test_comparison/
```
Exact paths depend on `PROJECT_DIR` and the script used.
