# Robust Predictive mmWave Beamforming for UAV Communications via Vision-Position Fusion

Official training implementation of the proposed vision-position fusion Transformer in our IEEE Transactions on Vehicular Technology paper.

The model uses eight historical sensing frames to predict five future optimal beam indices from a 64-beam codebook. This repository contains the proposed model and its training pipeline only.

## Project structure

```text
main.py             # Training and validation
model.py            # Vision-position Transformer
data_loader.py      # PyTorch dataset
preprocess_data.py  # Scenario 23 training-window preparation
README.md           # Setup and training instructions
```

## Setup

Install PyTorch and torchvision for your CPU/CUDA environment, then install the remaining dependencies:

```bash
pip install torch torchvision pandas pillow tqdm
```

Download [DeepSense 6G Scenario 23](https://www.deepsense6g.net/scenarios/Scenarios%2020-29/scenario-23) and extract it under the repository root:

```text
scenario23_dev/
    scenario23.csv
    unit1/
    unit2/
```

The dataset is not distributed with this repository. The image encoder uses ImageNet-pretrained ResNet-18 weights, which torchvision downloads on first use if not cached.

## Data preparation

From the repository root, run:

```bash
python preprocess_data.py
```

This generates `data_windows.csv`. Each window contains eight RGB image paths, normalized GPS latitude/longitude, distance and height, and five future beam labels. The script preserves the original window-level split: 75% of windows form the training pool, with the remaining 25% reserved but not exported. Normalization and split settings are unchanged from the original implementation.

## Training

```bash
python main.py --data-csv data_windows.csv --root-dir . --epochs 30 --batch-size 16 --lr 1e-3
```

The training script splits the training pool into 80% training and 20% validation using seed 42. It reports cross-entropy loss and Top-1/3/5 accuracy, uses Adagrad and validation-loss-based learning-rate scheduling, and writes the best training-loss and validation-loss checkpoints to the automatically created `Model_log/` directory.

The defaults are eight input frames, five prediction steps, 64 beams, 224 × 224 RGB images, 128-dimensional visual features, 32-dimensional numeric features, and a two-layer Transformer with four attention heads. The numeric encoder and its four input features are retained exactly as implemented in the original training code.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{nie2026robust,
  author={Nie, Jiali and Han, Yu and Cui, Yuanhao and Jin, Shi and Wen, Chao-Kai},
  journal={IEEE Transactions on Vehicular Technology}, 
  title={Robust Predictive mmWave Beamforming for UAV Communications via Vision-Position Fusion}, 
  year={2026},
  volume={},
  number={},
  pages={1-14},
  doi={10.1109/TVT.2026.3727437}}
```
