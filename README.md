# CIFAR-10 Image Classification: ANN vs CNN vs Transfer Learning

![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Test accuracy](https://img.shields.io/badge/best%20test%20accuracy-91.8%25-brightgreen)

A side-by-side study of three deep learning approaches to image classification, trained on the
same data on a local GPU. It covers fully connected networks, convolutional networks built from
scratch, and transfer learning with fine-tuning. The best model, a fine-tuned **MobileNetV2**, reaches
**91.8% accuracy** on the 10,000-image CIFAR-10 test set.

👉 **[Open the notebook](notebooks/cifar10_ann_cnn_transfer_learning.ipynb)** (all outputs and plots included)

![Test accuracy by model](assets/model_comparison.png)

## Results

All scores are on the official CIFAR-10 **test set**, which was never used for training or model
selection. Model selection used a separate stratified 10% validation split.

| Model | Architecture | Trainable params | Test accuracy | Time / epoch* |
|---|---|---:|---:|---:|
| ANN | 2 dense layers + dropout | 0.82 M | 37.6% | ~1 s |
| Improved ANN | 4 dense blocks + BatchNorm + dropout | 3.84 M | 58.1% | ~2.3 s |
| CNN (from scratch) | 3 conv blocks + BatchNorm + dropout | 0.36 M | 82.5% | ~5.3 s |
| MobileNetV2, frozen | ImageNet features + new head | 0.17 M | 85.5% | ~15.5 s |
| **MobileNetV2, fine-tuned** | last 6 blocks unfrozen | 1.96 M | **91.8%** | ~24.4 s |

<sub>*NVIDIA GeForce GTX 1660 Ti (6 GB), mixed precision, 45,000 training images per epoch.</sub>

**What the results show**

- **Architecture beats size.** The CNN has 10× fewer parameters than the improved ANN, yet scores
  24 points higher. Flattening an image into a vector discards the spatial structure that
  convolutions exploit.
- **More capacity does not fix the wrong inductive bias.** The improved ANN overfits (≈79% train vs
  ≈59% validation accuracy), and its learning curves show it.
- **Pre-trained features transfer.** A frozen ImageNet backbone with a 165K-parameter head beats
  the from-scratch CNN after one epoch. Fine-tuning the top of the backbone adds another 6 points.
- **Remaining errors are semantic.** Cat (F1 0.84) and dog (F1 0.86) are the hardest classes and are
  confused mostly with each other. Vehicles are the easiest (F1 ≈ 0.95).

| Fine-tuned MobileNetV2: predictions | Confusion matrix |
|---|---|
| ![Predictions](assets/predictions.png) | ![Confusion matrix](assets/confusion_matrix.png) |

## Skills demonstrated

| Area | What's in this project |
|---|---|
| **Model architectures** | MLP/ANN, CNN with conv–BN–ReLU–pool blocks, MobileNetV2 transfer learning with a custom classification head |
| **Transfer learning** | Feature extraction with a frozen backbone, then staged fine-tuning of the top blocks at a 10× lower learning rate; BatchNorm statistics kept frozen |
| **Training engineering** | Custom PyTorch training loop with **early stopping** (best-weight restore), **ReduceLROnPlateau**, **mixed-precision (fp16) training** with `GradScaler`, and a Keras-style history |
| **Regularisation** | Dropout, Batch Normalisation, data augmentation (random horizontal flips on the GPU) |
| **Evaluation** | Held-out test set separate from the validation set, stratified split, learning curves, per-class precision/recall/F1, confusion matrix, prediction visualisation |
| **Working within limited hardware** | The whole dataset stays on the GPU as `uint8` (~180 MB) and is converted to float one batch at a time. That avoids DataLoader overhead and fits a 4 GB-RAM WSL machine. Images are resized to 128×128 inside the model for MobileNetV2 |
| **Reproducibility** | Fixed seeds, pinned dependency versions, executed notebook with all outputs committed |

## Learning curves

| Improved ANN: overfits | CNN: generalises | Transfer learning: frozen → fine-tuned |
|---|---|---|
| ![](assets/improved_ann_curves.png) | ![](assets/cnn_curves.png) | ![](assets/transfer_learning_curves.png) |

The transfer-learning curves cover both stages: epochs 1–15 train only the head, then fine-tuning starts
and validation accuracy jumps from ~86% to ~92%.

## Notebook structure

1. **📦 Import Libraries**: setup, seeds, GPU check
2. **📊 Import Data**: load CIFAR-10, encode labels, check class balance
3. **🖼️ Visualization**: random sample of training images
4. **🏗️ Model Building**: train/validation/test split, reusable training utilities
   - ANN baseline → Improved ANN → CNN
5. **🧠 Transfer Learning**: frozen MobileNetV2 → fine-tuning
6. **Evaluation**: prediction grid, classification report, confusion matrix
7. **📈 Model Comparison**: accuracy table and chart, checkpoint saving, written summary

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 colour images at 32×32 in 10 classes
(airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). The split is 50,000 for
training (45,000 train + 5,000 validation here) and 10,000 for testing. Every class is perfectly balanced.

![Sample images](assets/sample_images.png)

## Run it yourself

Requires an NVIDIA GPU with CUDA for reasonable speed (it also runs on CPU, slowly). Tested on WSL2
Ubuntu with a GTX 1660 Ti. A full run takes about 25 minutes.

```bash
git clone https://github.com/shova33/cifar10-ann-cnn-transfer-learning.git
cd cifar10-ann-cnn-transfer-learning

python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

jupyter lab notebooks/cifar10_ann_cnn_transfer_learning.ipynb
```

- The dataset (~170 MB) downloads automatically to `~/data/cifar10`. Set `DATA_DIR` to use another
  location: the notebook reads `$DATA_DIR/cifar10`.
- The MobileNetV2 ImageNet weights (~14 MB) download automatically to `~/.cache/torch`.
- The best model's weights are saved to `checkpoints/` (git-ignored).

## Next steps

- Stronger augmentation (random crops, colour jitter, MixUp/CutMix) to reduce overfitting in the fine-tuning stage
- Unfreeze the full backbone with a cosine learning-rate schedule
- Compare other backbones (ResNet-50, EfficientNet, ConvNeXt) and a small vision transformer
- Ensemble the from-scratch CNN with the transfer model

## Project layout

```
.
├── notebooks/
│   └── cifar10_ann_cnn_transfer_learning.ipynb   # the full experiment, executed
├── assets/                                        # figures used in this README
├── requirements.txt
└── README.md
```
