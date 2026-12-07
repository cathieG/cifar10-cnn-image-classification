# CIFAR-10 Image Classification with CNNs

**CSCI 680: Deep Learning**

**Project Date: October 2025**  

## Overview

This project implements a convolutional neural network (CNN) to classify images from **CIFAR-10**, a dataset of 60,000 small color images belonging to ten classes, such as airplanes, automobiles, birds, cats, and dogs.

Using PyTorch, I developed a CNN with six convolutional layers and two fully connected layers, then trained and evaluated it across **four experimental configurations**. The experiments explored how learning rate, batch size, and dropout settings relate to classification performance, using Weights & Biases to visualize training and evaluation metrics.

The best-performing experiment achieved **76.34% test accuracy** and a **macro F1 score of 0.7632**.

## Model architecture

The network uses three convolutional blocks to extract progressively higher-level image features:

| Stage | Layers | Output channels |
|---|---|---|
| Block 1 | Two 3×3 convolutions, batch normalization, ReLU, max pooling | 64 |
| Block 2 | Two 3×3 convolutions, batch normalization, ReLU, max pooling | 128 |
| Block 3 | Two 3×3 convolutions, batch normalization, ReLU, max pooling | 256 |
| Classifier | Fully connected layer (512 units), ReLU, dropout, 10-class output layer | 10 classes |

Training uses **Kaiming initialization**, cross-entropy loss, and the **Adam optimizer**, with a learning-rate decay factor of 0.9. Input images are normalized, and training-time augmentation includes random horizontal flips and rotations of up to 15 degrees. Each experiment was configured for 10 epochs.

The implementation was developed from an instructor-provided starter template and adapted for the assignment, including the network architecture, training workflow, and evaluation.

## Experiments and results

Four configurations were evaluated using test accuracy, macro-averaged precision, recall, and F1 score.

| Experiment | Learning rate | Batch size | Configured dropout | Test accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.001 | 100 | 0.2 | 71.82% | 0.7203 |
| 2 | 0.0008 | 100 | 0.2 | 74.83% | 0.7463 |
| 3 | 0.001 | 64 | 0.2 | 74.47% | 0.7436 |
| **4** | **0.001** | **100** | **0.1** | **76.34%** | **0.7632** |

All four experiments exceeded **70% test accuracy**, with Experiment 4 recording the highest test accuracy and macro F1. Complete precision, recall, and training summary values are in [`results/experiment_results.csv`](results/experiment_results.csv) and the [project report](reports/CIFAR10_CNN_Report_Oct2025.pdf).

### Experiment comparison

![Weights & Biases charts comparing the four experiments, extracted from the project report](assets/experiment_comparison_from_report.png)

*Weights & Biases visualizations from the project report, showing F1, test accuracy, training loss, and training accuracy across experiments.*

### Experiment 4

![Training loss and accuracy for Experiment 4, from the project report](assets/experiment_4_training_from_report.png)

*Training loss and accuracy for Experiment 4, as recorded in Weights & Biases.*

## Implementation note

The experiment configurations list dropout values of 0.2 or 0.1, but the submitted model defines its dropout layer as `nn.Dropout(0.3)` for every run. Therefore, the reported experiments show differences across configurations, but **cannot isolate the effect of dropout**. The original experimental configuration and recorded results are presented without attributing the observed accuracy differences to dropout.

## Project files

```text
├── notebooks/
│   └── cifar10_cnn.ipynb                  # PyTorch CNN, experiments, and evaluation
├── reports/
│   └── CIFAR10_CNN_Report_Oct2025.pdf   # Project report
├── assets/
│   ├── experiment_comparison_from_report.png
│   └── experiment_4_training_from_report.png
├── results/
│   └── experiment_results.csv           # Results reported in the PDF
├── requirements.txt
└── README.md
```

## Running the notebook

The notebook was developed in **Google Colab**, with **Weights & Biases** for experiment tracking and **Google Drive** for checkpoint storage.

1. Open [`notebooks/cifar10_cnn.ipynb`](notebooks/cifar10_cnn.ipynb) in Google Colab.
2. Install the required packages and sign in to Weights & Biases when prompted.
3. Configure the notebook's checkpoint location (`use_drive`) for your environment.
4. Set `mode = "train"` to train the four configurations; the submitted notebook is set to `"test"` to evaluate saved checkpoints.

CIFAR-10 is downloaded using `torchvision.datasets.CIFAR10`. Trained model checkpoints are not included in the repository, and the figures above document the results reported for the completed assignment.

## Report

[Read the full project report (PDF)](reports/CIFAR10_CNN_Report_Oct2025.pdf).
