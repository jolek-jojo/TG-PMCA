[English](README.md) | [简体中文](README_zh-CN.md)

---

# TG-PMCA: Transformer-Guided Progressive Masked Convolutional Attention Network

This repository contains the official PyTorch implementation for the paper **"Transformer-Guided Progressive Masked Convolutional Attention Network for Single Image Super-Resolution"** (currently under review for *Computational Visual Media (CVMJ)*).

## 📖 Introduction

TG-PMCA introduces a hybrid architecture that seamlessly integrates the local feature extraction capabilities of Convolutional Neural Networks (CNNs) with the global long-range dependency modeling of Transformers. By proposing advanced attention mechanisms, this project addresses the challenges of feature redundancy and insufficient fusion, preventing them from impeding effective feature fusion in single-image super-resolution (SISR) tasks.

### Key Contributions
* **TGCB (Transformer-Guided Convolutional Block):** Effectively combines the long-range modeling of Transformers with the translation invariance of convolutions.
* **PMCA (Progressive Masked Convolutional Attention):** A progressive masking mechanism designed to accurately focus on high-frequency details and critical image structures.
* **Versatility:** Evaluated extensively on standard benchmarks.

---

## 🏗️ Network Architecture

![Network Architecture](/figs/model.png)

---

## 🛠️ Prerequisites and Installation

* **Operating System:** Linux / Windows
* **Hardware:** NVIDIA GPU with > 12GB VRAM (Trained and optimized on RTX 4090)
* **Framework:** PyTorch >= 1.12, CUDA >= 11.x

### Setup

```bash
# Clone the repository
git clone [https://github.com/jolek-jojo/TG-PMCA.git](https://github.com/YourUsername/TG-PMCA.git)
cd TG-PMCA

# Install dependencies
pip install -r requirements.txt
```

### 🧪 Testing
To evaluate the pre-trained model and calculate the PSNR/SSIM metrics, run the following command:

```bash
python test.py -opt options/test/test_TG_PMCA_x4.yml
```