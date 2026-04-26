[English](README.md) | [简体中文](README_zh-CN.md)

---

# TG-PMCA: 基于 Transformer 引导的渐进式掩码卷积注意力网络

本仓库包含了论文 **"Transformer-Guided Progressive Masked Convolutional Attention Network for Single Image Super-Resolution"** 的官方 PyTorch 实现（该论文目前正在 *Computational Visual Media (CVMJ)* 审稿中）。

## 📖 简介

TG-PMCA 提出了一种混合架构，将卷积神经网络 (CNN) 的局部特征提取能力与 Transformer 的全局长程依赖建模能力无缝结合。通过提出先进的注意力机制，本项目解决了单图像超分辨率 (SISR) 任务中特征冗余和融合不充分的问题，防止其阻碍有效的特征融合。

### 主要贡献
* **TGCB (Transformer 引导的卷积块):** 有效地将 Transformer 的长程建模能力与卷积的平移不变性相结合。
* **PMCA (渐进式掩码卷积注意力):** 一种渐进式的掩码机制，旨在准确地聚焦于高频细节和关键图像结构。
* **通用性:** 在标准的基准测试集上进行了广泛且充分的评估。

---

## 🏗️ 网络架构

![Network Architecture](/figs/model.png)

---

## 🛠️ 环境依赖与安装

* **操作系统:** Linux / Windows
* **硬件:** 显存 > 12GB 的 NVIDIA GPU (在 RTX 4090 上进行训练和优化)
* **框架:** PyTorch >= 1.12, CUDA >= 11.x

### 安装步骤

```bash
# 克隆仓库
git clone [https://github.com/jolek-jojo/TG-PMCA.git](https://github.com/YourUsername/TG-PMCA.git)
cd TG-PMCA

# 安装依赖
pip install -r requirements.txt
```

### 🧪 测试
运行以下命令以评估预训练模型并计算 PSNR/SSIM 指标：
```bash
python test.py -opt options/test/test_TG_PMCA_x4.yml
