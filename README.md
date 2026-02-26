# Encoder-Decoder Transformer from Scratch (NMT)

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

A comprehensive, ground-up implementation of the Transformer architecture for Neural Machine Translation (NMT), as introduced in the seminal paper *"Attention Is All You Need."* This project focuses on the mathematical foundations of self-attention and sequence-to-sequence modeling.



## 🏗️ Architecture & Implementation Details

This repository contains a full-stack implementation of the Seq2Seq Transformer, built to handle English-to-Italian translation.

### Core Components (`model.py`):
- **Multi-Head Attention (MHA):** Scaled dot-product attention implemented across multiple parallel heads to capture disparate linguistic dependencies.
- **Positional Encoding:** Sinusoidal embeddings providing the model with spatial awareness of token sequences.
- **Residual Connections & LayerNorm:** Implemented throughout the encoder and decoder stacks to ensure gradient stability.

### Data Pipeline (`dataset.py`):
- **BilingualDataset:** A robust PyTorch Dataset implementation for handling source-target pairs.
- **Causal Masking:** Specialized masking logic to prevent the decoder from "cheating" by looking at future tokens during training.

## 📊 Interpretability & Visualizations
Leveraging **Altair**, the `attention_visualization.ipynb` notebook provides high-fidelity heatmaps of:
- **Encoder Self-Attention:** How the model understands source context.
- **Decoder Cross-Attention:** How the model aligns source words with target generated words.



## 📂 Project Structure
- `model.py`: The core Transformer architecture (Encoder, Decoder, Attention, Embeddings).
- `dataset.py`: Logic for tokenization, sequence padding, and causal masking.
- `train.py`: Training loop, validation logic, and greedy decoding implementation.
- `config.py`: Centralized configuration for hyperparameters and file paths.

## 🎓 Acknowledgments & Attribution
This implementation was built as part of a deep-dive into Transformer architectures, following the excellent educational guidance of **Umar Jamil**. 

- **Tutorial Source:** [Umar Jamil's Transformer Implementation](https://github.com/hkproj/pytorch-transformer)
- **Original Paper:** [Attention Is All You Need (Vaswani et al.)](https://arxiv.org/abs/1706.03762)

The code in this repository represents my personal implementation, documentation, and experimentation based on these learning resources.
