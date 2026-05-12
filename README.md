# Minimal GPT-Style Transformer Implemented From First Principles

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Architecture](https://img.shields.io/badge/Architecture-Decoder--Only%20Transformer-green)
![Status](https://img.shields.io/badge/Status-Experimental-orange)
![Research](https://img.shields.io/badge/Focus-Transformer%20Interpretability-purple)
![Implementation](https://img.shields.io/badge/Built%20With-Pure%20Python-red)

---

# TinyTransformer

TinyTransformer is a research-oriented implementation of a decoder-only Transformer architecture inspired by GPT-style autoregressive language models.

The project reconstructs the complete transformer inference pipeline entirely from first principles in pure Python without relying on:
- PyTorch
- TensorFlow
- NumPy
- automatic differentiation engines
- external tensor libraries

TinyTransformer was developed to expose and study the computational primitives underlying modern Large Language Models (LLMs) through a transparent and modular implementation of transformer internals.

The repository focuses on:
- transformer interpretability
- autoregressive sequence modeling
- attention mechanics
- architectural transparency
- modular experimentation
- educational and research accessibility

---

# Why TinyTransformer Exists

Modern transformer frameworks abstract away critical architectural details behind highly optimized kernels and high-level APIs.

TinyTransformer was built to:
- demystify transformer internals
- expose attention computations explicitly
- study autoregressive generation mechanics
- provide a lightweight transformer experimentation platform
- understand the mathematical foundations of GPT-style systems

The goal is not production-scale performance.

The goal is understanding.

---

# Architecture Overview

The model follows a standard decoder-only transformer pipeline:

![TinyTransformer Architecture](assets/architecture.png)

---

# Core Features

## 1. Decoder-Only Transformer Architecture
Implements a GPT-style autoregressive transformer stack using:
- residual transformer blocks
- pre-layer normalization
- causal attention masking
- feed-forward projection layers

---

## 2. Causal Multi-Head Self-Attention
Implements scaled dot-product attention with explicit causal masking to prevent future-token information leakage during autoregressive generation.

### Attention Formulation

```text
Attention(Q, K, V) = softmax((QKᵀ) / √dₖ)V
```
where:
- Q = Query matrix
- K = Key matrix
- V = Value matrix
- dₖ = key dimensionality

Causal masking is applied during decoding to prevent future-token information leakage in autoregressive generation.

---

## 3. Manual Tensor Operations

Core tensor operations are implemented manually in pure Python:
- matrix multiplication
- transpose
- softmax
- layer normalization
- GELU activation
- tensor broadcasting utilities

This exposes the internal mechanics typically hidden behind optimized deep learning frameworks.

---

## 4. Learned Token & Positional Embeddings
Supports:
- learned token embeddings
- positional embeddings
- configurable context windows

for sequential context modeling.

---

## 5. Temperature-Based Autoregressive Decoding

Supports:
- greedy decoding
- temperature sampling
- deterministic seeded generation

for controllable text generation experiments.

---

## 6. Fully Configurable Transformer Stack

Model configuration supports:
- vocabulary size
- context window
- embedding dimension
- transformer depth
- attention head count
- feed-forward dimension

---

# Model Statistics

| Hyperparameter | Value |
|---|---|
| Architecture | Decoder-Only Transformer |
| Tokenization | Character-Level |
| Context Length | 24 |
| Embedding Dimension | 32 |
| Attention Heads | 4 |
| Transformer Layers | 2 |
| Feed-Forward Dimension | 64 |
| Temperature | 0.8 |
| Random Seed | 42 |
| Execution Backend | Pure Python CPU |

---

# Project Structure

```text
tiny-transformer/
│
├── tiny_transformer/
│   ├── tiny_transformer.py
│   ├── tensor.py
│   ├── tokenizer.py
│   └── __init__.py
│
├── examples/
│   └── generate.py
│
├── tests/
│   ├── test_tensor.py
│   ├── test_tokenizer.py
│   └── test_tiny_transformer.py
│
├── assets/
│   └── architecture.png
│
├── pyproject.toml
└── README.md
```

---

# Example Usage

```python
from tiny_transformer import (
    CharacterTokenizer,
    TinyTransformer,
    TinyTransformerConfig,
)

corpus = "tiny transformers attend to tokens"

tokenizer = CharacterTokenizer.from_text(corpus)

model = TinyTransformer(
    TinyTransformerConfig(
        vocab_size=tokenizer.size,
        context_size=24,
        embedding_size=32,
        head_count=4,
        layer_count=2,
        feed_forward_size=64,
        seed=42,
    )
)

generated = model.generate(
    tokenizer.encode("tiny"),
    max_new_tokens=32,
    temperature=0.8,
)

print(tokenizer.decode(generated))
```

---

# Sample Generation


### Generation Parameters

| Parameter | Value |
|---|---|
| Temperature | 0.8 |
| Context Size | 24 |
| Layers | 2 |
| Attention Heads | 4 |
| Embedding Size | 32 |

---

# Implementation Details

Key implementation choices include:
- pre-layer normalization
- masked autoregressive attention
- residual transformer pathways
- numerically stable softmax normalization
- deterministic seeded sampling
- modular tensor abstractions
- explicit tensor shape validation

The implementation intentionally prioritizes:
- interpretability
- debuggability
- conceptual clarity
- architectural transparency

over production-scale optimization.

---

# Engineering Challenges

Key implementation challenges included:
- manually implementing stable softmax normalization
- enforcing causal masking for autoregressive decoding
- maintaining tensor shape consistency across multi-head projections
- implementing transformer residual pathways without framework abstractions
- deterministic sampling using custom RNG systems
- modularizing transformer components for extensibility

---

# Research Applications

TinyTransformer can serve as an experimental platform for:
- attention interpretability studies
- transformer efficiency research
- autoregressive decoding analysis
- lightweight language modeling experiments
- transformer architecture prototyping
- sampling behavior analysis
- educational transformer visualization systems

---

# Experimental Playground

TinyTransformer can be extended to experiment with:
- sparse attention mechanisms
- Flash Attention
- rotary positional embeddings (RoPE)
- quantized inference
- efficient transformer variants
- custom decoding strategies
- lightweight LLM architectures
- transformer visualization systems

---

# Relationship to Modern LLMs

TinyTransformer implements the core architectural principles underlying modern GPT-style systems, including:
- masked self-attention
- transformer decoder stacks
- autoregressive token prediction
- residual transformer pathways
- feed-forward projection layers

However, unlike production-scale LLMs, this implementation intentionally excludes:
- distributed training
- GPU acceleration
- KV caching
- mixed precision kernels
- billion-parameter scaling
- optimized inference runtimes

The objective is architectural understanding rather than production deployment.

---

# Performance Notes

The implementation prioritizes architectural clarity over computational efficiency.

Tensor operations are executed entirely on CPU using pure Python, making the repository suitable for:
- educational exploration
- transformer experimentation
- lightweight NLP research
- interpretability studies

rather than large-scale production inference.

---

# Built Without

TinyTransformer intentionally avoids:
- PyTorch
- TensorFlow
- NumPy
- autograd systems
- transformer libraries
- GPU-specific kernels

to maximize:
- transparency
- interpretability
- educational value
- architectural accessibility

---

# Key Learnings

Building TinyTransformer exposed several important architectural realities of transformer systems:

- attention is fundamentally matrix similarity search
- causal masking is critical for autoregressive stability
- residual pathways stabilize transformer stacks
- tensor shape management becomes increasingly complex across attention heads
- transformer architectures are conceptually elegant but implementation-heavy
- autoregressive decoding is significantly simpler than full transformer training

---

# Known Limitations

Current limitations include:
- no backpropagation or training pipeline
- CPU-only execution
- character-level tokenization
- no batching support
- quadratic attention complexity
- no optimized inference kernels

The repository is intentionally lightweight and educational.

---

# Inspired By

- Attention Is All You Need
- GPT Architecture
- nanoGPT
- minGPT
- Transformer interpretability research

---

# References

1. Vaswani et al. — Attention Is All You Need  
2. OpenAI — GPT-2 Language Models are Unsupervised Multitask Learners  
3. Andrej Karpathy — nanoGPT  
4. OpenAI — Improving Language Understanding by Generative Pre-Training  

---

# Testing & Validation

The repository includes unit tests for:
- tensor operations
- tokenizer correctness
- deterministic generation
- architectural constraints
- context validation
- tensor shape consistency

Run tests with:

```bash
python -m unittest discover tests
```

---

# Design Philosophy

TinyTransformer intentionally prioritizes:
- conceptual clarity
- modularity
- architectural transparency
- interpretability
- research accessibility

over:
- production optimization
- hardware acceleration
- framework abstractions

The repository is designed to expose the computational foundations of transformer systems as clearly as possible.

---

# Conclusion

TinyTransformer provides a compact yet architecturally faithful implementation of modern autoregressive transformer systems.

The repository is designed as:
- an educational deep dive into transformer internals
- a lightweight research experimentation platform
- a foundation for studying autoregressive language modeling
- a transparent implementation of GPT-style architectures

for researchers, students, and engineers exploring the foundations of modern LLM systems.