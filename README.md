# ANN Regularization and Overfitting

An empirical deep learning project focused on understanding optimization failures, diagnosing severe overfitting, and evaluating regularization techniques in Artificial Neural Networks (ANNs).

The project follows the complete journey, through severe overfitting, to a well-regularized model capable of strong generalization on unseen data.

---

## Project Overview

Deep neural networks possess tremendous learning capacity. While this allows them to model complex patterns, it also makes them vulnerable to:

- Optimization failures
- Numerical instability
- Severe overfitting
- Poor generalization

This project systematically investigates these problems and demonstrates how different regularization strategies affect training behavior and model performance.

---

## Dataset

### Fashion-MNIST

Fashion-MNIST is a 10-class image classification dataset containing grayscale images of clothing items.

| Property | Value |
|-----------|-----------|
| Classes | 10 |
| Image Size | 28 × 28 |
| Input Features | 784 |
| Training Samples | 60,000 |
| Test Samples | 10,000 |
| Problem Type | Multi-Class Classification |

---

## Objectives

- Investigate ANN training failures.
- Intentionally create severe overfitting.
- Measure train-validation generalization gaps.
- Benchmark Dropout, L1, and L2 regularization.
- Compare loss functions.
- Compare Adam and SGD optimizers.
- Build a highly generalized ANN architecture.

---

# Phase 1 — Diagnosing Training Failures

## Experiment 1: Intentional Overfitting

After stabilizing optimization, all regularization techniques were removed.

The network was intentionally oversized to encourage memorization.

### Observations

- Training accuracy approached 98–100%.
- Validation accuracy saturated around 78%.
- Validation loss diverged despite continued training improvement.
- A large generalization gap emerged.

### Result

| Metric | Value |
|----------|----------|
| Training Accuracy | ~98% |
| Validation Accuracy | ~78% |
| Generalization Gap | ~20% |

This experiment established the baseline overfitting problem.

---

# Phase 2 — Regularization Benchmarking

## Dropout Regularization

Dropout randomly disables neurons during training to prevent feature co-adaptation.

### Dropout = 0.4

Results:

- Validation accuracy improved significantly
- Better balance between learning capacity and regularization

| Metric | Value |
|----------|----------|
| Validation Accuracy | ~81% |

### Key Insight

Excessive dropout can be as harmful as no regularization at all.

---

## L1 Regularization (Lasso)

L1 regularization promotes sparse weight matrices by forcing many parameters toward zero.

### Initial Attempt

A large L1 penalty removed too much network capacity.

| Metric | Value |
|----------|----------|
| Training Accuracy | ~20% |

### Tuned Configuration

Reducing the penalty restored learning.

| Metric | Value |
|----------|----------|
| Training Accuracy | ~98% |
| Validation Accuracy | ~80–81% |

### Key Insight

L1 effectively reduces complexity but can become destructive if applied too aggressively.

---

## L2 Regularization (Ridge)

L2 regularization constrains weight magnitudes without aggressively eliminating parameters.

### Results

| Metric | Value |
|----------|----------|
| Validation Accuracy | 82.83% |

### Key Insight

L2 produced the most stable training dynamics and outperformed L1 regularization.

---

# Phase 3 — Combined Peak Model

The best-performing model combined:

- Dropout = 0.4
- L2 Regularization = 0.001
- Early Stopping

```python
EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)
```

### Best Result

| Metric | Value |
|----------|----------|
| Validation Accuracy | ~83% |

### Key Insight

Combining multiple regularization methods produced the strongest generalization performance.

---

# Loss Function Benchmark

## Results

| Loss Function | Validation Accuracy |
|---------------|----------------------|
| Sparse Categorical Crossentropy | 82.17% |
| Categorical Crossentropy | 82.00% |
| Categorical Hinge Loss | 81.15% |

---

## Sparse Categorical Crossentropy

### Characteristics

- Stable optimization
- Smooth convergence
- No one-hot encoding required

### Result

```text
82.17%
```

---

## Categorical Crossentropy

### Characteristics

- Equivalent objective function
- Requires one-hot encoded labels

### Result

```text
81.50%
```

---

## Categorical Hinge Loss

### Initial Result

```text
10%
```

The model completely failed because:

- Labels were integer encoded
- Softmax output conflicted with hinge loss assumptions

### Fix

- One-hot encoded labels
- Linear output layer

### Final Result

```text
81%
```

### Observation

Hinge loss produced:

- Piecewise optimization behavior
- Sharp early transitions
- Very small final loss values due to margin optimization

---

# Optimizer Benchmark

## Adam Optimizer

### Advantages

- Adaptive learning rates
- Momentum-based updates
- Faster convergence

### Performance

```text
81–83%
```

---

## SGD Optimizer

### Performance

```text
8–24% lower accuracy
```

### Observation

SGD frequently stalled in flat optimization regions and struggled to escape poor local trajectories.

The effect was especially severe when paired with Hinge Loss.

---

# Final Optimized Architecture

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2

model = Sequential([

    Dense(
        512,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    Dropout(0.4),

    Dense(
        256,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    Dropout(0.4),

    Dense(
        128,
        activation="relu",
        kernel_regularizer=l2(0.001)
    ),

    Dense(
        10,
        activation="softmax",
        kernel_regularizer=l2(0.001)
    )
])
```

### Training Configuration

```python
optimizer = "adam"

loss = "sparse_categorical_crossentropy"

EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)
```

---

# Results Summary

| Experiment | Validation Accuracy |
|------------|--------------------|
| No Regularization | ~78% |
| Dropout (0.4) | ~81% |
| L1 Regularization | ~80–81% |
| L2 Regularization | 82.83% |
| Combined Model | ~83% |

---

# Key Takeaways

- High-capacity neural networks can severely overfit despite excellent training accuracy.
- Validation loss is often a stronger indicator of overfitting than validation accuracy.
- Excessive dropout can cause underfitting.
- L1 regularization promotes sparsity but requires careful tuning.
- L2 regularization consistently improved generalization.
- Combining regularization methods produced the strongest performance.
- Adam significantly outperformed standard SGD.
- Proper regularization reduced the generalization gap while improving validation accuracy.

---

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn

---

## Repository Structure

```text
ANN-Regularization-and-Overfitting/
│
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── loss_function_analysis.ipynb
│   ├── regularization_experiments.ipynb
│
├── plots/
│   ├── Regularization_Loss_Curves/
│   ├── Loss_curves/
│
├── req.txt
├── README.md
└── RETROSPECTIVE.md
```

---

## Author

**Shivansh Pandey**

A hands-on deep learning project exploring optimization dynamics, overfitting behavior, and regularization strategies in Artificial Neural Networks.
