# crl-metrics

Evaluation metrics for Causal Representation Learning (CRL) and Disentanglement:
- **MCC** (Mean Correlation Coefficient): Linear sum assignment / Hungarian matching.
- **R2 Score**: Linear and MLP-based determination coefficients.
- **DCI**: Disentanglement, Completeness, and Informativeness scores.

## Installation

### Directly via pip from GitHub

```bash
pip install git+https://github.com/yesung31/crl-metrics.git
```

### As a Git Submodule

Add this repository as a submodule to your project:

```bash
git submodule add https://github.com/yesung31/crl-metrics.git
```

Then install it in editable mode:

```bash
pip install -e ./crl-metrics
```

Alternatively, add the submodule directory to your Python path:

```python
import sys

sys.path.append("path/to/crl-metrics")
```

## Quick Start

```python
from crlmetrics import DCIScore, MCCScore, R2Score
```

### 1. MCC (Mean Correlation Coefficient)

```python
import torch
from crlmetrics import MCCScore

z_pred = torch.randn(1000, 5)
z_true = torch.randn(1000, 5)

mcc = MCCScore()
score = mcc(z_pred, z_true)
print(f"MCC: {score.item():.4f}")
```

### 2. $R^2$ Score

```python
import torch
from crlmetrics import R2Score

z_pred = torch.randn(1000, 5)
z_true = torch.randn(1000, 5)

# Linear regression mode
r2 = R2Score(mode="linear")
r2_matrix, r2_total = r2(z_pred, z_true)

# Or MLP mode
r2_mlp = R2Score(mode="mlp", hidden_dim=100)
r2_matrix, r2_total = r2_mlp(z_pred, z_true)
```

### 3. DCI (Disentanglement, Completeness, Informativeness)

```python
import numpy as np
from crlmetrics import DCIScore

z_pred = np.random.randn(1000, 5)
z_true = np.random.randn(1000, 5)

dci = DCIScore(train_percentage=0.8)
scores = dci(z_pred, z_true)

print(scores)
# {
#     'disentanglement': ...,
#     'completeness': ...,
#     'informativeness': ...,
#     'informativeness_train': ...,
#     'informativeness_test': ...
# }
```
