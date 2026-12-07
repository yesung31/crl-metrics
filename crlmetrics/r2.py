import contextlib

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score


class _MLPModule(nn.Module):
    def __init__(self, in_features=1, out_features=1, hidden_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x):
        return self.net(x)


class R2Score:
    """
    Computes R^2 scores (Coefficient of Determination) to measure how well
    the learned latents can predict the true latents.
    Trains all (D_pred + 1) MLPs simultaneously in parallel on GPU/MPS.
    """

    def __init__(
        self,
        max_iter=1024,
        mode="mlp",
        device=None,
        hidden_dim=100,
        lr=0.005,
        batch_size=2048,
        patience=8,
        tol=1e-4,
    ):
        self.max_iter = max_iter
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self.tol = tol

        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self._cached_key = None
        self._cached_r2_matrix = None
        self._cached_r2_total = None

    @contextlib.contextmanager
    def _execution_context(self):
        autocast_device = self.device if self.device in ("cuda", "mps") else None
        if autocast_device:
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                torch.autocast(autocast_device, enabled=False),
            ):
                yield
        else:
            with torch.inference_mode(False), torch.enable_grad():
                yield

    def __call__(self, z_pred, z_true):
        return self.compute_matrix(z_pred, z_true)

    def _train_parallel(self, z_pred, z_true):
        cache_key = (id(z_pred), id(z_true))
        if self._cached_key == cache_key:
            return self._cached_r2_matrix, self._cached_r2_total

        if isinstance(z_pred, torch.Tensor):
            X_tensor = z_pred.detach().float()
        else:
            X_tensor = torch.from_numpy(np.asarray(z_pred, dtype=np.float32))

        if isinstance(z_true, torch.Tensor):
            Y_tensor = z_true.detach().float()
        else:
            Y_tensor = torch.from_numpy(np.asarray(z_true, dtype=np.float32))

        if X_tensor.ndim == 1:
            X_tensor = X_tensor.unsqueeze(-1)
        if Y_tensor.ndim == 1:
            Y_tensor = Y_tensor.unsqueeze(-1)

        N, d_pred = X_tensor.shape
        _, d_true = Y_tensor.shape

        if self.mode != "mlp":
            X_np = X_tensor.cpu().numpy()
            Y_np = Y_tensor.cpu().numpy()
            from sklearn.linear_model import Ridge

            r2_matrix = np.zeros((d_true, d_pred))
            for i in range(d_pred):
                reg = Ridge().fit(X_np[:, i : i + 1], Y_np)
                r2_matrix[:, i] = r2_score(
                    Y_np, reg.predict(X_np[:, i : i + 1]), multioutput="raw_values"
                )

            reg_tot = Ridge().fit(X_np, Y_np)
            r2_total = r2_score(
                Y_np, reg_tot.predict(X_np), multioutput="uniform_average"
            )
            self._cached_key = cache_key
            self._cached_r2_matrix = r2_matrix
            self._cached_r2_total = float(r2_total)
            return r2_matrix, r2_total

        with self._execution_context():
            X = X_tensor.clone().to(self.device)
            Y = Y_tensor.clone().to(self.device)

            W1_cols = nn.Parameter(
                torch.empty(d_pred, 1, self.hidden_dim, device=self.device)
            )
            b1_cols = nn.Parameter(
                torch.zeros(d_pred, 1, self.hidden_dim, device=self.device)
            )
            W2_cols = nn.Parameter(
                torch.empty(d_pred, self.hidden_dim, d_true, device=self.device)
            )
            b2_cols = nn.Parameter(torch.zeros(d_pred, 1, d_true, device=self.device))

            W1_full = nn.Parameter(
                torch.empty(d_pred, self.hidden_dim, device=self.device)
            )
            b1_full = nn.Parameter(torch.zeros(1, self.hidden_dim, device=self.device))
            W2_full = nn.Parameter(
                torch.empty(self.hidden_dim, d_true, device=self.device)
            )
            b2_full = nn.Parameter(torch.zeros(1, d_true, device=self.device))

            for w in [W1_cols, W2_cols]:
                nn.init.kaiming_uniform_(w, a=np.sqrt(5))
            nn.init.kaiming_uniform_(W1_full, a=np.sqrt(5))
            nn.init.kaiming_uniform_(W2_full, a=np.sqrt(5))

            params = [
                W1_cols,
                b1_cols,
                W2_cols,
                b2_cols,
                W1_full,
                b1_full,
                W2_full,
                b2_full,
            ]
            opt = torch.optim.Adam(params, lr=self.lr)

            bs = min(self.batch_size, N)
            num_batches = (N + bs - 1) // bs
            X_3d = X.T.unsqueeze(-1).contiguous()
            Y_3d = Y.unsqueeze(0).contiguous()

            prev_loss = float("inf")
            no_change = 0

            for _ in range(self.max_iter):
                epoch_loss_t = torch.zeros((), device=self.device)
                for b in range(num_batches):
                    s, e = b * bs, (b + 1) * bs
                    xb_cols = X_3d[:, s:e, :]
                    yb_cols = Y_3d[:, s:e, :]
                    xb_full = X[s:e]
                    yb_full = Y[s:e]

                    h_cols = torch.relu(torch.bmm(xb_cols, W1_cols) + b1_cols)
                    pred_cols = torch.bmm(h_cols, W2_cols) + b2_cols
                    loss_cols = (pred_cols - yb_cols).square().mean()

                    h_full = torch.relu(xb_full @ W1_full + b1_full)
                    pred_full = h_full @ W2_full + b2_full
                    loss_full = (pred_full - yb_full).square().mean()

                    loss = loss_cols + loss_full
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    epoch_loss_t += loss.detach()

                epoch_loss = epoch_loss_t.item() / num_batches
                if prev_loss - epoch_loss < self.tol:
                    no_change += 1
                    if no_change >= self.patience:
                        break
                else:
                    no_change = 0
                prev_loss = epoch_loss

            with torch.no_grad():
                h_cols = torch.relu(torch.bmm(X_3d, W1_cols) + b1_cols)
                pred_cols = torch.bmm(h_cols, W2_cols) + b2_cols
                h_full = torch.relu(X @ W1_full + b1_full)
                pred_full = h_full @ W2_full + b2_full

                Y_np = Y.cpu().numpy()
                pred_cols_np = pred_cols.cpu().numpy()
                pred_full_np = pred_full.cpu().numpy()

                r2_matrix = np.zeros((d_true, d_pred))
                for i in range(d_pred):
                    r2_matrix[:, i] = r2_score(
                        Y_np, pred_cols_np[i], multioutput="raw_values"
                    )

                r2_total = float(
                    r2_score(Y_np, pred_full_np, multioutput="uniform_average")
                )

        self._cached_key = cache_key
        self._cached_r2_matrix = r2_matrix
        self._cached_r2_total = r2_total
        return r2_matrix, r2_total

    def compute_matrix(self, z_pred, z_true):
        """
        Computes a matrix of pairwise R^2 scores.
        Args:
            z_pred: (N, D_pred)
            z_true: (N, D_true)
        Returns:
            r2_matrix: (D_true, D_pred)
        """
        r2_matrix, _ = self._train_parallel(z_pred, z_true)
        return r2_matrix

    def compute_total(self, z_pred, z_true):
        """
        Computes the total R^2 score of z_pred against z_true.
        Returns the average R^2 across true components.
        """
        _, r2_total = self._train_parallel(z_pred, z_true)
        return r2_total


if __name__ == "__main__":
    print("Testing R2Score matrix with MLPRegressor...")
    r2_metric = R2Score(max_iter=100)
    N, D_p, D_t = 500, 3, 2

    z_true = np.random.randn(N, D_t)
    # z_pred[:, 0] predicts z_true[:, 0]
    # z_pred[:, 1] predicts z_true[:, 1] non-linearly
    # z_pred[:, 2] is random
    z_pred = np.zeros((N, D_p))
    z_pred[:, 0] = z_true[:, 0] + 0.1 * np.random.randn(N)
    z_pred[:, 1] = np.sin(z_true[:, 1]) + 0.1 * np.random.randn(N)
    z_pred[:, 2] = np.random.randn(N)

    r2_matrix = r2_metric(z_pred, z_true)
    print("R2 Matrix (expected to have high values at [0,0] and [1,1]):")
    print(np.round(r2_matrix, 3))

    r2_total = r2_metric.compute_total(z_pred, z_true)
    print(
        f"\nR2 Total (should be high since z_pred contains enough information): {r2_total:.3f}"  # noqa: E501
    )
