import torch
from scipy.optimize import linear_sum_assignment


class MCCScore:
    """
    Computes the Mean Correlation Coefficient (MCC) after alignment via
    Hungarian algorithm (linear sum assignment).
    """

    def __call__(self, z_pred, z_true):
        return self.compute(z_pred, z_true)

    def compute(self, z_pred, z_true):
        """
        Args:
            z_pred: (N, D_pred)
            z_true: (N, D_true)
        Returns:
            mcc: Scalar
        """
        if not isinstance(z_pred, torch.Tensor):
            z_pred = torch.tensor(z_pred, dtype=torch.float32)
        if not isinstance(z_true, torch.Tensor):
            z_true = torch.tensor(z_true, dtype=torch.float32)

        device = z_pred.device
        z_true = z_true.to(device).type_as(z_pred)

        # Center data
        z_pred = z_pred - z_pred.mean(dim=0, keepdim=True)
        z_true = z_true - z_true.mean(dim=0, keepdim=True)

        # Normalize for correlation
        z_pred = z_pred / (z_pred.std(dim=0, keepdim=True) + 1e-8)
        z_true = z_true / (z_true.std(dim=0, keepdim=True) + 1e-8)

        # Compute Correlation Matrix: (D_pred, D_true)
        # C_ij = corr(z_pred_i, z_true_j)
        # Since centered and normalized, C = (X^T Y) / N
        N = z_pred.shape[0]
        corr_matrix = (z_pred.T @ z_true) / N

        # We want to match predicted factors to true factors.
        # Often D_pred >= D_true or D_pred <= D_true.
        # The metric is usually defined by matching min(D_pred, D_true) pairs
        # or assuming they are equal.
        # We use absolute correlation.

        cost_matrix = -torch.abs(corr_matrix).float().cpu().numpy()

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Sum of matched correlations
        matched_corrs = -cost_matrix[row_ind, col_ind]
        mcc = matched_corrs.mean()

        return mcc.item()


if __name__ == "__main__":
    print("Testing MCCScore...")
    mcc_metric = MCCScore()
    N, D = 1000, 5

    # Case 1: Perfect match
    z_true = torch.randn(N, D)
    z_pred = z_true.clone()
    score = mcc_metric(z_pred, z_true)
    print(f"Perfect match MCC (expect 1.0): {score:.4f}")

    # Case 2: Permutation + Negation
    perm = torch.randperm(D)
    z_pred_perm = z_true[:, perm] * -1
    score = mcc_metric(z_pred_perm, z_true)
    print(f"Permuted + Negated MCC (expect 1.0): {score:.4f}")

    # Case 3: Random
    z_rand = torch.randn(N, D)
    score = mcc_metric(z_rand, z_true)
    print(f"Random MCC (expect ~0.0): {score:.4f}")
