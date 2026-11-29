"""Automatic differentiable augmentation (AutoDA), following Yang et al. (2022).

Reimplementation of the method of Yang, Yu & Sano, "Empirical Evaluation of
Data Augmentations for Biobehavioral Time Series Data with Deep Learning"
(arXiv:2210.06701), which adapts DADA (Li et al., 2020) to time series.

The policy consists of K sub-policies with J operations each (default
K = 14, J = 2), drawn at random from the operation pool. Learnable parameters:
  - weight of each sub-policy        (K,)    -> how often it is chosen
  - probability of each operation    (K, J)  -> how often it is applied
  - magnitude of each operation      (K, J)  -> how strongly (0-1 scale)

For every training batch, one sub-policy is sampled (relaxed categorical over
the weights) and each of its operations is switched on or off (relaxed
Bernoulli over the probabilities); the whole batch gets the same choice. The
operations themselves are not differentiable, so, as in DADA and Yang et al.,
straight-through estimators pass gradients from the training loss to the
policy parameters. The parameters are trained jointly with the model, by the
same optimiser and the same training loss (no validation set).

Two gradient estimators are available:
  estimator="dada"  (original): the straight-through terms add values that are
                    constant over each input window. Batch normalisation after
                    the first convolution removes such constants, which largely
                    cancels the learning signal.
  estimator="delta" (proposed fix): the gradient flows through the actual change
                    the augmentation makes, delta = x_aug - x, which is not
                    constant. For a magnitude m, the gradient is then the
                    sensitivity of the loss to scaling delta, <dL/dx, delta> / m.

The policy is recorded after every epoch (self.history) to show how it evolves.
"""

import itertools

import numpy as np
import torch
from torch import nn
from torch.distributions import RelaxedBernoulli, RelaxedOneHotCategorical  # noqa: F401


class AutoDA(nn.Module):
    batch_level = True     # applied to whole batches in the training loop, not per sample

    def __init__(self, augmenter, n_subpolicies=14, ops_per_subpolicy=2, ops=None,
                 temperature=0.1, seed=0, estimator="dada"):
        """
        augmenter:     Augmenter for the signals in use (defines the allow-list)
        ops:           operation pool; default = all allowed single operations except identity
        seed:          fixes which sub-policies are drawn (identical for every fold)
        """
        super().__init__()
        if estimator not in ("dada", "delta"):
            raise ValueError("estimator must be 'dada' or 'delta'")
        self.augmenter = augmenter
        self.temperature = temperature
        self.estimator = estimator
        self.history = []
        pool = list(ops) if ops is not None else [o for o in augmenter.list_ops("single") if o != "identity"]
        pairs = list(itertools.combinations(pool, ops_per_subpolicy))
        pick = np.random.default_rng(seed).choice(len(pairs), size=min(n_subpolicies, len(pairs)), replace=False)
        self.sub_policies = [pairs[i] for i in sorted(pick)]
        k, j = len(self.sub_policies), ops_per_subpolicy
        self.probabilities = nn.Parameter(torch.empty(k, j))
        self.magnitudes = nn.Parameter(torch.empty(k, j))
        self.weights = nn.Parameter(torch.empty(k))
        self.reset_parameters()
        self.history = [self.operation_usage()]

    # ----------------------------------------------------------------- setup
    def reset_parameters(self):
        """Initial values of Yang et al.: probability 0.5, magnitude 0.5, weights equal."""
        with torch.no_grad():
            self.probabilities.fill_(0.5)
            self.magnitudes.fill_(0.5)
            self.weights.fill_(1e-3)

    def reseed(self, seed):
        """Called at the start of every LOSO fold: new random stream, fresh parameters."""
        self.augmenter.rng = np.random.default_rng(seed)
        self.reset_parameters()
        self.history = [self.operation_usage()]      # state before training

    # ------------------------------------------------------------- per batch
    def sample(self):
        """Choose one sub-policy and which of its operations are applied.

        Returns (k, mask, p_st, w_st): the chosen sub-policy index, a boolean
        mask of applied operations, and straight-through tensors (value 0/1,
        gradient of the relaxed sample) used in forward().
        """
        probs = self.probabilities.clamp(0.01, 0.99)
        relaxed_p = RelaxedBernoulli(self.temperature, probs=probs).rsample()
        hard_p = (relaxed_p >= 0.5).float()
        p_st = hard_p - relaxed_p.detach() + relaxed_p

        relaxed_w = RelaxedOneHotCategorical(self.temperature, logits=self.weights).rsample()
        k = int(relaxed_w.argmax())
        hard_w = torch.zeros_like(relaxed_w)
        hard_w[k] = 1.0
        w_st = hard_w - relaxed_w.detach() + relaxed_w

        mask = hard_p[k].detach().cpu().numpy().astype(bool)
        return k, mask, p_st, w_st

    def augment(self, xb, k, mask):
        """Apply the chosen operations to a batch (numpy, shape (B, C, T))."""
        if not mask.any():
            return xb
        mags = self.magnitudes.detach().clamp(0, 1)[k].cpu().numpy()
        out = np.array(xb, dtype=float, copy=True)
        for i in range(len(out)):
            x = out[i]
            for j, name in enumerate(self.sub_policies[k]):
                if mask[j]:
                    x = self.augmenter.apply(x, name, float(mags[j]))
            out[i] = x
        return out

    def forward(self, x_aug, k, mask, p_st, w_st, x_orig=None):
        """Return x_aug unchanged in value, with gradient paths to the policy.

        estimator="dada": construction of DADA / Yang et al. (constant terms).
        estimator="delta": terms built from x_orig and delta = x_aug - x_orig
                           (requires x_orig, the batch before augmentation).
        """
        if self.estimator == "delta":
            return self._forward_delta(x_aug, k, mask, p_st, w_st, x_orig)
        n_ops = len(mask)
        chosen = sum(int(b) << j for j, b in enumerate(mask))
        total = 0.0
        for kk in range(len(self.sub_policies)):
            if kk != k:
                total = total + w_st[kk]                    # value 0, gradient 1
                continue
            mixed = 0.0
            for sel in range(2 ** n_ops):
                trans_p = 1.0
                for j in range(n_ops):
                    trans_p = trans_p * (p_st[kk, j] if sel >> j & 1 else 1 - p_st[kk, j])
                if sel == chosen:
                    adds = sum((self.magnitudes[kk, j] for j in range(n_ops) if sel >> j & 1),
                               torch.zeros((), device=x_aug.device))
                    mixed = mixed + trans_p * (x_aug.detach() + adds - adds.detach())
                else:
                    mixed = mixed + trans_p                 # value 0
            total = total + w_st[kk] * mixed
        return total

    def _forward_delta(self, x_aug, k, mask, p_st, w_st, x_orig):
        if x_orig is None:
            raise ValueError("estimator='delta' needs x_orig")
        x0 = x_orig.detach()
        delta = (x_aug - x_orig).detach()
        n_ops = len(mask)
        chosen = sum(int(b) << j for j, b in enumerate(mask))
        # magnitude path: scale delta by (sum of applied magnitudes) / (its value) -> value 1
        applied = [j for j in range(n_ops) if mask[j]]
        if applied:
            m_sum = sum(self.magnitudes[k, j] for j in applied)
            scale = 1 + (m_sum - m_sum.detach()) / m_sum.detach().clamp(min=0.05)
        else:
            scale = 1.0
        aug_term = x0 + delta * scale                       # value x_aug
        total = 0.0
        for kk in range(len(self.sub_policies)):
            if kk != k:
                total = total + w_st[kk] * x0               # value 0, gradient <g, x>
                continue
            mixed = 0.0
            for sel in range(2 ** n_ops):
                trans_p = 1.0
                for j in range(n_ops):
                    trans_p = trans_p * (p_st[kk, j] if sel >> j & 1 else 1 - p_st[kk, j])
                mixed = mixed + trans_p * (aug_term if sel == chosen else x0)
            total = total + w_st[kk] * mixed
        return total

    def end_epoch(self):
        """Record the current policy (called by the training loop after each epoch)."""
        self.history.append(self.operation_usage())

    # ------------------------------------------------------------- reporting
    def learned_policy(self):
        """The learned policy as a list of dicts, sorted by sub-policy weight."""
        weights = torch.softmax(self.weights.detach(), dim=0).cpu().numpy()
        probs = self.probabilities.detach().clamp(0, 1).cpu().numpy()
        mags = self.magnitudes.detach().clamp(0, 1).cpu().numpy()
        rows = [{"ops": list(ops), "weight": float(weights[i]),
                 "probability": [float(p) for p in probs[i]],
                 "magnitude": [float(m) for m in mags[i]]}
                for i, ops in enumerate(self.sub_policies)]
        return sorted(rows, key=lambda r: -r["weight"])

    def operation_usage(self):
        """Per operation: share of batches in which it is applied, and mean magnitude."""
        weights = torch.softmax(self.weights.detach(), dim=0).cpu().numpy()
        probs = self.probabilities.detach().clamp(0, 1).cpu().numpy()
        mags = self.magnitudes.detach().clamp(0, 1).cpu().numpy()
        use, mag = {}, {}
        for i, ops in enumerate(self.sub_policies):
            for j, op in enumerate(ops):
                u = float(weights[i] * probs[i, j])
                use[op] = use.get(op, 0.0) + u
                mag[op] = mag.get(op, 0.0) + u * float(mags[i, j])
        return {op: {"use": use[op], "magnitude": mag[op] / use[op] if use[op] else 0.0} for op in use}

    def __repr__(self):
        return (f"AutoDA(K={len(self.sub_policies)}, J={len(self.sub_policies[0])}, "
                f"T={self.temperature}, estimator={self.estimator})")


def validation_hypergradient(model, auto, x_in, y_train, x_val, y_val, xi=1e-3, loss_fn=None):
    """Gradient of the VALIDATION loss with respect to the policy parameters.

    DADA / DARTS second-order approximation. The policy affects the validation
    loss only through the model weights w, after a training step on the
    augmented batch:
        w' = w - xi * dL_train(w, policy) / dw
        dL_val(w') / d policy  ~  -xi * [dL_train(w+, policy) - dL_train(w-, policy)] / (2 eps) / d policy
    with w+- = w +- eps * v and v = dL_val(w') / dw'.

    x_in must be the output of auto(...) for this batch (it carries the graph
    to the policy parameters). The model weights are restored afterwards.
    Returns one gradient tensor per policy parameter (zeros if unused).
    """
    from .loso import model_loss
    loss_fn = loss_fn or model_loss              # loss_fn(model, x, y)
    w = [p for p in model.parameters() if p.requires_grad]
    alpha = list(auto.parameters())
    g_w = torch.autograd.grad(loss_fn(model, x_in, y_train), w, retain_graph=True)
    backup = [p.detach().clone() for p in w]
    with torch.no_grad():
        for p, g in zip(w, g_w):
            p.sub_(xi * g)                                   # virtual training step
    v = torch.autograd.grad(loss_fn(model, x_val, y_val), w)
    eps = 0.01 / (torch.sqrt(sum((vi ** 2).sum() for vi in v)) + 1e-12)

    def alpha_grad(sign):
        with torch.no_grad():
            for p, b, vi in zip(w, backup, v):
                p.copy_(b + sign * eps * vi)
        return torch.autograd.grad(loss_fn(model, x_in, y_train), alpha, retain_graph=True, allow_unused=True)

    g_plus, g_minus = alpha_grad(+1), alpha_grad(-1)
    with torch.no_grad():
        for p, b in zip(w, backup):
            p.copy_(b)                                       # restore the weights
    return [torch.zeros_like(a) if gp is None else -xi * (gp - gm) / (2 * eps)
            for a, gp, gm in zip(alpha, g_plus, g_minus)]


# ======================================================================
# RELAX gradient estimator (Grathwohl et al., 2018), as used by DADA
# ======================================================================
