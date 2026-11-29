"""Augmentation policies: decide which operation to apply to each training sample.

Sample policies are callables  policy(x) -> x_aug  on one sample of shape
(channels, time); they run inside the data loader (also in parallel workers).
Pair policies are callables  policy(xb, yb) -> (xb_aug, targets)  on a whole
batch; they combine samples (mixup, ModMix) and return soft labels.

Every policy has `reseed(seed)`: it is reseeded at the start of each LOSO
fold and in every data-loader worker, so runs are reproducible and parallel
workers never produce identical augmentations.
"""

import numpy as np


class _Policy:
    def __init__(self, augmenter):
        self.augmenter = augmenter

    def reseed(self, seed):
        self.augmenter.rng = np.random.default_rng(seed)

    @property
    def rng(self):
        return self.augmenter.rng


class SingleOp(_Policy):
    """Apply one operation at a fixed magnitude, with probability p.

    Example: SingleOp(aug, "window_warp", magnitude=0.33)
    """

    def __init__(self, augmenter, name, magnitude, p=1.0):
        super().__init__(augmenter)
        augmenter.get(name)                       # fail early on unknown names
        self.name, self.magnitude, self.p = name, magnitude, p

    def __call__(self, x):
        if self.p < 1.0 and self.rng.random() >= self.p:
            return x
        return self.augmenter.apply(x, self.name, self.magnitude)

    def __repr__(self):
        return f"SingleOp({self.name}, m={self.magnitude}, p={self.p})"


class RandAugment(_Policy):
    """Cubuk et al. (2020): N operations drawn uniformly (with replacement),
    all applied at the same magnitude M (0-1).

    ops: pool of operation names; default = all single-sample operations
         allowed for the augmenter's modalities (identity included).
    """

    def __init__(self, augmenter, n, m, ops=None):
        super().__init__(augmenter)
        self.n, self.m = n, m
        self.ops = list(ops) if ops is not None else augmenter.list_ops("single")

    def __call__(self, x):
        for name in self.rng.choice(self.ops, size=self.n):
            x = self.augmenter.apply(x, str(name), self.m)
        return x

    def __repr__(self):
        return f"RandAugment(N={self.n}, M={self.m}, ops={len(self.ops)})"


class TrivialAugment(_Policy):
    """Mueller & Hutter (2021): one operation drawn uniformly, with a strength
    drawn uniformly from `levels` evenly spaced values in [min_magnitude,
    max_magnitude] (default [0, 1]). No parameters to tune.

    n_ops > 1 (not in the original method): a chain of n_ops such draws, applied
    one after another, each with its own operation and strength.
    """

    def __init__(self, augmenter, ops=None, levels=31, max_magnitude=1.0, min_magnitude=0.0, n_ops=1):
        super().__init__(augmenter)
        if n_ops < 1:
            raise ValueError("n_ops must be at least 1")
        self.ops = list(ops) if ops is not None else augmenter.list_ops("single")
        self.levels, self.max_magnitude, self.min_magnitude = levels, max_magnitude, min_magnitude
        self.n_ops = n_ops

    def draw_magnitude(self, rng):
        return self.min_magnitude + (self.max_magnitude - self.min_magnitude) * rng.integers(0, self.levels) / (self.levels - 1)

    def draw(self, rng):
        """One (operation, magnitude) pair."""
        name = str(rng.choice(self.ops))
        return name, self.draw_magnitude(rng)

    def __call__(self, x):
        for _ in range(self.n_ops):
            name, m = self.draw(self.rng)
            x = self.augmenter.apply(x, name, m)
        return x

    def __repr__(self):
        lo = f", min={self.min_magnitude}" if self.min_magnitude else ""
        chain = f", n_ops={self.n_ops}" if self.n_ops > 1 else ""
        return f"TrivialAugment(ops={len(self.ops)}, levels={self.levels}, max={self.max_magnitude}{lo}{chain})"


class PairOp(_Policy):
    """Batch-level pairwise operation (mixup, ModMix or CutMix) with probability p.

    Each sample is paired with a random other sample of the same batch
    (same_class=True: of the same class, so the label stays unchanged).
    Returns the new batch and soft targets of shape (batch, n_classes).
    """

    def __init__(self, augmenter, name, magnitude, n_classes=2, p=1.0, same_class=False):
        super().__init__(augmenter)
        if augmenter.ops[name].kind != "pair":
            raise ValueError(f"'{name}' is not a pairwise operation")
        self.name, self.magnitude, self.n_classes, self.p = name, magnitude, n_classes, p
        self.same_class = same_class

    def _partners(self, yb):
        if not self.same_class:
            return self.rng.permutation(len(yb))
        partner = np.arange(len(yb))
        for c in np.unique(yb):
            idx = np.flatnonzero(yb == c)
            partner[idx] = self.rng.permutation(idx)
        return partner

    def __call__(self, xb, yb):
        yb = np.asarray(yb)
        onehot = np.eye(self.n_classes)[yb]
        partner = self._partners(yb)
        x_out, y_out = xb.copy(), onehot.copy()
        for i, j in enumerate(partner):
            if self.rng.random() < self.p:
                x_out[i], y_out[i] = self.augmenter.apply_pair(
                    xb[i], onehot[i], xb[j], onehot[j], self.name, self.magnitude)
        return x_out, y_out

    def __repr__(self):
        return (f"PairOp({self.name}, m={self.magnitude}, p={self.p}"
                + (", same_class=True)" if self.same_class else ")"))


class WorstOfK:
    """Worst-case selection among K random augmentations (MaxUp, Gong et al. 2021;
    AugMax, Wang et al. 2021, in its simplest form).

    In the data loader, policy(x) returns K independently augmented versions of
    a sample (shape (K, channels, time)), drawn with the base policy (e.g.
    TrivialAugment). In the training loop, select() keeps for every sample the
    candidate with the highest loss under the current model, so the model is
    trained on the augmentation it currently finds hardest. The resulting
    gradient equals that of MaxUp's loss max_k L(x_k); the candidates are scored
    without gradients and in evaluation mode (batch-norm statistics unchanged).

    Example: WorstOfK(TrivialAugment(aug), k=4)
    """

    selects = True          # run_loso passes it to the training loop as well

    def __init__(self, base, k=4):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.base, self.k = base, k

    def reseed(self, seed):
        self.base.reseed(seed)

    def __call__(self, x):
        return np.stack([self.base(x) for _ in range(self.k)])

    def select(self, model, xb, yb, device):
        """xb: (batch, K, channels, time) candidates -> (batch, channels, time)."""
        import torch
        b, k = xb.shape[:2]
        flat = xb.reshape(b * k, *xb.shape[2:]).to(device)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            loss = torch.nn.functional.cross_entropy(
                model(flat), yb.to(device).repeat_interleave(k), reduction="none").view(b, k)
        model.train(was_training)
        pick = loss.argmax(dim=1)
        return flat.view(b, k, *flat.shape[1:])[torch.arange(b, device=device), pick]

    def probe(self, model, X, y, device, n=400, seed=0, batch_size=500):
        """Which augmentations does the trained model find hardest?

        For n windows of X, draws K candidates with known (operation, magnitude)
        from the base policy (needs base.draw, e.g. TrivialAugment), and returns
        how often each operation won (highest loss) and the mean magnitude of the
        winners compared with all candidates.
        """
        import torch
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
        cands, ops, mags = [], [], []
        for i in idx:
            for _ in range(self.k):
                name, m = self.base.draw(rng)
                cands.append(self.base.augmenter.apply(X[i], name, m))
                ops.append(name)
                mags.append(m)
        cands = np.stack(cands).astype(np.float32)
        labels = np.repeat(y[idx], self.k)
        was_training = model.training
        model.eval()
        losses = []
        with torch.no_grad():
            for s in range(0, len(cands), batch_size):
                xb = torch.as_tensor(cands[s:s + batch_size], device=device)
                yb = torch.as_tensor(labels[s:s + batch_size], device=device)
                losses.append(torch.nn.functional.cross_entropy(model(xb), yb, reduction="none").cpu().numpy())
        model.train(was_training)
        losses = np.concatenate(losses).reshape(len(idx), self.k)
        win = losses.argmax(axis=1) + np.arange(len(idx)) * self.k
        ops, mags = np.array(ops), np.array(mags)
        names = sorted(set(ops))
        return {"n": int(len(idx)), "k": self.k,
                "winner_ops": {o: int((ops[win] == o).sum()) for o in names},
                "candidate_ops": {o: int((ops == o).sum()) for o in names},
                "winner_magnitude": float(mags[win].mean()),
                "candidate_magnitude": float(mags.mean())}

    def __repr__(self):
        return f"WorstOfK({self.base!r}, k={self.k})"


def _jensen_shannon(probs):
    """Jensen-Shannon consistency of AugMix (Hendrycks et al., 2020): mean KL
    divergence of each distribution from their mixture. probs: list of (batch, classes)."""
    import torch
    log_mixture = torch.clamp(sum(probs) / len(probs), 1e-7, 1).log()
    return sum(torch.nn.functional.kl_div(log_mixture, p, reduction="batchmean") for p in probs) / len(probs)


def _probabilities(model, x):
    """Class probabilities (works for logits and for the log-probabilities of LateFusionCNN)."""
    import torch
    return torch.softmax(model(x), dim=1)


class Consistency:
    """TrivialAugment with the Jensen-Shannon consistency loss of AugMix
    (Hendrycks et al., 2020), without AugMix's chains and mixing: every
    augmented version is a single operation.

    In the data loader, policy(x) returns [x, aug_1, ..., aug_n]. The loss is
        L(x, y) + weight * JSD(p(x), p(aug_1), ..., p(aug_n))
    i.e. the usual loss on the clean window plus a term that makes the
    predictions for the clean and the augmented versions agree.

    ce_on="all" computes the classification loss on every version instead of
    the clean one only (its mean over x, aug_1, ..., aug_n), so the labelled
    augmented windows are also trained on, as in TrivialAugment.
    """

    custom_loss = True

    def __init__(self, base, n_aug=2, weight=12.0, ce_on="clean"):
        if ce_on not in ("clean", "all"):
            raise ValueError(f"ce_on must be 'clean' or 'all', not {ce_on!r}")
        self.base, self.n_aug, self.weight, self.ce_on = base, n_aug, weight, ce_on

    def reseed(self, seed):
        self.base.reseed(seed)

    def __call__(self, x):
        return np.stack([x] + [self.base(x) for _ in range(self.n_aug)])

    def compute_loss(self, model, xb, yb, device):
        from .loso import model_loss
        b, v = xb.shape[:2]
        xb, yb = xb.to(device), yb.to(device)
        flat = xb.reshape(b * v, *xb.shape[2:])                  # sample-major: x_0, aug_0.., x_1, ...
        probs = _probabilities(model, flat).view(b, v, -1)
        if self.ce_on == "all":
            ce = model_loss(model, flat, yb.repeat_interleave(v))
        else:
            ce = model_loss(model, xb[:, 0], yb)
        return ce + self.weight * _jensen_shannon([probs[:, i] for i in range(v)])

    def __repr__(self):
        return (f"Consistency({self.base!r}, n_aug={self.n_aug}, weight={self.weight}"
                + (f", ce_on={self.ce_on!r})" if self.ce_on != "clean" else ")"))


class AugMaxLite(WorstOfK):
    """Worst-case blend of the clean window and K single-operation candidates,
    a reduced form of AugMax (Wang et al., 2021): no chains of operations, no
    DuBIN normalisation, no consistency term.

    In the data loader, policy(x) returns [x, cand_1, ..., cand_K] (candidates
    drawn with the base policy, e.g. TrivialAugment). In the training loop the
    window is blended as
        x_mix = m * x + (1 - m) * sum_k w_k * cand_k,
    with w on the simplex (softmax of logits) and m in (0, 1) (sigmoid). The
    blend weights start at random (w ~ Dirichlet(1), m ~ U(0, 1), as in AugMix)
    and are moved by `steps` signed gradient-ascent steps of size `step_size`
    (on the logits) towards a higher loss of the current model, which is in
    evaluation mode during the search. The model is then trained on the final
    blend. Only the blend weights are optimised; the candidates are fixed.

    policy_state() returns, averaged over training, the share m of the clean
    window, the largest candidate weight and the loss before and after the search.
    """

    selects = False
    custom_loss = True

    def __init__(self, base, k=4, steps=3, step_size=0.5):
        super().__init__(base, k)
        if steps < 0:
            raise ValueError("steps must be >= 0")
        self.steps, self.step_size = steps, step_size
        self._stats = []

    def reseed(self, seed):
        super().reseed(seed)
        self._stats = []                       # new LOSO fold

    def __call__(self, x):
        return np.stack([x] + [self.base(x) for _ in range(self.k)])

    @staticmethod
    def mix(clean, cands, w, m):
        """clean (b, C, T), cands (b, K, C, T), w (b, K), m (b,) -> (b, C, T)."""
        tail = (1,) * (clean.dim() - 1)
        return m.view(-1, *tail) * clean + (1 - m.view(-1, *tail)) * (w.view(*w.shape, *tail) * cands).sum(1)

    def blend(self, model, xb, yb, device, return_weights=False):
        """xb: (batch, 1 + K, C, T) -> worst-case blend (batch, C, T), without gradient.
        return_weights=True also returns the final weights w (batch, K) and m (batch,)."""
        import torch
        import torch.nn.functional as F
        xb, yb = xb.to(device), yb.to(device)
        clean, cands = xb[:, 0], xb[:, 1:]
        b, k = cands.shape[:2]
        a = torch.distributions.Dirichlet(torch.ones(k, device=device)).sample((b,)).clamp_min(1e-6).log()
        m0 = torch.rand(b, device=device).clamp(1e-3, 1 - 1e-3)
        c = torch.log(m0) - torch.log1p(-m0)
        a.requires_grad_(True)
        c.requires_grad_(True)
        was_training = model.training
        model.eval()
        losses = []
        for _ in range(self.steps):
            loss = F.cross_entropy(model(self.mix(clean, cands, torch.softmax(a, 1), torch.sigmoid(c))), yb)
            ga, gc = torch.autograd.grad(loss, [a, c])
            losses.append(loss.item())
            with torch.no_grad():
                a += self.step_size * ga.sign()
                c += self.step_size * gc.sign()
        with torch.no_grad():
            w, m = torch.softmax(a, 1), torch.sigmoid(c)
            x = self.mix(clean, cands, w, m)
            final = F.cross_entropy(model(x), yb).item()
        model.train(was_training)
        self._stats.append((m.mean().item(), w.max(1).values.mean().item(),
                            losses[0] if losses else final, final))
        if return_weights:
            return x.detach(), w.detach(), m.detach()
        return x.detach()

    def compute_loss(self, model, xb, yb, device):
        from .loso import model_loss
        x = self.blend(model, xb, yb, device)
        return model_loss(model, x, yb.to(device))

    def policy_state(self):
        s = np.array(self._stats) if self._stats else np.full((1, 4), np.nan)
        mean = s.mean(0)
        return {"mean_clean_share": float(mean[0]), "mean_max_weight": float(mean[1]),
                "loss_before_search": float(mean[2]), "loss_after_search": float(mean[3]),
                "steps": len(self._stats)}

    def __repr__(self):
        return f"AugMaxLite({self.base!r}, k={self.k}, steps={self.steps}, step_size={self.step_size})"


