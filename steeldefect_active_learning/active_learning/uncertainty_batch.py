"""Batch-aware Bayesian active-learning acquisition functions.

Two batch acquisitions that complement the per-item BALD score of :mod:`uncertainty`:

* PowerBALD — Kirsch et al. 2023, TMLR (arXiv:2106.12059): draws without replacement
  with probabilities proportional to ``BALD ** (1 / temperature)``, their power
  acquisition. :func:`compute_powerbald_scores` runs the MC passes;
  :func:`powerbald_select_from_scores` (``select_candidates(method='powerbald')``)
  draws from precomputed scores.
* BatchBALD — Kirsch, van Amersfoort & Gal 2019, NeurIPS (arXiv:1906.08158): the batch
  that greedily maximises the mutual information between its labels and the model
  parameters. :func:`compute_batchbald_canonical` runs the MC passes;
  :func:`batchbald_from_probs` (``select_candidates(method='batchbald', mc_probs=...)``)
  selects from precomputed probabilities.

MC dropout provides the posterior samples (Gal & Ghahramani 2016). For BALD, Kirsch et
al. let every image draw its own dropout masks; BatchBALD needs them consistent (their
§4): the same masks for every image at a given pass, so that pass k is one posterior
sample shared by the whole pool and the joint of several images' labels can be
computed. :func:`mc_probabilities` gives either. A model without a dropout layer has no
posterior samples: its passes are identical and every BALD-type score is 0, so these
functions refuse it. None of the architectures built by ``models/model_loader.py`` has
one.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from steeldefect_active_learning.active_learning.uncertainty import (
    _enable_dropout,
    dropout_layers,
)


# ---------------------------------------------------------------------------
# MC dropout passes: (N, K, C) class probabilities
# ---------------------------------------------------------------------------

def _mask_shape(layer: nn.Module, x: torch.Tensor) -> torch.Size:
    """Shape of one dropout mask of ``layer`` for the input ``x``, batch dimension left
    out: element-wise for nn.Dropout, one value per channel for nn.Dropout1d/2d/3d."""
    if isinstance(layer, nn.Dropout):
        return x.shape[1:]
    return torch.Size([x.shape[1]] + [1] * (x.dim() - 2))


class _ConsistentDropout:
    """Inside the block, every use of a dropout layer applies, at a given pass, one mask
    to all the inputs it sees: the same for all the images of the pool, whatever their
    batch.

    ``begin_pass(k)`` must be called before each forward of the model. A layer called
    several times in one forward (one module reused after several layers) gets one
    mask per call, as independent dropout draws would give it. The mask of (layer,
    call, pass k) is drawn on its first use, from a generator seeded with (seed, layer,
    call, k), then reused; kept units are scaled by 1 / (1 - p), as torch's dropout
    does. The forward must make the same dropout calls, on inputs of the same size,
    for every batch. The layers run in eval mode inside the block; their modes are
    restored and the hooks removed on exit.
    """

    def __init__(self, model: nn.Module, seed: int) -> None:
        self.layers = dropout_layers(model)
        self.seed = int(seed)
        self._pass = 0
        self._calls = [0] * len(self.layers)
        self._masks: Dict[Tuple[int, int, int], torch.Tensor] = {}
        self._handles: list = []
        self._modes: List[bool] = []

    def begin_pass(self, k: int) -> None:
        """Start one forward of the model at pass ``k``."""
        self._pass = int(k)
        self._calls = [0] * len(self.layers)

    def __enter__(self) -> "_ConsistentDropout":
        self._modes = [layer.training for layer in self.layers]
        for index, layer in enumerate(self.layers):
            layer.eval()
            self._handles.append(layer.register_forward_hook(self._hook(index)))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for layer, mode in zip(self.layers, self._modes):
            layer.train(mode)

    def _hook(self, index: int):
        def apply_mask(layer, inputs, output):
            x = inputs[0]
            shape = _mask_shape(layer, x)
            call = self._calls[index]
            self._calls[index] += 1
            key = (index, call, self._pass)
            mask = self._masks.get(key)
            if mask is None:
                mask = self._draw(layer.p, shape, key)
                self._masks[key] = mask
            elif mask.shape != shape:
                raise ValueError(
                    f"dropout layer {index} (call {call}) received an input of shape "
                    f"{tuple(x.shape)} after masks of shape {tuple(mask.shape)}: consistent "
                    "masks need inputs of one size"
                )
            return x * mask.to(device=x.device, dtype=x.dtype)
        return apply_mask

    def _draw(self, p: float, shape: torch.Size, key: Tuple[int, int, int]) -> torch.Tensor:
        keep = 1.0 - float(p)
        if keep <= 0.0:
            return torch.zeros(shape)
        state = np.random.SeedSequence([self.seed, *key]).generate_state(1)[0]
        generator = torch.Generator().manual_seed(int(state))
        return (torch.rand(shape, generator=generator) < keep).float() / keep


def _mc_probability_tensor(
    model: nn.Module,
    dataloader: DataLoader,
    n_mc_passes: int = 10,
    device: str = "cpu",
    desc: str = "MC passes",
    *,
    consistent: bool = False,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[str]]:
    """Class probabilities of every image under ``n_mc_passes`` MC-dropout passes.

    Returns ``(probs, paths)``: probs of shape (N, K, C), float32 on the CPU, row n for
    paths[n], in the loader's order. With ``consistent=True``, pass k applies the same
    dropout masks to every image (:class:`_ConsistentDropout`); otherwise each image
    draws its own. Raises ValueError for a model without a dropout layer, for fewer
    than 2 passes, and for outputs other than (batch, classes) logits.
    """
    if n_mc_passes < 2:
        raise ValueError(f"MC dropout needs at least 2 passes, got {n_mc_passes}")
    if not dropout_layers(model):
        raise ValueError(
            "the model has no dropout layer, so its MC passes are identical and every "
            "BALD-type score is 0; these acquisitions need a model trained with dropout"
        )
    model.eval()
    model.to(device)

    chunks: List[torch.Tensor] = []
    paths: List[str] = []
    context = _ConsistentDropout(model, seed) if consistent else _enable_dropout(model)
    with context:
        for tensors, batch_paths in tqdm(dataloader, desc=desc, leave=False):
            tensors = tensors.to(device)
            per_pass = []
            for k in range(n_mc_passes):
                if consistent:
                    context.begin_pass(k)
                with torch.no_grad():
                    logits = model(tensors)
                if logits.dim() != 2:
                    raise ValueError(
                        f"expected (batch, classes) logits, got shape {tuple(logits.shape)}"
                    )
                per_pass.append(F.softmax(logits.float(), dim=1).cpu())
            chunks.append(torch.stack(per_pass, dim=1))      # (B, K, C)
            paths.extend(list(batch_paths))

    if not chunks:
        return torch.zeros(0, n_mc_passes, 1, dtype=torch.float32), paths
    return torch.cat(chunks, dim=0), paths


def mc_probabilities(
    model: nn.Module,
    dataloader: DataLoader,
    n_mc_passes: int = 10,
    device: str = "cpu",
    *,
    consistent: bool = True,
    seed: int = 0,
) -> Tuple[np.ndarray, List[str]]:
    """``(probs, paths)``: each image's class probabilities under ``n_mc_passes``
    MC-dropout passes, as an (N, K, C) float64 array, row n for paths[n].

    ``consistent`` defaults to True, the masks BatchBALD needs: for
    :func:`batchbald_from_probs`, or ``select_candidates(method='batchbald',
    mc_probs=dict(zip(paths, probs)))``. Errors as :func:`_mc_probability_tensor`.
    """
    probs, paths = _mc_probability_tensor(
        model, dataloader, n_mc_passes, device, desc="MC passes",
        consistent=consistent, seed=seed,
    )
    return probs.numpy().astype(np.float64), paths


def _individual_bald(probs: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Per-item BALD score from an (N, T, C) probability tensor.

    BALD(x) = H(mean_t p_t(x)) - mean_t H(p_t(x))
    """
    mean_p = probs.mean(dim=1).clamp(min=eps)                  # (N, C)
    H_total = -(mean_p * mean_p.log()).sum(dim=1)              # (N,)
    Hi = -(probs.clamp(min=eps) * probs.clamp(min=eps).log()).sum(dim=2)  # (N, T)
    H_aleatoric = Hi.mean(dim=1)                               # (N,)
    return H_total - H_aleatoric                               # (N,)


# ---------------------------------------------------------------------------
# PowerBALD — Kirsch et al. 2023, TMLR (arXiv:2106.12059)
# ---------------------------------------------------------------------------

# Scores down to this value are rounding in a BALD estimate and count as 0.
POWER_SCORE_TOLERANCE = 1e-6


def _power_acquisition(
    scores: np.ndarray,
    k: int,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Indices of ``k`` items drawn without replacement with p_i ∝ s_i ** (1 / temperature).

    Power acquisition (Kirsch et al. 2023, Table 2), with β = 1 / temperature:
    temperature 1 is their β = 1, temperature → 0 tends to the top-k by score,
    and a large temperature to a uniform draw among the items of positive score.
    The draw is the Gumbel-top-k: the k largest β·log(s_i) + G_i, with G_i
    independent standard Gumbel variables, are a sample without replacement
    from p ∝ s ** β (their Proposition 3.1), in the order of the draws.

    The rule needs non-negative scores: values down to -POWER_SCORE_TOLERANCE
    count as 0, lower ones raise ValueError, as do non-finite ones. An item of
    score 0 has probability 0; when fewer than k items score above 0, the rest
    are drawn uniformly among the items of score 0.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    s = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("power acquisition needs finite scores")
    if s.size and s.min() < -POWER_SCORE_TOLERANCE:
        raise ValueError(
            f"power acquisition needs non-negative scores; the lowest is {s.min():.3g}"
        )
    k = min(int(k), s.size)
    if k <= 0:
        return np.empty(0, dtype=np.int64)

    positive = np.flatnonzero(s > 0)
    keys = np.log(s[positive]) / float(temperature) + rng.gumbel(size=positive.size)
    chosen = positive[np.argsort(-keys, kind="stable")[:k]]
    if chosen.size < k:
        zero = np.flatnonzero(s <= 0)
        chosen = np.concatenate([chosen, rng.choice(zero, size=k - chosen.size, replace=False)])
    return chosen


def compute_powerbald_scores(
    model: nn.Module,
    dataloader: DataLoader,
    batch_size: int = 10,
    n_mc_passes: int = 10,
    temperature: float = 1.0,
    device: str = "cpu",
    random_state: int = 42,
) -> List[str]:
    """PowerBALD stochastic batch acquisition (Kirsch et al. 2023, TMLR).

    Algorithm
    ---------
    1. Compute per-item BALD scores ``s_i`` from MC probabilities, each image with
       its own dropout masks, as for BALD.
    2. Sampling probabilities ``p_i ∝ s_i ** (1 / T)``, the power acquisition
       of Kirsch et al. (their Table 2) with β = 1 / T: ``temperature=1`` is
       their β = 1, and ``temperature`` → 0 tends to the top-K BALD baseline.
    3. Draw ``batch_size`` items without replacement (Gumbel-top-k, see
       :func:`_power_acquisition`).

    After the MC passes, the draw costs one sort of the pool, where BatchBALD
    evaluates every remaining candidate at each of its ``batch_size`` greedy
    steps. On Repeated-MNIST, Kirsch et al. find PowerBALD above BALD and
    BADGE and on par with BatchBALD (their §3, figure 2).

    Parameters
    ----------
    model : torch.nn.Module
        Classifier with at least one dropout layer; ValueError otherwise (its
        passes would be identical and every BALD 0).
    dataloader : DataLoader
        Yields ``(tensor, path)`` batches.
    batch_size : int
        Number of items to acquire.
    n_mc_passes : int
        T in BALD, default 10.
    temperature : float
        ``> 0``; β = 1 / temperature in ``p ∝ BALD ** β``. Larger values
        flatten the distribution (more exploration), smaller values
        concentrate it on the top BALD items (more exploitation).
    device : str
        Torch device.
    random_state : int
        Seed for sampling reproducibility.

    Returns
    -------
    list of ``batch_size`` image paths.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    probs, paths = _mc_probability_tensor(
        model, dataloader, n_mc_passes=n_mc_passes, device=device,
        desc="PowerBALD [MC passes]",
    )
    if len(paths) == 0 or batch_size <= 0:
        return []

    bald = _individual_bald(probs).numpy()  # (N,)
    rng = np.random.default_rng(random_state)
    sampled_idx = _power_acquisition(bald, batch_size, temperature, rng)
    return [paths[i] for i in sampled_idx]


def powerbald_select_from_scores(
    uncertainty_scores: Dict[str, float],
    batch_size: int,
    temperature: float = 1.0,
    random_state: int = 42,
) -> List[str]:
    """PowerBALD sampling step given pre-computed uncertainty scores.

    This is the cheap variant of :func:`compute_powerbald_scores` for
    callers that already have BALD/uncertainty scores in dict form (from
    a previous :func:`uncertainty.compute_uncertainty` call).  No MC
    forward passes are run.  Suitable for the
    :func:`candidate_selector.select_candidates` dispatcher.

    Algorithm: draw ``batch_size`` paths without replacement with
    probabilities ``∝ score ** (1 / temperature)``, the power acquisition of
    Kirsch et al. (2023); on scores other than BALD (entropy, margin) it is
    the same rule applied to them. The scores must be non-negative, as all
    those of :func:`uncertainty.compute_uncertainty` are (see
    :func:`_power_acquisition`).
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    paths = list(uncertainty_scores.keys())
    if not paths or batch_size <= 0:
        return []
    scores = np.asarray([uncertainty_scores[p] for p in paths], dtype=np.float64)
    rng = np.random.default_rng(random_state)
    sampled_idx = _power_acquisition(scores, batch_size, temperature, rng)
    return [paths[i] for i in sampled_idx]


# ---------------------------------------------------------------------------
# BatchBALD — Kirsch, van Amersfoort & Gal 2019, NeurIPS (arXiv:1906.08158)
# ---------------------------------------------------------------------------

# Candidates are scored by blocks small enough that one block of p(y_A, y_x)
# values stays under about 8 million floats (64 MB).
_BLOCK_FLOATS = 8_000_000


def _check_probs(probs) -> np.ndarray:
    """(N, K, C) float64 probabilities, each row renormalised, or ValueError."""
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim != 3:
        raise ValueError(
            f"probs must be (images, posterior samples, classes), got shape {P.shape}"
        )
    if P.shape[1] < 2:
        raise ValueError("BatchBALD needs at least 2 posterior samples (MC passes)")
    if not np.isfinite(P).all() or (P < 0).any():
        raise ValueError("probs must be finite and non-negative")
    sums = P.sum(axis=2)
    if np.abs(sums - 1.0).max(initial=0.0) > 1e-3:
        raise ValueError("each image's probabilities must sum to 1 under every sample")
    return P / sums[..., None]


def _sum_plogp(q: np.ndarray, axis: int) -> np.ndarray:
    """Σ q log q along ``axis``, with 0 log 0 = 0. The logarithm is taken only where
    q > 0; on large blocks this is ten times faster than scipy's xlogy."""
    log_q = np.zeros_like(q)
    np.log(q, out=log_q, where=q > 0)
    log_q *= q
    return log_q.sum(axis=axis)


def _conditional_entropies(P: np.ndarray) -> np.ndarray:
    """E_ω H(y_n | ω) for every image n, as (1/K) Σ_k H(p(y | x_n, ω_k)): their eq. (9)."""
    return -_sum_plogp(P, axis=2).mean(axis=1)


def _joint_entropies(log_w: np.ndarray, P: np.ndarray, exact: bool) -> np.ndarray:
    """H(y_A, y_x) for every image x of ``P`` (N, K, C), A being the selected batch.

    ``log_w[m, k] = log p(y_A = c_m | ω_k)`` for configurations c_m of A's labels: all
    those of non-zero probability when ``exact`` (their eqs. 10-13), else M
    configurations drawn from p(y_A) (their Appendix C, eqs. 36-37):

        exact:    H = -Σ_m Σ_c p(c_m, c) log p(c_m, c)
        sampled:  H ≈ -(1/M) Σ_m Σ_c [p(c_m, c) / p(c_m)] log p(c_m, c)

    with p(c_m, c) = (1/K) Σ_k p(y_A = c_m | ω_k) p(y_x = c | ω_k). Each row of
    ``log_w`` is scaled by its maximum before exponentiation; the scale cancels in
    the ratio and is added back in the logarithm, so long batches do not underflow.
    """
    M, K = log_w.shape
    N, _, C = P.shape
    top = log_w.max(axis=1)                       # (M,)
    w = np.exp(log_w - top[:, None])              # (M, K), each row's maximum is 1
    w_bar = w.mean(axis=1)                        # (M,): p(c_m) / exp(top_m)
    block = max(1, _BLOCK_FLOATS // (M * C))
    out = np.empty(N)
    for start in range(0, N, block):
        Pb = P[start:start + block]               # (n, K, C)
        n = Pb.shape[0]
        # q[m, j, c] = p(c_m, y_x = c) / exp(top_m), x the image start + j
        q = (w @ Pb.transpose(1, 0, 2).reshape(K, n * C)).reshape(M, n, C) / K
        # Σ_c p log p / exp(top_m) = top_m Σ_c q + Σ_c q log q, with Σ_c q = w_bar_m
        inner = top[:, None] * w_bar[:, None] + _sum_plogp(q, axis=2)      # (M, n)
        if exact:
            out[start:start + n] = -(np.exp(top)[:, None] * inner).sum(axis=0)
        else:
            out[start:start + n] = -(inner / w_bar[:, None]).mean(axis=0)
    return out


def _sample_configurations(
    P_sel: np.ndarray, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """log p(y_A = c_m | ω_k), shape (M, K), for configurations c_m drawn from p(y_A).

    p(y_A) = (1/K) Σ_k Π_{i∈A} p(y_i | x_i, ω_k): the same number of configurations,
    round(n_samples / K) and at least one, is drawn under each posterior sample k,
    each label from p(y_i | x_i, ω_k) independently. With the K samples weighing 1/K
    each, the mean over the configurations stays an unbiased estimate of an
    expectation under p(y_A).

    A label is drawn by inverting the cumulative probabilities, so a class of
    probability 0 is never drawn, except the last one when rounding leaves the
    cumulative sum just under 1 and the uniform draw falls above it. A configuration
    that this makes impossible under every sample is dropped.
    """
    A, K, C = P_sel.shape
    per_sample = max(1, int(round(n_samples / K)))
    cdf = np.cumsum(P_sel, axis=2).transpose(1, 0, 2)              # (K, A, C)
    u = rng.random((K, per_sample, A))
    labels = (u[..., None] >= cdf[:, None]).sum(axis=-1)           # (K, S, A)
    labels = np.minimum(labels, C - 1).reshape(K * per_sample, A)
    with np.errstate(divide="ignore"):
        log_p = np.log(P_sel)                                      # (A, K, C)
    log_w = np.zeros((K * per_sample, K))
    for i in range(A):
        log_w += log_p[i][:, labels[:, i]].T
    return log_w[np.isfinite(log_w.max(axis=1))]


def batchbald_from_probs(
    probs,
    batch_size: int,
    *,
    n_joint_samples: int = 10_000,
    random_state: int = 0,
) -> Tuple[List[int], List[float]]:
    """Greedy BatchBALD from each image's class probabilities under K posterior samples.

    Args:
        probs: (N, K, C) array, ``probs[n, k]`` the class probabilities of image n
            under posterior sample k. With MC dropout, the K passes must apply the
            same masks to every image (:func:`mc_probabilities`, ``consistent=True``).
        batch_size: number of images to select.
        n_joint_samples: m, the number of configurations of the selected labels drawn
            once enumerating them all would cost more; 10,000 as in Kirsch et al. (§4).
        random_state: seed of those draws.

    Returns:
        ``(indices, scores)``: the rows selected, in order, and a_BatchBALD of the
        batch after each pick, in nats.

    Algorithm 1 of Kirsch et al.: each step adds the image x that maximises
    a_BatchBALD(A ∪ {x}) = H(y_A, y_x) - Σ_{i ∈ A ∪ {x}} E_ω H(y_i | ω), the mutual
    information between the batch's labels and ω (their eqs. 4, 8 and 9), under the
    uniform distribution over the K samples. The joint entropies are computed exactly
    while the C^|A| configurations of the selected labels are no more than
    ``n_joint_samples``, then by importance sampling over ``n_joint_samples``
    configurations drawn from p(y_A), redrawn at each step. Both cost in proportion
    to their number of configurations, so this takes the cheaper, as they do (their
    §4: about the first 4 picks exact). Cost: O(batch_size · N · K · C ·
    min(C^|A|, n_joint_samples)), their §3.4.

    a_BatchBALD is submodular (their Appendix A, Lemma A.2) and does not decrease as
    the batch grows, so the greedy batch reaches at least (1 - 1/e) of the best batch
    of its size (Nemhauser, Wolsey & Fisher 1978), for the objective computed from the
    K samples and as long as it is computed exactly; sampled configurations add
    Monte Carlo noise to the scores. A tie goes to the lowest index.

    Under the K samples, a_BatchBALD is at most log K, the entropy of K equally
    likely samples. Once the batch's labels almost tell the samples apart, the
    scores approach log K and the later picks rest on small differences, within
    the Monte Carlo noise once configurations are sampled. With K = 10, 11 classes
    and 1,000 images whose probabilities are drawn from a Dirichlet(0.3), the
    scores reach 2.29 nats by the sixth pick (log 10 = 2.30). More passes raise
    that ceiling.
    """
    P = _check_probs(probs)
    N, K, C = P.shape
    b = min(int(batch_size), N)
    if b <= 0:
        return [], []
    rng = np.random.default_rng(random_state)
    with np.errstate(divide="ignore"):
        log_p = np.log(P)
    cond = _conditional_entropies(P)

    selected: List[int] = []
    scores: List[float] = []
    log_w = np.zeros((1, K))          # A empty: one configuration, of probability 1
    exact = True
    remaining = np.ones(N, dtype=bool)
    while True:
        candidates = np.flatnonzero(remaining)
        gains = (_joint_entropies(log_w, P[candidates], exact)
                 - cond[candidates] - cond[selected].sum())
        best_position = int(np.argmax(gains))
        best = int(candidates[best_position])
        selected.append(best)
        scores.append(float(gains[best_position]))
        remaining[best] = False
        if len(selected) == b:
            return selected, scores
        if exact and C ** len(selected) <= n_joint_samples:
            # Every configuration of the selected labels, the new label varying fastest.
            log_w = (log_w[:, None, :] + log_p[best].T[None, :, :]).reshape(-1, K)
            log_w = log_w[np.isfinite(log_w.max(axis=1))]   # drop those of probability 0
        else:
            exact = False
            log_w = _sample_configurations(P[selected], n_joint_samples, rng)


def compute_batchbald_canonical(
    model: nn.Module,
    dataloader: DataLoader,
    batch_size: int = 10,
    n_mc_passes: int = 10,
    n_joint_samples: int = 10_000,
    device: str = "cpu",
    random_state: int = 42,
) -> List[str]:
    """BatchBALD (Kirsch, van Amersfoort & Gal 2019): the selected paths, in order.

    Runs ``n_mc_passes`` MC-dropout passes with the same masks for every image
    (:func:`mc_probabilities`, ``consistent=True``), as BatchBALD needs to capture
    the dependence between images through the model parameters (their §4), then
    :func:`batchbald_from_probs`. Kirsch et al. use 10 to 100 passes and batches of
    5 to 40 (their §4); the selection's cost grows with N, the batch size and
    min(C^|A|, n_joint_samples), so batches of hundreds are slow on a CPU.

    Parameters
    ----------
    model : torch.nn.Module
        Classifier with at least one dropout layer (ValueError otherwise), trained
        with it: MC dropout approximates the posterior of a network trained with
        dropout (Gal & Ghahramani 2016).
    dataloader : DataLoader
        Yields ``(tensor, path)`` batches.
    batch_size : int
        Number of images to select.
    n_mc_passes : int
        K, the posterior samples.
    n_joint_samples : int
        See :func:`batchbald_from_probs`.
    device : str
        Torch device.
    random_state : int
        Seeds the dropout masks and the sampled configurations.

    Returns
    -------
    list of ``batch_size`` paths (fewer if the pool is smaller), in selection order.
    """
    probs, paths = mc_probabilities(
        model, dataloader, n_mc_passes, device, consistent=True, seed=random_state,
    )
    if not paths or batch_size <= 0:
        return []
    indices, _ = batchbald_from_probs(
        probs, batch_size, n_joint_samples=n_joint_samples, random_state=random_state,
    )
    return [paths[i] for i in indices]
