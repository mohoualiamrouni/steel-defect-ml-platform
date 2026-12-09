"""Batch-aware Bayesian active-learning acquisition functions.

This module contains two batch-acquisition functions that complement the
per-item BALD score in :mod:`uncertainty`. Only PowerBALD is reachable from
the strategy dispatcher in :mod:`candidate_selector` (``method='powerbald'``,
on precomputed scores); its ``method='batchbald'`` returns the top of the
uncertainty scores, and nothing in the package calls
:func:`compute_batchbald_canonical`.

Strategies
----------
* :func:`compute_powerbald_scores` — Kirsch et al. 2023, TMLR
  (arXiv:2106.12059). Stochastic batch acquisition: draws without
  replacement with probabilities proportional to ``BALD ** (1 / temperature)``,
  their power acquisition.
* :func:`compute_batchbald_canonical` — named after BatchBALD, Kirsch et al.
  2019 (arXiv:1906.08158), but its joint entropy treats the images as
  independent, so it selects as top-K BALD does: see its docstring.

Each function runs its own MC passes through :func:`_mc_probability_tensor`,
which returns the (N, T, C) probabilities; neither reuses the passes of
:func:`uncertainty.compute_uncertainty`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from steeldefect_active_learning.active_learning.uncertainty import (
    _enable_dropout,
)


# ---------------------------------------------------------------------------
# Shared MC-pass helper: full (N, T, C) probability tensor
# ---------------------------------------------------------------------------

def _mc_probability_tensor(
    model: nn.Module,
    dataloader: DataLoader,
    n_mc_passes: int = 10,
    device: str = "cpu",
    desc: str = "MC passes",
) -> Tuple[torch.Tensor, List[str]]:
    """Run T forward passes with MC dropout and return (N, T, C) probs.

    Used by both PowerBALD and BatchBALD so the expensive part (MC
    forward passes) is computed once per acquisition cycle.

    Returns
    -------
    probs : torch.Tensor of shape (N, T, C), float32, on CPU
    paths : list of N image paths in the order they appear in the loader
    """
    model.eval()
    model.to(device)

    chunks: List[torch.Tensor] = []
    paths: List[str] = []

    with _enable_dropout(model):
        for tensors, batch_paths in tqdm(dataloader, desc=desc, leave=False):
            tensors = tensors.to(device)
            B = tensors.shape[0]
            probs_t: Optional[torch.Tensor] = None

            for t in range(n_mc_passes):
                with torch.no_grad():
                    logits = model(tensors)
                    p = F.softmax(logits, dim=1).cpu()
                if probs_t is None:
                    probs_t = torch.zeros(n_mc_passes, B, p.shape[1], dtype=torch.float32)
                probs_t[t] = p

            if probs_t is None:
                continue

            # Reshape (T, B, C) -> (B, T, C) for batch-major storage
            chunks.append(probs_t.permute(1, 0, 2).contiguous())
            paths.extend(list(batch_paths))

    if not chunks:
        empty = torch.zeros(0, n_mc_passes, 1, dtype=torch.float32)
        return empty, paths

    probs = torch.cat(chunks, dim=0)  # (N, T, C)
    return probs, paths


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
    1. Compute per-item BALD scores ``s_i`` from MC probabilities.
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
        Classifier with at least one dropout layer (else MC passes are
        deterministic and BALD ≡ 0).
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
# Canonical BatchBALD — Kirsch et al. 2019 (arXiv:1906.08158)
# ---------------------------------------------------------------------------

def compute_batchbald_canonical(
    model: nn.Module,
    dataloader: DataLoader,
    batch_size: int = 10,
    n_mc_passes: int = 10,
    n_joint_samples: int = 1000,
    device: str = "cpu",
    random_state: int = 42,
) -> List[str]:
    """Greedy BALD with a sampled entropy estimate: NOT BatchBALD, despite the name.

    What BatchBALD computes
    -----------------------
    BatchBALD (Kirsch et al. 2019) scores a batch by the joint mutual
    information :math:`I(\\{y_b\\}_{b\\in B}; \\omega \\mid D)`. Greedy step
    :math:`b` adds the candidate ``x*`` that maximises::

        Δa_b(x) = H(y_x, y_A) - H(y_A) - E_ω[H(y_x | ω)]

    where ``A = A_{b-1}`` is the already-selected batch (their §3.2). The joint
    predictive p(y_A, y_x) = E_ω[p(y_x | ω) Π_{a∈A} p(y_a | ω)] does not factorise
    over the images: two images on which the posterior samples disagree in the
    same way share information, and the second one adds little.

    What this function computes
    ---------------------------
    It samples joint label configurations, but scores them with
    log p(y_A) + log p(y_x), the product of the marginal predictives. That drops
    the dependence through ω: H(y_x, y_A) - H(y_A) becomes an estimate of
    H(y_x), each increment estimates the candidate's own BALD, and the
    selection is top-K BALD up to sampling noise. In a pool where the image of
    highest BALD has an exact copy, it takes both; BatchBALD, computed exactly,
    takes another informative image second. The MC passes would not support
    the joint anyway: each image draws its own dropout masks, so pass t of two
    images is not one shared posterior sample ω. Nothing in the package calls
    this function.

    Parameters
    ----------
    model, dataloader, n_mc_passes, device : as in PowerBALD.
    batch_size : int
        :math:`|B|`, the number of items to acquire.
    n_joint_samples : int
        Number of joint configurations sampled from the MC mixture for the
        entropy estimate.  ``1000`` is a good default; lower values trade
        accuracy for speed.

    Returns
    -------
    list of ``batch_size`` paths in selection order.
    """
    probs, paths = _mc_probability_tensor(
        model, dataloader, n_mc_passes=n_mc_passes, device=device,
        desc="BatchBALD [MC passes]",
    )
    if len(paths) == 0 or batch_size <= 0:
        return []

    bald = _individual_bald(probs)  # (N,)
    N, T, C = probs.shape
    eps = 1e-10
    rng = np.random.default_rng(random_state)

    # Pre-compute per-item E_ω[H(y|ω)] = mean_t H(p_t).  Shape (N,).
    Hi = -(probs.clamp(min=eps) * probs.clamp(min=eps).log()).sum(dim=2)
    cond_entropy = Hi.mean(dim=1).numpy()

    # Greedy selection
    selected_idx: List[int] = []
    selected_set = set()
    log_pjoint_samples: Optional[np.ndarray] = None  # (n_joint_samples,) running log p(y_A^(k))

    for step in range(min(batch_size, N)):
        if step == 0:
            # First pick: argmax individual BALD.
            best = int(bald.argmax().item())
            selected_idx.append(best)
            selected_set.add(best)
            # Initialise sampled joint configurations from the MC mixture
            # of the first selected item: y_A^(k) ~ (1/T) sum_t p_t(y | x_first).
            t_choices = rng.integers(0, T, size=n_joint_samples)
            cls_probs = probs[best, t_choices, :].numpy()  # (K, C)
            cls_choices = np.array([
                rng.choice(C, p=cls_probs[k])
                for k in range(n_joint_samples)
            ])
            # log p(y_A^(k)) = log( (1/T) sum_t p_t(c_k | x_first) )
            mix = probs[best].mean(dim=0).numpy()  # (C,) marginal mixture
            log_pjoint_samples = np.log(mix[cls_choices] + eps).astype(np.float64)
            continue

        # For each remaining candidate x, evaluate the score increment.
        # H(y_A) is the mean negative log of the joint mixture density on
        # the K samples drawn so far.
        H_A = float(-np.mean(log_pjoint_samples))

        best_delta = -np.inf
        best_idx = -1
        # Re-sample classes for x given the already-drawn t indices, so
        # that the joint sample for y_x|y_A is consistent with the same
        # mixture component.  We pre-sample t indices once per outer step.
        if step == 1:
            joint_t = rng.integers(0, T, size=n_joint_samples)
        # Reuse joint_t from previous step — the joint expansion is
        # self-consistent because we always sample t i.i.d.

        for idx in range(N):
            if idx in selected_set:
                continue
            # Sample y_x^(k) ~ p_{joint_t[k]}(y | x_idx)
            cand_probs = probs[idx, joint_t, :].numpy()  # (K, C)
            cand_choices = np.array([
                rng.choice(C, p=cand_probs[k])
                for k in range(n_joint_samples)
            ])
            # log p(y_x^(k), y_A^(k)) = log p(y_A^(k)) + log p(y_x^(k))
            #   under the mixture, where p(y_x^(k)) = mean_t p_t(c_k | x_idx).
            mix_x = probs[idx].mean(dim=0).numpy()
            log_pjoint_new = log_pjoint_samples + np.log(mix_x[cand_choices] + eps)

            H_AX = float(-np.mean(log_pjoint_new))
            # Δa = [H(y_x, y_A) - H(y_A)] - E_ω[H(y_x | ω)]
            delta = (H_AX - H_A) - float(cond_entropy[idx])
            if delta > best_delta:
                best_delta = delta
                best_idx = idx

        if best_idx < 0:
            break

        # Commit best candidate: extend the joint samples in-place.
        cand_probs = probs[best_idx, joint_t, :].numpy()
        cand_choices = np.array([
            rng.choice(C, p=cand_probs[k]) for k in range(n_joint_samples)
        ])
        mix_x = probs[best_idx].mean(dim=0).numpy()
        log_pjoint_samples = log_pjoint_samples + np.log(mix_x[cand_choices] + eps)
        selected_idx.append(best_idx)
        selected_set.add(best_idx)

    return [paths[i] for i in selected_idx]
