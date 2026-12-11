"""
Uncertainty sampling strategies for active learning.

Classic acquisition functions (Settles 2010):
    entropy          — Shannon entropy of the softmax distribution
    margin           — 1 - (top1 - top2) class probability gap
    least_confidence — 1 - max(softmax)

Bayesian Deep Active Learning:
    bald             — Bayesian Active Learning by Disagreement (Houlsby 2011)
                       BALD(x) = H[y|x,D] - E_{p(w)}[H[y|x,w]]
                                = H(mean(p_mc)) - mean(H(p_mc))
                       Also returns 'aleatoric' and 'epistemic' keys separately
                       (Kendall & Gal 2017 — "What Uncertainties Do We Need?")
    mc_entropy       — Entropy of mean prediction over T stochastic passes

Gradient-based + diversity:
    badge            — BADGE: gradient embedding + k-means++ diversity (Ash et al. 2020)
                       g_x = ∇_W CE(f(x), ŷ) = (p - e_ŷ) ⊗ z(x), W the output layer's weights
                       and z(x) its input;  diversity via k-means++ seeding
                       Use compute_badge_embeddings() then candidate_selector method='badge'

Ensemble-based:
    ensemble         — Deep Ensembles (Lakshminarayanan 2017): entropy of averaged
                       softmax over M independently trained models
                       compute_ensemble_uncertainty() takes the M models.

Single-pass deterministic:
    ddu              — Deep Deterministic Uncertainty (Mukhoti et al. 2023)
                       Fits a Gaussian per class in embedding space after training;
                       uncertainty = -log q(z), q(z) = Σ_c π_c N(z; μ_c, Σ_c) the density of
                       the class mixture, π_c the class frequencies
                       fit_ddu_model() then compute_ddu_uncertainty(); no MC dropout.

References:
    Settles (2010) "Active Learning Literature Survey."
    Houlsby et al. (2011) "Bayesian Active Learning" — arXiv:1112.5745.
    Ren et al. (2021) "A Survey of Deep Active Learning" — ACM Computing Surveys.
    Ash et al. (2020) "BADGE" — arXiv:1906.03671.
    Lakshminarayanan et al. (2017) "Deep Ensembles" — arXiv:1612.01474.
    Kendall & Gal (2017) "What Uncertainties Do We Need?" — arXiv:1703.04977.
    Mukhoti et al. (2023) "Deep Deterministic Uncertainty: A New Simple Baseline", CVPR — arXiv:2102.11582.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List, Literal, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


# The methods of compute_uncertainty (config.UNCERTAINTY_METHODS). BADGE, the ensembles
# and DDU have their own functions; the type used to list them, and the function to
# refuse them.
UncertaintyMethod = Literal[
    "entropy", "margin", "least_confidence", "bald", "mc_entropy",
]

# When method='bald', compute_uncertainty returns scores keyed by path.
# Aleatoric and epistemic components are returned separately via
# compute_uncertainty_bald_full() if needed.

# The dropout layers MC dropout samples with. Alpha dropout, for SELU networks, is not
# one of them and stays as it is.
DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)


def dropout_layers(model: nn.Module) -> List[nn.Module]:
    """The model's dropout layers, those MC dropout samples with (DROPOUT_TYPES).

    Layers only: dropout that a forward applies through torch.nn.functional, as
    torchvision's DenseNet does when its drop_rate is above 0, is not found.
    """
    return [m for m in model.modules() if isinstance(m, DROPOUT_TYPES)]


@contextlib.contextmanager
def _enable_dropout(model: nn.Module):
    """Temporarily set all Dropout layers to training mode for MC sampling.

    This is the standard approach for MC Dropout inference (Gal & Ghahramani 2016):
    keep the rest of the model in eval() but force stochastic dropout. Each image
    of a batch draws its own masks.
    """
    layers = dropout_layers(model)
    original_training = [m.training for m in layers]
    try:
        for m in layers:
            m.train()
        yield
    finally:
        for m, was_training in zip(layers, original_training):
            m.training = was_training


def _mc_passes(
    model: nn.Module,
    batch: torch.Tensor,
    n_passes: int,
    device: str,
    task: str,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Run T stochastic forward passes with dropout active.

    Returns:
        Tensor of shape (T, B, C) for classification or (T, B, C, H, W) for segmentation.
        Each pass i contains softmax probabilities.
    """
    results = []
    with _enable_dropout(model):
        for _ in range(n_passes):
            with torch.no_grad():
                logits = model(batch)
                if temperature != 1.0:
                    logits = logits / temperature
                if task == "segmentation":
                    p = torch.sigmoid(logits) if logits.shape[1] == 1 \
                        else F.softmax(logits, dim=1)
                else:
                    p = F.softmax(logits, dim=1)
            results.append(p)
    return torch.stack(results, dim=0)   # (T, B, C) or (T, B, C, H, W)


def _bald_score(
    probs_mc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bayesian Active Learning by Disagreement (BALD).

    Decomposes predictive uncertainty into epistemic and aleatoric components
    (Kendall & Gal 2017 — "What Uncertainties Do We Need in Bayesian Deep
    Learning for Computer Vision?", arXiv:1703.04977).

        Total uncertainty   H(y|x,D)  = H[mean(p_mc)]
        Aleatoric           E[H]       = mean(H(p_mc))   — irreducible data noise
        Epistemic / BALD    I(y;θ|x)  = Total - Aleatoric  — reducible model uncertainty

    Args:
        probs_mc: shape (T, B, C) — T MC passes, B images, C classes.

    Returns:
        Tuple of (bald, aleatoric, total) tensors, each shape (B,).
        bald      = epistemic uncertainty (informative for AL)
        aleatoric = irreducible noise (high for inherently ambiguous images)
        total     = H(mean prediction) = predictive entropy
    """
    eps = 1e-10
    mean_p = probs_mc.mean(dim=0)                                       # (B, C)
    H_total = -(mean_p.clamp(min=eps) * mean_p.clamp(min=eps).log()).sum(dim=1)  # (B,)
    H_each  = -(probs_mc.clamp(min=eps) * probs_mc.clamp(min=eps).log()).sum(dim=2)  # (T,B)
    H_aleatoric = H_each.mean(dim=0)                                    # (B,)
    bald = H_total - H_aleatoric                                        # (B,) epistemic
    return bald, H_aleatoric, H_total


# ---------------------------------------------------------------------------
# BADGE — Gradient embedding extraction (Ash et al. 2020)
# ---------------------------------------------------------------------------

def _output_linear(model: nn.Module) -> nn.Linear:
    """The model's last nn.Linear in module order, or ValueError when it has none."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise ValueError(
            "BADGE takes the gradient of the loss with respect to the weights of a linear "
            "output layer, and the model has no nn.Linear"
        )
    return linears[-1]


def compute_badge_embeddings(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    """BADGE gradient embeddings (Ash et al. 2020, ICLR; arXiv:1906.03671).

    For an image x, let p be the model's class probabilities, ŷ = argmax p its predicted
    class and z(x) the input of the output layer (the penultimate features, of dimension
    d). The gradient of the cross-entropy at the predicted label with respect to the
    output layer's weights W (K × d) has the blocks

        (g_x)_i = (p_i - 1[ŷ = i]) · z(x),    i = 1..K        (their eq. 1)

    that is g_x = (p - e_ŷ) ⊗ z(x), returned flattened class by class (K·d values). The
    bias is left out, as in the paper's model f = softmax(W z). No backward pass is
    needed.

    The norm of g_x is a lower bound of the norm of the gradient that the true label
    would give (their Proposition 1), so a confident prediction gives a short vector;
    k-means++ seeding on the embeddings (``select_candidates(method='badge')``) then
    favours images that are both uncertain and unlike one another.

    An embedding has K·d values: 5,632 for 11 classes on a ResNet-18 (d = 512), 22,528
    on a ResNet-50 (d = 2,048).

    The function used to return (p - e_ŷ)ᵀ W, the gradient with respect to the features,
    which depends on the image only through its probabilities.

    Args:
        model:      Classifier whose output is the output of its last nn.Linear (the
                    class logits), as the ResNets and the DenseNet of model_loader.
                    ValueError otherwise.
        dataloader: Yields (tensor, path) batches.
        device:     Torch device string.

    Returns:
        Dict mapping image_path -> gradient embedding (1-D float32 array of K·d values).
    """
    model.eval()
    model.to(device)
    head = _output_linear(model)
    seen: Dict[str, torch.Tensor] = {}

    def keep(_module, inputs, output):
        seen["z"], seen["out"] = inputs[0].detach(), output.detach()

    embeddings: Dict[str, np.ndarray] = {}
    handle = head.register_forward_hook(keep)
    try:
        with torch.no_grad():
            for tensors, paths in tqdm(dataloader, desc="BADGE embeddings", leave=False):
                logits = model(tensors.to(device))                    # (B, K)
                z, out = seen["z"], seen["out"]
                if logits.dim() != 2 or out.shape != logits.shape or not torch.equal(out, logits):
                    raise ValueError(
                        "BADGE needs the model's output to be the output of its last "
                        "nn.Linear (the class logits); this model returns something else"
                    )
                residual = F.softmax(logits, dim=1)                   # p, then p - e_ŷ
                residual[torch.arange(len(residual)), residual.argmax(dim=1)] -= 1.0
                z = z.reshape(len(z), -1)                             # (B, d)
                grads = (residual[:, :, None] * z[:, None, :]).reshape(len(z), -1)
                for path, g in zip(paths, grads.cpu().numpy().astype(np.float32)):
                    embeddings[path] = g
    finally:
        handle.remove()
    return embeddings


# ---------------------------------------------------------------------------
# Deep Ensembles (Lakshminarayanan et al. 2017)
# ---------------------------------------------------------------------------

def compute_ensemble_uncertainty(
    models: List[nn.Module],
    dataloader: DataLoader,
    device: str = "cpu",
    normalize: bool = True,
) -> Dict[str, float]:
    """Uncertainty via Deep Ensembles (Lakshminarayanan et al. 2017, arXiv:1612.01474).

    Given M models trained independently (this function trains none), the score is
    the entropy of their averaged softmax:

        p̄(y|x) = (1/M) Σ_m softmax(f_m(x))
        H_ensemble(x) = -Σ_c p̄_c log p̄_c    (predictive entropy)

    Deep Ensembles typically outperform MC Dropout on calibration under
    dataset shift (Ovadia et al. 2019) and is embarrassingly parallelizable.

    Args:
        models:     List of M independently trained models (same classes).
        dataloader: Yields (tensor, path) batches.
        device:     Torch device string.
        normalize:  Divide entropy by log(C) → [0,1].

    Returns:
        Dict mapping image_path -> ensemble entropy score.
    """
    for m in models:
        m.eval()
        m.to(device)

    scores: Dict[str, float] = {}

    for tensors, paths in tqdm(dataloader, desc="Ensemble uncertainty", leave=False):
        tensors = tensors.to(device)
        all_probs = []

        with torch.no_grad():
            for m in models:
                logits = m(tensors)
                all_probs.append(F.softmax(logits, dim=1))   # (B, C)

        # Average over ensemble members
        mean_p = torch.stack(all_probs, dim=0).mean(dim=0)   # (B, C)

        # Predictive entropy
        eps = 1e-10
        H = -(mean_p.clamp(min=eps) * mean_p.clamp(min=eps).log()).sum(dim=1)  # (B,)

        if normalize and mean_p.shape[1] > 1:
            H = H / torch.tensor(mean_p.shape[1], dtype=torch.float).log()

        for path, score in zip(paths, H.cpu().tolist()):
            scores[path] = float(score)

    return scores


# ---------------------------------------------------------------------------
# DDU — Deep Deterministic Uncertainty (Mukhoti et al. 2023)
# ---------------------------------------------------------------------------

def fit_ddu_model(
    embeddings: Dict[str, np.ndarray],
    labels: Dict[str, int],
    jitter: float = 1e-6,
) -> Dict[str, object]:
    """Fit the class Gaussians of DDU on labeled embeddings (Mukhoti et al. 2023).

    After training, DDU fits a Gaussian discriminant analysis on the features of the
    training set, in one pass: one Gaussian per class, with the class's own mean and
    covariance, and the class frequencies as mixture weights (their §3; Algorithm 1,
    lines 5-7, in their Appendix C):

        μ_c = mean of z over class c,   Σ_c = sample covariance of z over class c,
        π_c = n_c / n.

    ``jitter`` is added to the diagonal of every Σ_c so that it can be factorised. A
    class with fewer images than the embedding has dimensions has a singular sample
    covariance: the jitter then decides the density of every point off the span of
    that class's images, and the scores mean little. Reduce the dimension first (PCA,
    say) when labels are that few.

    A covariance needs 2 images: a class with 1 image is left out of the mixture, with
    a warning, and listed under ``left_out``. It used to get a Gaussian of identity
    covariance, and a class id without any image one at the origin.

    DDU relies on a feature extractor TRAINED with residual connections and spectral
    normalisation (their §3), for distances in feature space to mean something; this
    function only fits the Gaussians. Single forward pass, no MC dropout.

    Args:
        embeddings: Dict path -> embedding array (d,) for labeled images.
        labels:     Dict path -> class id for the same labeled images.
        jitter:     Added to the diagonal of each covariance.

    Returns:
        Dict with 'classes' (the ids of the fitted classes), 'log_priors' (log π_c),
        'means', 'cholesky' (the lower Cholesky factors of the Σ_c), 'left_out' and
        'dim'.
    """
    import warnings

    paths = [p for p in embeddings if p in labels]
    if not paths:
        raise ValueError("DDU needs labeled embeddings: none of the embeddings has a label")
    Z = np.stack([np.asarray(embeddings[p], dtype=np.float64) for p in paths])   # (N, d)
    y = np.array([labels[p] for p in paths])
    d = Z.shape[1]

    classes, log_priors, means, cholesky, left_out = [], [], [], [], []
    for c in np.unique(y):
        Z_c = Z[y == c]
        if len(Z_c) < 2:
            left_out.append(c.item())
            continue
        mu_c = Z_c.mean(axis=0)
        diff = Z_c - mu_c
        cov_c = diff.T @ diff / (len(Z_c) - 1) + jitter * np.eye(d)
        try:
            cholesky.append(np.linalg.cholesky(cov_c))
        except np.linalg.LinAlgError as err:
            raise ValueError(
                f"the covariance of class {c.item()!r} is not positive definite with "
                f"jitter={jitter}: raise the jitter or reduce the dimension"
            ) from err
        classes.append(c.item())
        means.append(mu_c)
        log_priors.append(float(np.log(len(Z_c) / len(Z))))
    if not classes:
        raise ValueError("DDU needs at least one class with 2 labeled images")
    if left_out:
        warnings.warn(
            f"DDU: classes {left_out} have a single labeled image and are left out of "
            "the mixture",
            UserWarning,
            stacklevel=2,
        )

    return {
        "classes": classes,
        "log_priors": log_priors,
        "means": means,
        "cholesky": cholesky,
        "left_out": left_out,
        "dim": d,
    }


def apply_spectral_normalization(
    model: nn.Module,
    skip_final_layer: bool = True,
) -> nn.Module:
    """Wrap the model's Conv2d and Linear layers in spectral normalization, BEFORE training.

    DDU trains its feature extractor with residual connections and spectral
    normalization, so that distances between inputs are reflected in feature space
    ("sensitivity and smoothness", Mukhoti et al. 2023, §3); only the class Gaussians
    are fitted after training (fit_ddu_model).

    Uses torch.nn.utils.spectral_norm (Miyato et al. 2018), which divides a layer's
    weight by an estimate of its largest singular value at every forward. That changes
    the function of a network trained without it: wrap a fresh model, then train it.
    For a Conv2d, the weight is normalized as a matrix (out_channels × the rest), which
    is not the operator norm of the convolution.

    Args:
        model:            PyTorch model (ResNet, DenseNet, etc.).
        skip_final_layer: If True, skip the final Linear classifier (fc / classifier).
                          Default True — we want distance-aware features, not logits.

    Returns:
        Model with spectral normalization applied (in-place).
    """
    from torch.nn.utils import spectral_norm

    # The final classifier layer to skip: the last Linear in the model's module order.
    # It was the largest name in string order, where "2" comes after "10".
    skip_names = set()
    if skip_final_layer:
        linears = [name for name, module in model.named_modules()
                   if isinstance(module, nn.Linear)]
        if linears:
            skip_names = {linears[-1]}

    n_normalized = n_already = 0
    for name, module in model.named_modules():
        if name in skip_names:
            continue
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # spectral_norm keeps the raw weight as weight_orig. A layer that has one is
            # normalized already, and is counted apart; any other error raises (a try
            # used to pass over every error, as if the layer had been normalized before).
            if hasattr(module, "weight_orig"):
                n_already += 1
                continue
            spectral_norm(module, name="weight")
            n_normalized += 1

    print(f"[uncertainty] Spectral normalization applied to {n_normalized} layers"
          + (f" ({n_already} already normalized)" if n_already else "")
          + " (Mukhoti et al. 2023 — DDU)")
    return model


def compute_ddu_uncertainty(
    embeddings: Dict[str, np.ndarray],
    ddu_model: Dict[str, object],
) -> Dict[str, float]:
    """DDU's epistemic uncertainty of each image: the negative log density of its
    embedding under the class mixture of :func:`fit_ddu_model`,

        uncertainty(x) = -log q(z),    q(z) = Σ_c π_c N(z; μ_c, Σ_c)

    the marginal likelihood of the feature representation (Mukhoti et al. 2023, §3).
    A low density, hence a high score, marks an embedding far from the training
    features of every fitted class; their active learning acquires the images of
    highest epistemic uncertainty (their §4.1). For aleatoric uncertainty DDU uses the
    entropy of the softmax (their §3): ``compute_uncertainty(method='entropy')``.

    The score used to be -max_c log N(z; μ_c, Σ_c) without the Gaussian's constant:
    the nearest class alone, whatever its frequency.

    Args:
        embeddings: Dict path -> (d,) embedding for unlabeled images.
        ddu_model:  Output of fit_ddu_model().

    Returns:
        Dict mapping path -> DDU uncertainty score (higher = more uncertain).
    """
    from scipy.linalg import solve_triangular
    from scipy.special import logsumexp

    paths = list(embeddings)
    if not paths:
        return {}
    Z = np.stack([np.asarray(embeddings[p], dtype=np.float64) for p in paths])   # (N, d)
    d = ddu_model["dim"]
    if Z.shape[1] != d:
        raise ValueError(f"embeddings of dimension {Z.shape[1]}, the model was fitted on {d}")

    log_joint = np.empty((len(Z), len(ddu_model["classes"])))    # log π_c + log N(z; μ_c, Σ_c)
    for j, (log_prior, mu, L) in enumerate(zip(ddu_model["log_priors"], ddu_model["means"],
                                               ddu_model["cholesky"])):
        whitened = solve_triangular(L, (Z - mu).T, lower=True)   # (d, N): L⁻¹ (z - μ_c)
        maha2 = (whitened ** 2).sum(axis=0)
        log_det = 2.0 * np.log(np.diag(L)).sum()
        log_joint[:, j] = log_prior - 0.5 * (d * np.log(2.0 * np.pi) + log_det + maha2)
    scores = -logsumexp(log_joint, axis=1)
    return {path: float(score) for path, score in zip(paths, scores)}


def _mc_entropy_score(probs_mc: torch.Tensor) -> torch.Tensor:
    """Entropy of the mean MC prediction (simpler Bayesian approximation).

    Captures both epistemic and aleatoric uncertainty but does not separate them.

    Args:
        probs_mc: shape (T, B, C)

    Returns:
        Tensor shape (B,)
    """
    mean_p = probs_mc.mean(dim=0)
    eps = 1e-10
    return -(mean_p.clamp(min=eps) * mean_p.clamp(min=eps).log()).sum(dim=1)


def compute_uncertainty(
    model: nn.Module,
    dataloader: DataLoader,
    method: UncertaintyMethod = "entropy",
    device: str = "cpu",
    task: str = "classification",
    normalize: bool = True,
    n_mc_passes: int = 10,
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Compute an uncertainty score for every image in the dataloader.

    Args:
        model:       PyTorch model in eval() mode. Must return logits.
        dataloader:  Yields (tensor, path) batches (as from SteelDefectDataset).
        method:      Acquisition function. One of:
                     'entropy', 'margin', 'least_confidence' — deterministic (Settles 2010)
                     'bald', 'mc_entropy' — MC Dropout (Houlsby 2011, Gal 2016)
                     'badge' — use compute_badge_embeddings() instead (Ash 2020)
                     'ensemble' — use compute_ensemble_uncertainty() instead
                     'ddu' — use compute_ddu_uncertainty() instead (Mukhoti 2023)
        device:      Torch device string.
        task:        'classification' or 'segmentation'.
        normalize:   If True, divide entropy-based scores by log(n_classes) → [0,1].
        n_mc_passes: Number of Monte Carlo dropout passes (used by 'bald', 'mc_entropy').
        temperature: Temperature scaling (Guo 2017, Minderer 2021).
                     Divides logits by T before softmax: p = softmax(z/T).
                     T > 1 softens predictions (reduces overconfidence).
                     Default 1.0 (no scaling). Set from TemperatureScaler.temperature_.

    Returns:
        Dict mapping image_path -> uncertainty_score (float, higher = more uncertain).
        For method='bald': also stores aleatoric/epistemic via
        compute_uncertainty_bald_full() if the decomposition is needed.
    """
    if method in ("badge", "ensemble", "ddu"):
        raise ValueError(
            f"Method '{method}' requires dedicated functions: "
            "compute_badge_embeddings() / compute_ensemble_uncertainty() / "
            "compute_ddu_uncertainty(). See module docstring."
        )

    model.eval()
    model.to(device)

    mc_methods = {"bald", "mc_entropy"}

    if method in mc_methods:
        import warnings
        if not dropout_layers(model):
            warnings.warn(
                f"'{method}' requires dropout layers for MC sampling, but model "
                f"has none. All {n_mc_passes} passes will be deterministic — "
                f"BALD scores will be ~0. Consider using method='entropy'.",
                UserWarning,
                stacklevel=2,
            )

    scores: Dict[str, float] = {}

    for tensors, paths in tqdm(dataloader, desc=f"Uncertainty [{method}]", leave=False):
        tensors = tensors.to(device)

        if method in mc_methods:
            probs_mc = _mc_passes(model, tensors, n_mc_passes, device, task, temperature)  # (T,B,C)
            if method == "bald":
                bald, _aleatoric, _total = _bald_score(probs_mc)
                batch_scores = bald
            else:
                batch_scores = _mc_entropy_score(probs_mc)
        else:
            with torch.no_grad():
                logits = model(tensors)
                # Temperature scaling (Guo 2017, Minderer 2021)
                if temperature != 1.0:
                    logits = logits / temperature
                if task == "segmentation":
                    probs = torch.sigmoid(logits) if logits.shape[1] == 1 \
                        else F.softmax(logits, dim=1)
                else:
                    probs = F.softmax(logits, dim=1)

            if method == "entropy":
                batch_scores = _entropy_score(probs) if task == "classification" \
                    else _entropy_score_segmentation(probs)
            elif method == "margin":
                batch_scores = _margin_score(probs) if task == "classification" \
                    else _margin_score_segmentation(probs)
            elif method == "least_confidence":
                batch_scores = _least_confidence_score(probs)
            else:
                raise ValueError(
                    f"Unknown uncertainty method '{method}'. "
                    "Choose: entropy, margin, least_confidence, bald, mc_entropy"
                )

        if normalize and method in {"entropy", "bald", "mc_entropy"}:
            n_classes = probs_mc.shape[2] if method in mc_methods else probs.shape[1]
            if n_classes > 1:
                batch_scores = batch_scores / torch.tensor(n_classes, dtype=torch.float).log()

        for path, score in zip(paths, batch_scores.cpu().tolist()):
            scores[path] = float(score)

    return scores


def compute_uncertainty_bald_full(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
    n_mc_passes: int = 10,
    normalize: bool = True,
    temperature: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """BALD with full aleatoric/epistemic decomposition (Kendall & Gal 2017).

    Returns per-image dict with keys:
        'epistemic'  — BALD score = mutual information I(y;θ|x) = reducible uncertainty
        'aleatoric'  — E[H] = irreducible data noise
        'total'      — H(mean prediction) = full predictive entropy

    High epistemic → model needs more data for this image (good AL candidate).
    High aleatoric → image is inherently ambiguous regardless of training data.

    Args:
        model:       PyTorch model in eval() mode.
        dataloader:  Yields (tensor, path) batches.
        device:      Torch device string.
        n_mc_passes: Number of MC Dropout passes (T=10 recommended, T=20 for precision).
        normalize:   Divide all three scores by log(C) → [0,1].

    Returns:
        Dict[path -> {'epistemic': float, 'aleatoric': float, 'total': float}]
    """
    model.eval()
    model.to(device)
    results: Dict[str, Dict[str, float]] = {}

    for tensors, paths in tqdm(dataloader, desc="BALD (full decomposition)", leave=False):
        tensors = tensors.to(device)
        probs_mc = _mc_passes(model, tensors, n_mc_passes, device, "classification", temperature)
        bald, aleatoric, total = _bald_score(probs_mc)

        if normalize and probs_mc.shape[2] > 1:
            log_c = torch.tensor(probs_mc.shape[2], dtype=torch.float).log()
            bald      = bald      / log_c
            aleatoric = aleatoric / log_c
            total     = total     / log_c

        for path, ep, al, tot in zip(
            paths,
            bald.cpu().tolist(),
            aleatoric.cpu().tolist(),
            total.cpu().tolist(),
        ):
            results[path] = {"epistemic": float(ep), "aleatoric": float(al), "total": float(tot)}

    return results


# ---------------------------------------------------------------------------
# Classic acquisition functions (single forward pass)
# ---------------------------------------------------------------------------

def _entropy_score(probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy. Shape: (B, C) -> (B,)"""
    p = probs.clamp(min=1e-10)
    return -(p * p.log()).sum(dim=1)


def _entropy_score_segmentation(probs: torch.Tensor) -> torch.Tensor:
    """Mean pixel entropy for segmentation. Shape: (B, C, H, W) -> (B,)"""
    p = probs.clamp(min=1e-10)
    pixel_entropy = -(p * p.log()).sum(dim=1)   # (B, H, W)
    return pixel_entropy.mean(dim=[1, 2])        # (B,)


def _margin_score(probs: torch.Tensor) -> torch.Tensor:
    """1 - (top1 - top2). Higher = more uncertain. Shape: (B, C) -> (B,)"""
    if probs.shape[1] == 1:
        p = probs[:, 0]
        return 1.0 - (2.0 * p - 1.0).abs()
    top2 = probs.topk(k=2, dim=1).values
    return 1.0 - (top2[:, 0] - top2[:, 1])


def _margin_score_segmentation(probs: torch.Tensor) -> torch.Tensor:
    """Mean pixel margin for segmentation. Shape: (B, C, H, W) -> (B,)"""
    B, C, H, W = probs.shape
    flat = probs.view(B, C, -1)
    if C == 1:
        p = flat[:, 0, :]
        pixel_margin = 1.0 - (2.0 * p - 1.0).abs()
        return pixel_margin.mean(dim=1)
    top2 = flat.topk(k=2, dim=1).values
    return (1.0 - (top2[:, 0, :] - top2[:, 1, :])).mean(dim=1)


def _least_confidence_score(probs: torch.Tensor) -> torch.Tensor:
    """1 - max(prob). Works for classification and segmentation."""
    if probs.ndim == 4:
        max_conf = probs.max(dim=1).values.mean(dim=[1, 2])
    else:
        max_conf = probs.max(dim=1).values
    return 1.0 - max_conf


# ---------------------------------------------------------------------------
# BatchBALD (Kirsch et al. 2019)
# ---------------------------------------------------------------------------

def compute_batchbald_scores(
    model: nn.Module,
    dataloader: DataLoader,
    batch_size: int = 10,
    n_mc_passes: int = 10,
    device: str = "cpu",
) -> List[str]:
    """BALD + KL-diversity heuristic (NOT canonical BatchBALD).

    IMPORTANT — scientific rigor note:
    This is NOT the canonical BatchBALD from Kirsch et al. 2019. That
    algorithm greedily maximises the joint mutual information
    I(y_B; theta | x_B, D), with a (1 - 1/e) guarantee for the greedy
    selection (their §3.2). Computed exactly, the joint entropy sums over
    the C^|B| label configurations of the batch, each averaged over the MC
    samples; they sample configurations instead once there are too many
    (their §3.3-3.4).

    What this function actually does (approximation):
        score(x | B) = BALD(x) + mean_{s in B} KL(p(y|x) || p(y|s))

    i.e. individual BALD plus a pairwise KL diversity term. This biases
    selection toward uncertain AND mutually dissimilar samples, but it
    is a heuristic — not information-theoretically optimal. The KL is taken
    pass by pass between predictions made under different dropout masks
    (each image draws its own), so even an exact copy of a selected image
    gets a diversity bonus; nothing here measures how close the selection
    comes to BatchBALD's.

    Algorithm (this heuristic):
        1. Run T MC forward passes to get probability tensor P (N, T, C)
        2. Compute individual BALD scores per sample
        3. Greedy pick: first sample = argmax BALD; subsequent =
           argmax (BALD + mean KL to already-selected)

    Reference (canonical algorithm this approximates):
        Kirsch et al. (2019) "BatchBALD: Efficient and Diverse Batch
        Acquisition for Deep Bayesian Active Learning" — arXiv:1906.08158.
        BatchBALD itself is uncertainty_batch.compute_batchbald_canonical
        (consistent MC dropout, then the joint entropies computed exactly or
        by importance sampling, as Kirsch et al. do).

    Args:
        model:        PyTorch model (must have dropout layers for MC sampling).
        dataloader:   Yields (tensor, path) batches.
        batch_size:   Number of samples to select (default 10).
        n_mc_passes:  Number of MC dropout passes (default 10).
        device:       Torch device string.

    Returns:
        List of `batch_size` image paths, ordered by selection order.
    """
    model.eval()
    model.to(device)

    # Step 1: Collect MC probability tensor for all images
    all_probs = []  # list of (T, C) per image
    all_paths = []

    with _enable_dropout(model):
        for tensors, paths in tqdm(dataloader, desc="BatchBALD [MC passes]", leave=False):
            tensors = tensors.to(device)
            B = tensors.shape[0]
            mc_probs = torch.zeros(n_mc_passes, B, 1, device="cpu")

            for t in range(n_mc_passes):
                with torch.no_grad():
                    logits = model(tensors)
                    probs = F.softmax(logits, dim=1)
                    if t == 0:
                        C = probs.shape[1]
                        mc_probs = torch.zeros(n_mc_passes, B, C, device="cpu")
                    mc_probs[t] = probs.cpu()

            for i, path in enumerate(paths):
                all_probs.append(mc_probs[:, i, :])  # (T, C)
                all_paths.append(path)

    N = len(all_paths)
    if N == 0 or batch_size <= 0:
        return []

    # Stack into (N, T, C)
    prob_tensor = torch.stack(all_probs, dim=0)  # (N, T, C)
    C = prob_tensor.shape[2]
    eps = 1e-10

    # Step 2: Compute individual BALD scores for initial ranking
    mean_probs = prob_tensor.mean(dim=1)  # (N, C)
    total_entropy = -(mean_probs.clamp(min=eps) * mean_probs.clamp(min=eps).log()).sum(dim=1)
    per_pass_entropy = -(prob_tensor.clamp(min=eps) * prob_tensor.clamp(min=eps).log()).sum(dim=2)
    expected_entropy = per_pass_entropy.mean(dim=1)
    individual_bald = total_entropy - expected_entropy  # (N,)

    # Step 3: greedy selection, as in Kirsch et al. 2019 (§3.2), but scoring
    # each candidate by its BALD plus its mean KL to the images already
    # selected, in place of the joint mutual information (§3.3).
    selected_indices: List[int] = []
    remaining = set(range(N))

    # Pre-compute: log of mean prediction per sample (for conditional entropy)
    # Initial selection: highest individual BALD score
    for step in range(min(batch_size, N)):
        if step == 0:
            # First pick: just use individual BALD
            best_idx = int(individual_bald.argmax().item())
        else:
            # For subsequent picks, favor candidates dissimilar to already selected
            # KL(candidate || selected) is high when candidate differs from selected
            # Score = BALD(x) + mean_KL_diversity(x, selected)
            best_score = -float("inf")
            best_idx = -1
            for idx in remaining:
                cand_probs = prob_tensor[idx]  # (T, C)
                diversity = 0.0
                for sel_idx in selected_indices:
                    sel_probs = prob_tensor[sel_idx]  # (T, C)
                    # Mean KL divergence across MC passes
                    kl = (cand_probs.clamp(min=eps) *
                          (cand_probs.clamp(min=eps).log() -
                           sel_probs.clamp(min=eps).log())).sum(dim=1).mean()
                    diversity += float(kl)
                diversity /= len(selected_indices)
                # Score: high individual MI + diversity from selected (KL divergence)
                score = float(individual_bald[idx]) + diversity
                if score > best_score:
                    best_score = score
                    best_idx = idx

        if best_idx < 0:
            break
        selected_indices.append(best_idx)
        remaining.discard(best_idx)

    return [all_paths[i] for i in selected_indices]
