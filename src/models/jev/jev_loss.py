"""Loss JEV : listwise sur les options + pénalité KL vers le modèle de base.

Principe (suite du paper "LLM-as-Jev", arXiv 2610.02076) :

Un LLM définit une distribution sur le PROCHAIN token. Pour en faire un
modèle de décision, on restreint cette distribution à un ensemble fini
d'options via des tokens "verbaliseurs" (ex: " blue" et " red").

    logits du dernier token          log-softmax restreint aux options
    ───────────────────────  ──────►  ────────────────────────────────────
    vocab entier (~150k tokens)       P(blue), P(red)  →  distribution de décision

La loss listwise compare cette distribution de décision à la cible
(one-hot ou soft), et une pénalité KL optionnelle maintient le modèle
proche des probabilités du modèle de base (préserve le calibrage et
évite l'oubli catastrophique).

Toutes les fonctions sont pures sur tenseurs : testables sans modèle.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def option_log_probs(
    next_token_logits: torch.Tensor,
    option_token_ids: list[int],
) -> torch.Tensor:
    """Extrait les log-probabilités des options depuis les logits du prochain token.

    Args:
        next_token_logits: Logits du prochain token, shape (batch, vocab_size).
            Typiquement logits[:, -1, :] d'un forward pass sur le prompt.
        option_token_ids: IDs des tokens verbaliseurs, un par option
            (ex: [id(" blue"), id(" red")]).

    Returns:
        Log-probabilités NORMALISÉES sur les options, shape (batch, n_options).
        La normalisation (log-softmax restreint) garantit que les probabilités
        des options somment à 1 — c'est la distribution de décision JEV.
    """
    option_logits = next_token_logits[:, option_token_ids]  # (batch, n_options)
    return F.log_softmax(option_logits.float(), dim=-1)


def decision_probs(
    next_token_logits: torch.Tensor,
    option_token_ids: list[int],
    temperature: float = 1.0,
) -> torch.Tensor:
    """Distribution de probabilités de décision sur les options.

    Args:
        next_token_logits: Logits du prochain token (batch, vocab_size).
        option_token_ids: IDs des tokens verbaliseurs.
        temperature: Temperatura de distillation. >1 adoucit la distribution
            (utile pour le calibrage), <1 la durcit.

    Returns:
        Probabilités (batch, n_options), somment à 1.
    """
    log_probs = option_log_probs(next_token_logits / temperature, option_token_ids)
    return log_probs.exp()


def listwise_loss(
    next_token_logits: torch.Tensor,
    option_token_ids: list[int],
    targets: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Loss listwise : cross-entropy entre la distribution de décision et la cible.

    Contraire à une cross-entropy token par token, la loss listwise optimise
    la distribution COMPLÈTE sur les options. Avec des cibles one-hot c'est
    -log P(bonne option) ; avec des cibles soft (label smoothing) c'est une
    cross-entropy soft qui encourage le calibrage.

    Args:
        next_token_logits: Logits du prochain token (batch, vocab_size).
        option_token_ids: IDs des tokens verbaliseurs.
        targets: Distribution cible (batch, n_options). One-hot ou soft.
            Doit sommer à 1 par ligne.
        temperature: Temperatura appliquée aux logits.

    Returns:
        Loss scalaire (moyenne sur le batch).
    """
    log_probs = option_log_probs(next_token_logits / temperature, option_token_ids)
    targets = targets.float().to(log_probs.device)
    # Cross-entropy soft : -sum(cible * log P)
    loss = -(targets * log_probs).sum(dim=-1)
    return loss.mean()


def kl_penalty(
    next_token_logits: torch.Tensor,
    reference_log_probs: torch.Tensor,
    option_token_ids: list[int],
    temperature: float = 1.0,
) -> torch.Tensor:
    """Pénalité KL : KL(π_finetuné || π_base) sur la distribution de décision.

    Mesure à quel point le modèle fine-tuné s'écarte des probabilités du
    modèle de base (figé). La minimiser préserve les connaissances générales
    et le calibrage du modèle de base.

    Args:
        next_token_logits: Logits du modèle fine-tuné (batch, vocab_size).
        reference_log_probs: Log-probs NORMALISÉES sur les options du modèle
            de base, shape (batch, n_options), déjà détachées (no_grad).
            Typiquement produites par option_log_probs() sur le modèle de base.
        option_token_ids: IDs des tokens verbaliseurs.
        temperature: Temperatura (doit être la même que pour reference).

    Returns:
        KL scalaire (moyenne sur le batch), toujours >= 0.
    """
    log_probs = option_log_probs(next_token_logits / temperature, option_token_ids)
    probs = log_probs.exp()
    reference_log_probs = reference_log_probs.float().to(log_probs.device)
    # KL(π || π_ref) = sum(π * (log π - log π_ref))
    kl = (probs * (log_probs - reference_log_probs)).sum(dim=-1)
    return kl.mean()


def jev_loss(
    next_token_logits: torch.Tensor,
    option_token_ids: list[int],
    targets: torch.Tensor,
    reference_log_probs: torch.Tensor | None = None,
    kl_weight: float = 0.0,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss JEV complète : listwise + pénalité KL optionnelle.

    Args:
        next_token_logits: Logits du prochain token du modèle fine-tuné.
        option_token_ids: IDs des tokens verbaliseurs.
        targets: Distribution cible (batch, n_options).
        reference_log_probs: Log-probs du modèle de base (optionnel,
            requis si kl_weight > 0).
        kl_weight: Poids de la pénalité KL. 0 = pas de pénalité.
        temperature: Temperatura de distillation.

    Returns:
        (loss totale, dictionnaire de métriques pour le logging).
    """
    lw = listwise_loss(next_token_logits, option_token_ids, targets, temperature)
    metrics = {"listwise": lw.item()}

    total = lw
    if kl_weight > 0:
        if reference_log_probs is None:
            raise ValueError("reference_log_probs requis quand kl_weight > 0")
        kl = kl_penalty(next_token_logits, reference_log_probs, option_token_ids, temperature)
        total = total + kl_weight * kl
        metrics["kl"] = kl.item()
        metrics["kl_weighted"] = (kl_weight * kl).item()

    metrics["total"] = total.item()
    return total, metrics


class JevLossComputer:
    """Helper qui calcule la loss JEV depuis un forward pass complet.

    Encapsule la logique : forward du modèle sur le prompt, extraction des
    logits du dernier token, calcul de la loss. Utilisé par la boucle
    d'entraînement et l'évaluation.

    Args:
        option_token_ids: IDs des tokens verbaliseurs (ex: " blue", " red").
        kl_weight: Poids de la pénalité KL (0 pour désactiver).
        temperature: Temperatura de distillation.
    """

    def __init__(
        self,
        option_token_ids: list[int],
        kl_weight: float = 0.0,
        temperature: float = 1.0,
    ):
        self.option_token_ids = option_token_ids
        self.kl_weight = kl_weight
        self.temperature = temperature

    def compute(
        self,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        targets: torch.Tensor,
        reference_model: torch.nn.Module | None = None,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        """Calcule la loss JEV pour un batch.

        Args:
            model: Modèle fine-tuné (avec adaptateurs LoRA).
            input_ids: Tokens du prompt (batch, seq_len).
            attention_mask: Masque d'attention (batch, seq_len).
            targets: Distribution cible (batch, n_options).
            reference_model: Modèle de base figé pour la KL (optionnel).

        Returns:
            (loss, métriques, probabilités de décision détachées).
        """
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        next_token_logits = outputs.logits[:, -1, :]

        reference_log_probs = None
        if self.kl_weight > 0 and reference_model is not None:
            with torch.no_grad():
                ref_outputs = reference_model(input_ids=input_ids, attention_mask=attention_mask)
                reference_log_probs = option_log_probs(
                    ref_outputs.logits[:, -1, :], self.option_token_ids
                )

        loss, metrics = jev_loss(
            next_token_logits,
            self.option_token_ids,
            targets,
            reference_log_probs=reference_log_probs,
            kl_weight=self.kl_weight,
            temperature=self.temperature,
        )
        probs = decision_probs(next_token_logits, self.option_token_ids, self.temperature)
        return loss, metrics, probs.detach()
