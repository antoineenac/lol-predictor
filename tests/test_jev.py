"""Tests de la loss JEV et du dataset — sur CPU, sans modèle lourd.

La loss JEV est une fonction pure de logits : on la teste avec des tenseurs
factices, y compris un test de descente de gradient qui vérifie que la loss
oriente bien l'apprentissage dans le bon sens.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.jev.jev_loss import (
    option_log_probs,
    decision_probs,
    listwise_loss,
    kl_penalty,
    jev_loss,
)
from src.models.jev.dataset import jev_collate_fn, find_verbalizer_tokens

# Vocab factice : 1000 tokens, options = tokens 10 (blue) et 20 (red)
VOCAB = 1000
BLUE_ID, RED_ID = 10, 20
OPTIONS = [BLUE_ID, RED_ID]


def make_logits(blue_logit: float, red_logit: float, batch: int = 1) -> torch.Tensor:
    """Crée des logits factices où seuls les tokens blue/red ont des valeurs."""
    logits = torch.full((batch, VOCAB), -10.0)
    logits[:, BLUE_ID] = blue_logit
    logits[:, RED_ID] = red_logit
    return logits


# ---------------------------------------------------------------------------
# option_log_probs / decision_probs
# ---------------------------------------------------------------------------

class TestOptionProbs:
    def test_probs_sum_to_one(self):
        logits = make_logits(2.0, 1.0, batch=4)
        probs = decision_probs(logits, OPTIONS)
        assert probs.shape == (4, 2)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(4))

    def test_higher_logit_gives_higher_prob(self):
        logits = make_logits(3.0, 1.0)
        probs = decision_probs(logits, OPTIONS)
        assert probs[0, 0] > probs[0, 1]  # blue > red

    def test_equal_logits_give_uniform(self):
        logits = make_logits(1.0, 1.0)
        probs = decision_probs(logits, OPTIONS)
        assert probs[0, 0] == pytest.approx(0.5)
        assert probs[0, 1] == pytest.approx(0.5)

    def test_temperature_softens_distribution(self):
        logits = make_logits(4.0, 0.0)
        probs_t1 = decision_probs(logits, OPTIONS, temperature=1.0)
        probs_t5 = decision_probs(logits, OPTIONS, temperature=5.0)
        # Température élevée → distribution plus proche de l'uniforme
        assert abs(probs_t5[0, 0] - 0.5) < abs(probs_t1[0, 0] - 0.5)

    def test_option_log_probs_are_normalized(self):
        logits = make_logits(2.0, 1.0)
        log_probs = option_log_probs(logits, OPTIONS)
        assert torch.allclose(log_probs.exp().sum(dim=-1), torch.ones(1))


# ---------------------------------------------------------------------------
# listwise_loss
# ---------------------------------------------------------------------------

class TestListwiseLoss:
    def test_low_loss_when_correct_and_confident(self):
        logits = make_logits(5.0, 0.0)  # blue très probable
        targets = torch.tensor([[1.0, 0.0]])  # blue a gagné
        loss = listwise_loss(logits, OPTIONS, targets)
        assert loss.item() < 0.1

    def test_high_loss_when_wrong_and_confident(self):
        logits = make_logits(5.0, 0.0)  # blue très probable
        targets = torch.tensor([[0.0, 1.0]])  # mais red a gagné !
        loss = listwise_loss(logits, OPTIONS, targets)
        assert loss.item() > 3.0

    def test_loss_decreases_as_prediction_improves(self):
        targets = torch.tensor([[1.0, 0.0]])
        losses = [
            listwise_loss(make_logits(b, 0.0), OPTIONS, targets).item()
            for b in [0.0, 1.0, 2.0, 4.0]
        ]
        assert losses == sorted(losses, reverse=True)  # Strictement décroissant

    def test_soft_targets(self):
        """Les cibles soft (label smoothing) donnent une loss intermédiaire."""
        logits = make_logits(2.0, 1.0)
        hard = listwise_loss(logits, OPTIONS, torch.tensor([[1.0, 0.0]]))
        soft = listwise_loss(logits, OPTIONS, torch.tensor([[0.9, 0.1]]))
        assert soft.item() > hard.item()  # Cible soft = moins pénalisée si bon
        # Vérifie surtout que ça ne plante pas et reste positif
        assert soft.item() > 0


# ---------------------------------------------------------------------------
# kl_penalty
# ---------------------------------------------------------------------------

class TestKLPenalty:
    def test_zero_when_identical(self):
        logits = make_logits(2.0, 1.0)
        ref = option_log_probs(logits, OPTIONS).detach()
        kl = kl_penalty(logits, ref, OPTIONS)
        assert kl.item() == pytest.approx(0.0, abs=1e-6)

    def test_positive_when_diverging(self):
        logits = make_logits(4.0, 0.0)
        ref = option_log_probs(make_logits(0.0, 4.0), OPTIONS).detach()
        kl = kl_penalty(logits, ref, OPTIONS)
        assert kl.item() > 0.5

    def test_kl_increases_with_divergence(self):
        ref = option_log_probs(make_logits(1.0, 1.0), OPTIONS).detach()
        kl_small = kl_penalty(make_logits(1.5, 1.0), ref, OPTIONS).item()
        kl_large = kl_penalty(make_logits(4.0, 1.0), ref, OPTIONS).item()
        assert kl_large > kl_small


# ---------------------------------------------------------------------------
# jev_loss complète
# ---------------------------------------------------------------------------

class TestJevLoss:
    def test_requires_reference_when_kl_enabled(self):
        logits = make_logits(2.0, 1.0)
        targets = torch.tensor([[1.0, 0.0]])
        with pytest.raises(ValueError, match="reference_log_probs"):
            jev_loss(logits, OPTIONS, targets, reference_log_probs=None, kl_weight=0.5)

    def test_total_combines_listwise_and_kl(self):
        logits = make_logits(2.0, 1.0)
        targets = torch.tensor([[1.0, 0.0]])
        ref = option_log_probs(make_logits(1.0, 1.0), OPTIONS).detach()

        total, metrics = jev_loss(logits, OPTIONS, targets, ref, kl_weight=0.5)
        assert "listwise" in metrics
        assert "kl" in metrics
        assert "total" in metrics
        expected = metrics["listwise"] + 0.5 * metrics["kl"]
        assert metrics["total"] == pytest.approx(expected)

    def test_kl_weight_zero_ignores_reference(self):
        logits = make_logits(2.0, 1.0)
        targets = torch.tensor([[1.0, 0.0]])
        total, metrics = jev_loss(logits, OPTIONS, targets, kl_weight=0.0)
        assert "kl" not in metrics
        assert metrics["total"] == pytest.approx(metrics["listwise"])


# ---------------------------------------------------------------------------
# Descente de gradient : la loss oriente bien l'apprentissage
# ---------------------------------------------------------------------------

class TestGradientFlow:
    def test_gradient_descent_reduces_loss(self):
        """Quelques steps de gradient sur les logits doivent réduire la loss.

        C'est LE test qui valide que la loss est différentiable et qu'elle
        pousse le modèle vers la bonne décision.
        """
        torch.manual_seed(42)
        # Logits apprenables : on part d'une prédiction fausse et confiante
        raw = torch.full((1, VOCAB), -10.0, requires_grad=True)
        with torch.no_grad():
            raw[0, BLUE_ID] = 0.0
            raw[0, RED_ID] = 4.0  # red favorité alors que blue a gagné

        targets = torch.tensor([[1.0, 0.0]])  # blue a gagné
        optimizer = torch.optim.SGD([raw], lr=0.5)

        initial_loss = listwise_loss(raw, OPTIONS, targets).item()
        for _ in range(50):
            optimizer.zero_grad()
            loss = listwise_loss(raw, OPTIONS, targets)
            loss.backward()
            optimizer.step()

        final_loss = listwise_loss(raw, OPTIONS, targets).item()
        assert final_loss < initial_loss
        assert final_loss < 0.5  # A bien convergé vers la bonne réponse

        # Et la probabilité de blue a augmenté
        probs = decision_probs(raw.detach(), OPTIONS)
        assert probs[0, 0] > 0.9


# ---------------------------------------------------------------------------
# Dataset : collate et verbaliseurs
# ---------------------------------------------------------------------------

class TestCollate:
    def test_left_padding_keeps_last_real_token_at_end(self):
        """Le padding à gauche garantit que logits[:, -1] = dernier vrai token."""
        batch = [
            {
                "input_ids": torch.tensor([1, 2, 3]),  # Séquence courte
                "attention_mask": torch.tensor([1, 1, 1]),
                "targets": torch.tensor([1.0, 0.0]),
                "winner": 0,
            },
            {
                "input_ids": torch.tensor([4, 5, 6, 7, 8]),  # Séquence longue
                "attention_mask": torch.tensor([1, 1, 1, 1, 1]),
                "targets": torch.tensor([0.0, 1.0]),
                "winner": 1,
            },
        ]
        result = jev_collate_fn(batch, pad_token_id=0)

        assert result["input_ids"].shape == (2, 5)
        # Séquence courte paddée à GAUCHE : [0, 0, 1, 2, 3]
        assert result["input_ids"][0].tolist() == [0, 0, 1, 2, 3]
        assert result["attention_mask"][0].tolist() == [0, 0, 1, 1, 1]
        # Dernier token = dernier vrai token (3), pas un padding
        assert result["input_ids"][0, -1].item() == 3
        assert result["input_ids"][1, -1].item() == 8

    def test_collate_stacks_targets_and_winners(self):
        batch = [
            {
                "input_ids": torch.tensor([1, 2]),
                "attention_mask": torch.tensor([1, 1]),
                "targets": torch.tensor([1.0, 0.0]),
                "winner": 0,
            },
            {
                "input_ids": torch.tensor([3, 4]),
                "attention_mask": torch.tensor([1, 1]),
                "targets": torch.tensor([0.0, 1.0]),
                "winner": 1,
            },
        ]
        result = jev_collate_fn(batch)
        assert result["targets"].shape == (2, 2)
        assert result["winners"].tolist() == [0, 1]


class TestVerbalizers:
    class MockTokenizer:
        """Tokenizer factice : ' blue' -> [10], ' red' -> [20], multi-sinon."""

        def encode(self, text, add_special_tokens=False):
            mapping = {" blue": [10], " red": [20], " blue win": [10, 55]}
            if text in mapping:
                return mapping[text]
            return [999, 998]  # Défaut : multi-tokens

    def test_find_verbalizer_tokens(self):
        result = find_verbalizer_tokens(self.MockTokenizer())
        assert result == {"blue": 10, "red": 20}

    def test_multi_token_verbalizer_raises(self):
        with pytest.raises(ValueError, match="produit 2 tokens"):
            find_verbalizer_tokens(
                self.MockTokenizer(), verbalizers={"blue": " blue win", "red": " red"}
            )
