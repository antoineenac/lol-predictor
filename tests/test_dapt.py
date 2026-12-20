"""Tests du dataset DAPT (packing) — sur CPU, avec un faux tokenizer.

Vérifie que le packing ne perd aucun token (l'ancien dataset tronquait
chaque ligne à max_length) et que les chunks ont la bonne forme.
Lancement : pytest tests/test_dapt.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_collection.corpus import DOC_DELIM
from src.models.jev.dapt import LoLTextDataset, collate_fn


class FakeTokenizer:
    """Tokenizer factice : 1 mot = 1 token, eos = 0."""

    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(w[0]) % 251 + 1 for w in text.split() if w]


def _write_corpus(tmp_path: Path, docs: list[str]) -> Path:
    f = tmp_path / "corpus.txt"
    f.write_text("\n\n".join(docs), encoding="utf-8")
    return f


class TestLoLTextDatasetPacking:
    def test_aucun_token_perdu_sur_doc_long(self, tmp_path):
        """Un document plus long que max_length doit être entièrement couvert."""
        # 300 mots → 300 tokens + 1 EOS = 301 tokens, max_length = 100
        long_doc = " ".join(["mot"] * 300)
        f = _write_corpus(tmp_path, [long_doc])
        ds = LoLTextDataset([f], FakeTokenizer(), max_length=100)

        assert ds.num_docs == 1
        assert ds.total_tokens == 301  # 300 tokens + EOS
        assert len(ds) == 4  # ceil(301/100) = 4 chunks (dernier partiel gardé)

        # Reconstituer tous les tokens vus par le dataset
        seen = []
        for i in range(len(ds)):
            seen.extend(ds[i]["input_ids"].tolist())
        assert len(seen) == 301  # aucun token tronqué/perdu
        assert seen[-1] == 0  # EOS en fin de document

    def test_eos_entre_documents(self, tmp_path):
        docs = [" ".join(["alpha"] * 10), " ".join(["beta"] * 12)]
        f = _write_corpus(tmp_path, docs)
        ds = LoLTextDataset([f], FakeTokenizer(), max_length=512)
        # 10 + 1 (EOS) + 12 + 1 (EOS) = 24 tokens
        assert ds.total_tokens == 24
        ids = ds[0]["input_ids"].tolist()
        assert ids[10] == 0  # EOS après le 1er doc
        assert ids[23] == 0  # EOS après le 2e doc

    def test_docs_trop_courts_filtres(self, tmp_path):
        long_doc = "ce document est vraiment suffisamment long pour passer le filtre"
        f = _write_corpus(tmp_path, ["court", long_doc])
        ds = LoLTextDataset([f], FakeTokenizer(), max_length=512, min_doc_chars=50)
        assert ds.num_docs == 1

    def test_fichier_absent_ignore(self, tmp_path):
        ds = LoLTextDataset([tmp_path / "inexistant.txt"], FakeTokenizer(), max_length=512)
        assert len(ds) == 0
        assert ds.num_docs == 0

    def test_getitem_forme(self, tmp_path):
        f = _write_corpus(tmp_path, [" ".join(["mot"] * 250)])
        ds = LoLTextDataset([f], FakeTokenizer(), max_length=100)
        item = ds[0]
        assert item["input_ids"].shape == (100,)
        assert item["attention_mask"].shape == (100,)
        assert torch.equal(item["input_ids"], item["labels"])
        assert item["input_ids"].dtype == torch.long
        # Dernier chunk partiel : 251 tokens → chunks de 100, 100, 51
        assert ds[2]["input_ids"].shape == (51,)

    def test_collate_fn_padding(self, tmp_path):
        f = _write_corpus(tmp_path, [" ".join(["mot"] * 150)])
        ds = LoLTextDataset([f], FakeTokenizer(), max_length=100)
        # 150 tokens + 1 EOS = 151 → chunks de 100 et 51
        assert ds[1]["input_ids"].shape == (51,)
        batch = collate_fn([ds[0], ds[1]], pad_token_id=0)
        assert batch["input_ids"].shape == (2, 100)
        # Le 2e chunk (51 tokens) est paddé à droite à partir de l'index 51
        assert (batch["labels"][1, 51:] == -100).all()
        assert (batch["attention_mask"][1, 51:] == 0).all()
        # L'index 50 est le vrai token EOS (id 0), PAS du padding
        assert batch["labels"][1, 50] == 0
        assert batch["attention_mask"][1, 50] == 1

    def test_plusieurs_fichiers_concatenes(self, tmp_path):
        f1 = _write_corpus(tmp_path, [" ".join(["aaa"] * 60)])
        f2 = tmp_path / "corpus2.txt"
        f2.write_text(" ".join(["bbb"] * 60), encoding="utf-8")
        ds = LoLTextDataset([f1, f2], FakeTokenizer(), max_length=100)
        assert ds.num_docs == 2
        assert ds.total_tokens == 122  # 60+1 + 60+1
        assert len(ds) == 2

    def test_format_delim_multi_paragraphes(self, tmp_path):
        """Le dataset découpe sur <<<DOC>>> et préserve les paragraphes internes."""
        f = tmp_path / "corpus_delim.txt"
        doc1 = " ".join(["alpha"] * 10) + "\n\n" + " ".join(["beta"] * 10)
        doc2 = " ".join(["gamma"] * 10)
        f.write_text(f"{DOC_DELIM}\n{doc1}\n{DOC_DELIM}\n{doc2}\n", encoding="utf-8")
        ds = LoLTextDataset([f], FakeTokenizer(), max_length=512)
        # doc1 = 20 tokens (paragraphes concaténés) + EOS, doc2 = 10 + EOS
        assert ds.num_docs == 2
        assert ds.total_tokens == 32
