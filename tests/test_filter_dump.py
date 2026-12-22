"""Tests du filtrage des dumps Arctic Shift (filter_dump.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import zstandard as zstd

from src.data_collection.corpus import DOC_DELIM, split_corpus_docs
from src.data_collection.filter_dump import (
    build_document,
    build_subreddit_prefilter,
    filter_dump_file,
    find_month_files,
)


# ---------------------------------------------------------------------------
# build_document — réplication exacte des formats/filtres du scraper API
# ---------------------------------------------------------------------------


class TestBuildDocumentComments:
    def test_comment_format_identique_api(self):
        obj = {"body": "Un commentaire intéressant sur le jeu.", "score": 10, "subreddit": "lol"}
        doc = build_document(obj, "lol", min_score=2, min_length=10)
        assert doc == "[r/lol comment] Un commentaire intéressant sur le jeu."

    def test_score_insuffisant(self):
        obj = {"body": "x" * 200, "score": 1}
        assert build_document(obj, "lol", min_score=2, min_length=100) is None

    def test_score_null_traite_comme_zero(self):
        obj = {"body": "x" * 200, "score": None}
        assert build_document(obj, "lol", min_score=2, min_length=100) is None

    def test_deleted_removed_vides(self):
        for body in ("[deleted]", "[removed]", "", "   "):
            obj = {"body": body, "score": 50}
            assert build_document(obj, "lol", min_score=2, min_length=100) is None

    def test_bot_auto_mod(self):
        obj = {
            "body": "I am a bot, and this action was performed automatically. " + "x" * 200,
            "score": 50,
        }
        assert build_document(obj, "lol", min_score=2, min_length=100) is None

    def test_trop_court(self):
        obj = {"body": "trop court", "score": 50}
        assert build_document(obj, "lol", min_score=2, min_length=100) is None

    def test_nettoyage_html_applique(self):
        obj = {"body": "Tom &amp; Jerry&nbsp;! " + "x" * 200, "score": 50}
        doc = build_document(obj, "lol", min_score=2, min_length=100)
        assert doc is not None
        assert "&amp;" not in doc
        assert "Tom & Jerry" in doc


class TestBuildDocumentPosts:
    def test_post_format_identique_api(self):
        obj = {"title": "Mon post", "selftext": "Le contenu du post.", "score": 10}
        doc = build_document(obj, "leagueoflegends", min_score=2, min_length=10)
        assert doc == "[r/leagueoflegends] Mon post\nLe contenu du post."

    def test_post_sans_selftext_titre_seul(self):
        obj = {"title": "T" * 150, "selftext": "", "score": 10}
        doc = build_document(obj, "lol", min_score=2, min_length=100)
        assert doc == "[r/lol] " + "T" * 150

    def test_post_score_insuffisant(self):
        obj = {"title": "T" * 150, "selftext": "x" * 200, "score": 0}
        assert build_document(obj, "lol", min_score=2, min_length=100) is None

    def test_post_trop_court(self):
        obj = {"title": "Court", "selftext": "", "score": 50}
        assert build_document(obj, "lol", min_score=2, min_length=100) is None


# ---------------------------------------------------------------------------
# filter_dump_file — bout en bout sur un .zst synthétique
# ---------------------------------------------------------------------------


def _write_zst(path: Path, lines: list[bytes]) -> Path:
    """Écrit un fichier .zst JSONL de test."""
    payload = b"\n".join(lines) + b"\n"
    cctx = zstd.ZstdCompressor()
    path.write_bytes(cctx.compress(payload))
    return path


def _comment(sub: str, body: str, score: int = 10) -> bytes:
    return json.dumps({"body": body, "score": score, "subreddit": sub}).encode()


def _post(sub: str, title: str, selftext: str, score: int = 10) -> bytes:
    return json.dumps(
        {"title": title, "selftext": selftext, "score": score, "subreddit": sub}
    ).encode()


LONG_BODY = "Ceci est un commentaire suffisamment long pour passer les filtres. " * 3
LONG_TEXT = "Contenu de post suffisamment long pour passer les filtres. " * 3


class TestFilterDumpFile:
    def test_filtre_par_subreddit_et_format_corpus(self, tmp_path):
        dump = _write_zst(
            tmp_path / "RC_test.zst",
            [
                _comment("leagueoflegends", LONG_BODY),
                _comment("AskReddit", LONG_BODY),  # hors cible
                _comment("LeagueOfLegends", LONG_BODY + " Variante."),  # casse → canonique
                b"ligne invalide non json",
                _post("lol", "Titre de post", LONG_TEXT),
            ],
        )
        stats = filter_dump_file(dump, output_dir=tmp_path / "out", flush_every=2)

        assert stats["lines_read"] == 5
        assert stats["invalid_lines"] == 1
        assert stats["matched"] == 3
        assert stats["written"] == 3

        # Fichiers corpus par sub canonique
        lol_file = tmp_path / "out" / "reddit_lol.txt"
        lollegends_file = tmp_path / "out" / "reddit_leagueoflegends.txt"
        assert lol_file.exists()
        assert lollegends_file.exists()
        assert not (tmp_path / "out" / "reddit_AskReddit.txt").exists()

        # Format <<<DOC>>> et contenu
        content = lollegends_file.read_text(encoding="utf-8")
        assert DOC_DELIM in content
        docs = split_corpus_docs(content)
        assert len(docs) == 2
        assert all(d.startswith("[r/leagueoflegends comment]") for d in docs)

        post_content = lol_file.read_text(encoding="utf-8")
        post_docs = split_corpus_docs(post_content)
        assert post_docs == ["[r/lol] Titre de post\n" + LONG_TEXT.strip()]

    def test_rerun_fichier_termine_est_noop(self, tmp_path):
        """Relancer un fichier déjà filtré (checkpoint done) ne fait rien."""
        dump = _write_zst(tmp_path / "RC_test.zst", [_comment("lol", LONG_BODY)])
        out = tmp_path / "out"
        stats1 = filter_dump_file(dump, output_dir=out)
        stats2 = filter_dump_file(dump, output_dir=out)
        assert stats1["written"] == 1
        assert stats2["written"] == 1  # stats sauvegardées, pas de re-parse
        docs = split_corpus_docs((out / "reddit_lol.txt").read_text(encoding="utf-8"))
        assert len(docs) == 1

    def test_dedup_avec_corpus_existant_api(self, tmp_path):
        """Un doc déjà présent dans le corpus (format API) n'est pas ré-écrit."""
        out = tmp_path / "out"
        out.mkdir()
        existing = out / "reddit_lol.txt"
        # Format exact produit par le scraper API
        existing.write_text(
            DOC_DELIM + "\n[r/lol comment] " + LONG_BODY.strip() + "\n", encoding="utf-8"
        )
        dump = _write_zst(tmp_path / "RC_test.zst", [_comment("lol", LONG_BODY)])
        stats = filter_dump_file(dump, output_dir=out)
        assert stats["matched"] == 1
        assert stats["written"] == 0
        # Le fichier n'a pas grandi
        assert len(split_corpus_docs(existing.read_text(encoding="utf-8"))) == 1

    def test_filtres_score_longueur_appliques(self, tmp_path):
        dump = _write_zst(
            tmp_path / "RC_test.zst",
            [
                _comment("lol", LONG_BODY, score=1),  # score trop bas
                _comment("lol", "court", score=10),  # trop court
                _comment("lol", "[deleted]", score=10),  # supprimé
                _comment("lol", LONG_BODY, score=5),  # OK
            ],
        )
        stats = filter_dump_file(dump, output_dir=tmp_path / "out", min_score=2, min_length=100)
        assert stats["matched"] == 1
        assert stats["written"] == 1

    def test_dry_run_n_ecrit_rien(self, tmp_path):
        dump = _write_zst(tmp_path / "RC_test.zst", [_comment("lol", LONG_BODY)])
        out = tmp_path / "out"
        stats = filter_dump_file(dump, output_dir=out, dry_run=True)
        assert stats["matched"] == 1
        assert not (out / "reddit_lol.txt").exists()

    def test_max_lines(self, tmp_path):
        dump = _write_zst(
            tmp_path / "RC_test.zst",
            [_comment("lol", LONG_BODY)] * 10,
        )
        stats = filter_dump_file(dump, output_dir=tmp_path / "out", max_lines=3)
        assert stats["lines_read"] == 3
        assert stats["matched"] == 3

    def test_run_partiel_puis_reprise(self, tmp_path):
        """Un run interrompu (max_lines) puis relancé termine sans doublon ni perte."""
        bodies = [f"Commentaire numéro {i} " + LONG_BODY for i in range(10)]
        dump = _write_zst(
            tmp_path / "RC_test.zst",
            [_comment("lol", b) for b in bodies],
        )
        out = tmp_path / "out"

        # Run 1 "interrompu" après 4 lignes (flush à 3 docs)
        stats1 = filter_dump_file(dump, output_dir=out, flush_every=3, max_lines=4)
        assert stats1["written"] == 4
        ckpt = Path(str(dump) + ".filter_checkpoint.json")
        assert ckpt.exists()
        import json as _json

        state = _json.loads(ckpt.read_text(encoding="utf-8"))
        assert state["done"] is False  # run partiel → pas marqué terminé

        # Run 2 : reprise → traite le reste, sans doublon.
        # "written" est cumulatif (4 restaurés + 6 nouveaux = 10).
        stats2 = filter_dump_file(dump, output_dir=out, flush_every=3)
        assert stats2["written"] == 10
        docs = split_corpus_docs((out / "reddit_lol.txt").read_text(encoding="utf-8"))
        assert len(docs) == 10  # 10 docs au total, aucun doublon ni perte
        state = _json.loads(ckpt.read_text(encoding="utf-8"))
        assert state["done"] is True

        # Run 3 : déjà terminé → no-op (retourne les stats sauvegardées)
        stats3 = filter_dump_file(dump, output_dir=out)
        assert stats3["written"] == 10  # stats du checkpoint, aucun nouvel écrit
        docs = split_corpus_docs((out / "reddit_lol.txt").read_text(encoding="utf-8"))
        assert len(docs) == 10

    def test_no_resume_reparse_tout_sans_doublon(self, tmp_path):
        """--no-resume re-parse tout mais la dédup .seen empêche les doublons."""
        dump = _write_zst(tmp_path / "RC_test.zst", [_comment("lol", LONG_BODY)])
        out = tmp_path / "out"
        filter_dump_file(dump, output_dir=out)
        stats = filter_dump_file(dump, output_dir=out, resume=False)
        assert stats["matched"] == 1
        assert stats["written"] == 0
        docs = split_corpus_docs((out / "reddit_lol.txt").read_text(encoding="utf-8"))
        assert len(docs) == 1

    def test_subreddits_personnalises(self, tmp_path):
        dump = _write_zst(
            tmp_path / "RC_test.zst",
            [_comment("lol", LONG_BODY), _comment("aram", LONG_BODY)],
        )
        stats = filter_dump_file(
            dump, subreddits=["aram"], output_dir=tmp_path / "out"
        )
        assert stats["matched"] == 1
        assert (tmp_path / "out" / "reddit_aram.txt").exists()
        assert not (tmp_path / "out" / "reddit_lol.txt").exists()


# ---------------------------------------------------------------------------
# build_subreddit_prefilter / option --prefilter
# ---------------------------------------------------------------------------


class TestPrefilter:
    def test_regex_casse_et_espaces(self):
        pat = build_subreddit_prefilter(["lol", "leagueoflegends"])
        assert pat.search(b'{"subreddit":"lol","body":"x"}')
        assert pat.search(b'{"subreddit": "LeagueOfLegends", "body": "x"}')  # espaces + casse
        assert pat.search(b'{"body":"y","subreddit":"LOL"}')  # champ plus loin
        assert not pat.search(b'{"subreddit":"AskReddit","body":"x"}')
        assert not pat.search(b'{"subreddit":"lolesports","body":"x"}')  # pas de faux positif

    def test_prefilter_memes_resultats(self, tmp_path):
        """Avec ou sans pré-filtre : mêmes documents matchés/écrits."""
        lines = [
            _comment("lol", LONG_BODY),
            _comment("AskReddit", LONG_BODY),
            _comment("LeagueOfLegends", LONG_BODY + " v2"),
            _post("aram", "Titre", LONG_TEXT),
            b"ligne invalide",
        ]
        dump = _write_zst(tmp_path / "RC_test.zst", lines)
        out1, out2 = tmp_path / "out1", tmp_path / "out2"
        s1 = filter_dump_file(dump, output_dir=out1)
        # resume=False : sinon le checkpoint « done » du 1er run court-circuite le 2e
        s2 = filter_dump_file(dump, output_dir=out2, prefilter=True, resume=False)
        assert s1["matched"] == s2["matched"] == 3
        assert s1["written"] == s2["written"] == 3
        for name in ("reddit_lol.txt", "reddit_leagueoflegends.txt", "reddit_aram.txt"):
            assert (out1 / name).read_text(encoding="utf-8") == (out2 / name).read_text(
                encoding="utf-8"
            )


# ---------------------------------------------------------------------------
# find_month_files
# ---------------------------------------------------------------------------


class TestFindMonthFiles:
    def test_dossier_absent(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            find_month_files("2026-11", dump_dir=tmp_path)

    def test_aucun_zst(self, tmp_path):
        (tmp_path / "2026-11").mkdir()
        with pytest.raises(FileNotFoundError):
            find_month_files("2026-11", dump_dir=tmp_path)

    def test_trouve_les_zst_recursivement(self, tmp_path):
        sub = tmp_path / "2026-11" / "reddit" / "comments"
        sub.mkdir(parents=True)
        (sub / "RC_2026-11.zst").write_bytes(b"x")
        sub2 = tmp_path / "2026-11" / "reddit" / "submissions"
        sub2.mkdir(parents=True)
        (sub2 / "RS_2026-11.zst").write_bytes(b"x")
        files = find_month_files("2026-11", dump_dir=tmp_path)
        assert len(files) == 2
        assert any("RC_2026-11" in str(f) for f in files)
        assert any("RS_2026-11" in str(f) for f in files)
