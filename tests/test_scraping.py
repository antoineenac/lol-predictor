"""Tests unitaires pour le scraping web (wiki, Reddit, save_text, count_tokens).

Tous les appels HTTP sont mockés — aucun réseau requis.
Lancement : pytest tests/test_scraping.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_collection.count_tokens import count_corpus
from src.data_collection.corpus import DOC_DELIM, split_corpus_docs
from src.data_collection.scrape_lol import (
    LoLWikiScraper,
    RateLimitError,
    RedditScraper,
    ScrapeError,
    TransientAPIError,
    clean_html,
    clean_reddit_text,
    is_bot_comment,
    load_checkpoint,
    parse_date,
    save_checkpoint,
    save_text,
)


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------


class TestParseDate:
    def test_date_iso(self):
        ts = parse_date("2024-01-01")
        assert ts == 1704067200

    def test_epoch(self):
        assert parse_date("1704067200") == 1704067200

    def test_none_ou_vide(self):
        assert parse_date(None) is None
        assert parse_date("") is None


class TestCleanHtml:
    def test_tags_et_scripts_supprimes(self):
        html = '<p>Bonjour</p><script>var x = 1;</script><b>monde</b>'
        assert clean_html(html) == "Bonjour monde"

    def test_entites(self):
        assert clean_html("A &amp; B &lt; C &nbsp;D") == "A & B < C D"


class TestSplitCorpusDocs:
    def test_format_delim_multi_paragraphes(self):
        content = (
            f"{DOC_DELIM}\npremier paragraphe\n\ndeuxième paragraphe du doc 1\n"
            f"{DOC_DELIM}\ndoc 2 court\n"
        )
        docs = split_corpus_docs(content)
        assert len(docs) == 2
        assert "premier paragraphe" in docs[0]
        assert "deuxième paragraphe" in docs[0]  # lignes vides internes préservées
        assert docs[1] == "doc 2 court"

    def test_format_legacy_lignes_vides(self):
        content = "doc un\n\ndoc deux\n\n\ndoc trois\n"
        assert split_corpus_docs(content) == ["doc un", "doc deux", "doc trois"]

    def test_contenu_vide(self):
        assert split_corpus_docs("") == []
        assert split_corpus_docs("\n\n\n") == []


class TestCleanRedditText:
    def test_entites_html_decodees(self):
        assert clean_reddit_text("A &amp; B &#x200B; C") == "A & B C"

    def test_zero_width_space_supprime(self):
        assert clean_reddit_text("mot​ici") == "motici"

    def test_whitespace_normalise(self):
        assert clean_reddit_text("a  b\n\n\n\nc") == "a b\n\nc"


class TestIsBotComment:
    def test_automod_detecte(self):
        body = "*I am a bot, and this action was performed automatically. Please contact the mods."
        assert is_bot_comment(body) is True

    def test_commentaire_humain_ok(self):
        assert is_bot_comment("Je pense que ce champion est trop fort") is False


# ---------------------------------------------------------------------------
# save_text : dédup + index .seen
# ---------------------------------------------------------------------------


class TestSaveText:
    def test_ecriture_simple(self, tmp_path):
        out = tmp_path / "corpus.txt"
        n = save_text(["texte suffisamment long pour passer le filtre", "court"], out, min_length=10)
        assert n == 1
        assert "texte suffisamment long" in out.read_text(encoding="utf-8")

    def test_dedup_meme_run(self, tmp_path):
        out = tmp_path / "corpus.txt"
        text = "un texte unique et suffisamment long"
        assert save_text([text, text], out, min_length=10) == 1

    def test_dedup_cross_run(self, tmp_path):
        out = tmp_path / "corpus.txt"
        text = "un texte unique et suffisamment long"
        assert save_text([text], out, min_length=10) == 1
        # Deuxième run : le même texte ne doit PAS être ré-ajouté
        assert save_text([text], out, min_length=10) == 0
        content = out.read_text(encoding="utf-8")
        assert content.count("un texte unique") == 1

    def test_index_seen_initialise_depuis_fichier_existant(self, tmp_path):
        """Migration : un fichier corpus sans .seen ne doit pas être dupliqué."""
        out = tmp_path / "corpus.txt"
        existing = "bloc déjà présent dans le corpus\n\nautre bloc existant\n\n"
        out.write_text(existing, encoding="utf-8")
        n = save_text(["bloc déjà présent dans le corpus", "nouveau bloc tout neuf"], out, min_length=10)
        assert n == 1  # seul le nouveau bloc est écrit
        assert (tmp_path / "corpus.txt.seen").exists()

    def test_dedup_desactive(self, tmp_path):
        out = tmp_path / "corpus.txt"
        text = "un texte unique et suffisamment long"
        save_text([text], out, min_length=10, dedup=False)
        assert save_text([text], out, min_length=10, dedup=False) == 1

    def test_format_delim_ecrit(self, tmp_path):
        out = tmp_path / "corpus.txt"
        save_text(["un texte assez long pour passer"], out, min_length=10)
        assert DOC_DELIM in out.read_text(encoding="utf-8")

    def test_dedup_multi_paragraphes_apres_reinit_seen(self, tmp_path):
        """Régression : un texte multi-paragraphes ré-écrit après suppression de
        l'index .seen ne doit PAS être dupliqué (le découpage par délimiteur
        reconstruit les hashes corrects, contrairement à l'ancien format)."""
        out = tmp_path / "corpus.txt"
        text = "premier paragraphe assez long\n\ndeuxième paragraphe tout aussi long"
        assert save_text([text], out, min_length=10) == 1
        # On supprime l'index .seen → sa ré-initialisation depuis le fichier
        # doit retrouver le hash du texte complet (grâce au délimiteur)
        (tmp_path / "corpus.txt.seen").unlink()
        assert save_text([text], out, min_length=10) == 0
        content = out.read_text(encoding="utf-8")
        assert content.count("premier paragraphe") == 1


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_roundtrip(self, tmp_path):
        out = tmp_path / "corpus.txt"
        save_checkpoint(out, {"comments_after": 1704067200, "total_written": 42})
        ckpt = load_checkpoint(out)
        assert ckpt["comments_after"] == 1704067200
        assert ckpt["total_written"] == 42

    def test_absent_retourne_dict_vide(self, tmp_path):
        assert load_checkpoint(tmp_path / "inexistant.txt") == {}


# ---------------------------------------------------------------------------
# Wiki : extracts
# ---------------------------------------------------------------------------


def _mock_wiki_response(pages: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"query": {"pages": pages}}
    return resp


class TestWikiExtracts:
    def test_extract_texte_brut(self, tmp_path):
        scraper = LoLWikiScraper(delay=0)
        scraper.session.get = MagicMock(
            return_value=_mock_wiki_response({
                "123": {"title": "Aatrox", "extract": "Aatrox est un darkin. " * 20}
            })
        )
        pages = scraper.get_pages_extracts(["Aatrox"])
        assert "Aatrox" in pages
        assert pages["Aatrox"].startswith("Aatrox\n")
        assert "darkin" in pages["Aatrox"]
        # Vérifie que l'API extracts est bien utilisée (pas action=parse)
        params = scraper.session.get.call_args[1]["params"]
        assert params["prop"] == "extracts"
        assert params["explaintext"] == 1

    def test_page_manquante_ignoree(self):
        scraper = LoLWikiScraper(delay=0)
        scraper.session.get = MagicMock(
            return_value=_mock_wiki_response({"-1": {"title": "X", "missing": ""}})
        )
        assert scraper.get_pages_extracts(["X"]) == {}

    def test_extrait_trop_court_ignore(self):
        scraper = LoLWikiScraper(delay=0)
        scraper.session.get = MagicMock(
            return_value=_mock_wiki_response({"1": {"title": "X", "extract": "trop court"}})
        )
        assert scraper.get_pages_extracts(["X"]) == {}

    def test_scrape_champions_dedup(self, tmp_path):
        """Re-scraper les mêmes champions n'ajoute pas de doublons."""
        scraper = LoLWikiScraper(delay=0)
        scraper.get_champion_list = MagicMock(return_value=["Aatrox", "Ahri"])
        scraper.get_pages_extracts = MagicMock(return_value={
            "Aatrox": "Aatrox\n" + "lore darkin " * 30,
            "Ahri": "Ahri\n" + "lore renard " * 30,
        })
        out = tmp_path / "wiki_champions.txt"
        assert scraper.scrape_champions(limit=2, output_file=out) == 2
        assert scraper.scrape_champions(limit=2, output_file=out) == 0  # dédup


# ---------------------------------------------------------------------------
# Reddit : pagination temporelle
# ---------------------------------------------------------------------------


def _comment(cid: str, created: int, body: str = "commentaire intéressant", score: int = 5) -> dict:
    return {
        "id": cid,
        "body": body,
        "score": score,
        "created_utc": created,
        "link_id": "t3_abc",
        "author": "user",
    }


class TestRedditPagination:
    def test_pagination_curseur_avance(self):
        """Le curseur after doit avancer au created_utc du dernier commentaire."""
        scraper = RedditScraper(delay=0)
        pages = [
            {"data": [_comment("c1", 1000), _comment("c2", 2000)] * 50},  # page pleine (100)
            {"data": [_comment("c3", 3000)]},                              # dernière page (< 100)
        ]
        calls = []

        def fake_get_json(url, params):
            calls.append(dict(params))
            return pages[len(calls) - 1]

        scraper._get_json = fake_get_json
        comments = list(scraper.iter_comments("testsub", after=500))

        assert [c["id"] for c in comments] == ["c1", "c2", "c3"]
        # 2 appels : le 2e doit avoir after = 2000 (dernier created_utc page 1)
        assert len(calls) == 2
        assert calls[0]["after"] == 500
        assert calls[1]["after"] == 2000
        assert calls[1]["sort"] == "asc"

    def test_after_exclusif_pas_de_doublon(self):
        """Si l'API renvoie quand même un doublon (after inclusif), il est filtré."""
        scraper = RedditScraper(delay=0)
        pages = [
            {"data": [_comment("c1", 1000)] * 100},
            {"data": [_comment("c1", 1000), _comment("c2", 2000)]},  # c1 en doublon
        ]
        scraper._get_json = MagicMock(side_effect=pages)
        comments = list(scraper.iter_comments("testsub"))
        ids = [c["id"] for c in comments]
        assert ids == ["c1", "c2"]  # pas de doublon

    def test_arret_si_page_vide(self):
        scraper = RedditScraper(delay=0)
        scraper._get_json = MagicMock(return_value={"data": []})
        assert list(scraper.iter_comments("testsub")) == []

    def test_erreur_api_arrette_proprement(self):
        scraper = RedditScraper(delay=0)
        scraper._get_json = MagicMock(side_effect=ScrapeError("HTTP 400"))
        assert list(scraper.iter_comments("testsub")) == []  # pas d'exception propagée

    def test_rate_limit_error_typee(self):
        """Un 429 lève RateLimitError (retryable par tenacity)."""
        scraper = RedditScraper(delay=0)
        resp = MagicMock(status_code=429)
        scraper.session.get = MagicMock(return_value=resp)
        with pytest.raises(RateLimitError):
            # Appel direct à la fonction décorée sous-jacente
            RedditScraper._get_json.__wrapped__(scraper, "http://x", {})

    def test_erreur_4xx_non_retryable(self):
        scraper = RedditScraper(delay=0)
        resp = MagicMock(status_code=404)
        scraper.session.get = MagicMock(return_value=resp)
        with pytest.raises(ScrapeError) as exc_info:
            RedditScraper._get_json.__wrapped__(scraper, "http://x", {})
        assert "non retryable" in str(exc_info.value)

    def test_422_transitoire_avec_corps(self):
        """Un 422 lève TransientAPIError (retryable) avec le corps dans le message."""
        scraper = RedditScraper(delay=0)
        resp = MagicMock(status_code=422)
        resp.text = '{"error": "invalid after"}'
        scraper.session.get = MagicMock(return_value=resp)
        with pytest.raises(TransientAPIError) as exc_info:
            RedditScraper._get_json.__wrapped__(scraper, "http://x", {})
        assert isinstance(exc_info.value, ScrapeError)
        assert "invalid after" in str(exc_info.value)

    def test_page_vide_transitoire_retente(self):
        """Une page vide suivie d'une page remplie : la pagination continue."""
        scraper = RedditScraper(delay=0)
        scraper._get_json = MagicMock(side_effect=[
            {"data": []},                                   # vide transitoire
            {"data": [_comment("c1", 1000)]},               # retry OK (dernière page)
        ])
        comments = list(scraper.iter_comments("testsub"))
        assert [c["id"] for c in comments] == ["c1"]
        assert scraper._get_json.call_count == 2

    def test_deux_pages_vides_consecutives_arretent(self):
        scraper = RedditScraper(delay=0)
        scraper._get_json = MagicMock(return_value={"data": []})
        assert list(scraper.iter_comments("testsub")) == []
        assert scraper._get_json.call_count == 2  # 1 essai + 1 retry


# ---------------------------------------------------------------------------
# Reddit : scrape_subreddit_history (filtres + checkpoint + reprise)
# ---------------------------------------------------------------------------


class TestScrapeSubredditHistory:
    def _make_scraper(self, comments: list[dict], posts: list[dict] | None = None) -> RedditScraper:
        scraper = RedditScraper(delay=0)
        scraper.iter_comments = MagicMock(return_value=iter(comments))
        scraper.iter_posts = MagicMock(return_value=iter(posts or []))
        return scraper

    def test_filtres_score_longueur_deleted(self, tmp_path):
        comments = [
            _comment("c1", 1000, body="bon commentaire assez long pour passer", score=10),
            _comment("c2", 2000, body="[deleted]", score=10),
            _comment("c3", 3000, body="court", score=10),
            _comment("c4", 4000, body="autre bon commentaire assez long", score=0),  # score < min
            _comment("c5", 5000, body="*I am a bot, and this action was performed automatically. "
                                      "Please contact the moderators of this subreddit.", score=10),
        ]
        scraper = self._make_scraper(comments)
        out = tmp_path / "reddit_testsub.txt"
        n = scraper.scrape_subreddit_history(
            "testsub", min_score=5, min_length=20, include_posts=False, output_file=out
        )
        assert n == 1
        content = out.read_text(encoding="utf-8")
        assert "bon commentaire" in content
        assert "[deleted]" not in content
        assert "I am a bot" not in content  # bot filtré

    def test_checkpoint_persiste_et_reprise(self, tmp_path):
        """Le curseur est sauvegardé ; un second run reprend après le curseur."""
        comments = [_comment("c1", 1000, body="premier commentaire assez long")]
        scraper = self._make_scraper(comments)
        out = tmp_path / "reddit_testsub.txt"

        scraper.scrape_subreddit_history("testsub", include_posts=False, output_file=out)
        ckpt = load_checkpoint(out)
        assert ckpt["comments_after"] == 1000

        # Second run : iter_comments doit être appelé avec after=1000 (reprise)
        scraper2 = self._make_scraper([_comment("c2", 2000, body="deuxième commentaire long")])
        scraper2.scrape_subreddit_history("testsub", include_posts=False, output_file=out)
        call_kwargs = scraper2.iter_comments.call_args[1]
        assert call_kwargs["after"] == 1000

    def test_no_resume_ignore_checkpoint(self, tmp_path):
        out = tmp_path / "reddit_testsub.txt"
        save_checkpoint(out, {"comments_after": 9999})
        scraper = self._make_scraper([])
        scraper.scrape_subreddit_history(
            "testsub", start=100, include_posts=False, output_file=out, resume=False
        )
        call_kwargs = scraper.iter_comments.call_args[1]
        assert call_kwargs["after"] == 100  # start, pas le checkpoint

    def test_max_comments(self, tmp_path):
        body = "commentaire numero %d " + "asse long pour passer le filtre de longueur " * 3
        comments = [_comment(f"c{i}", 1000 + i, body=body % i) for i in range(10)]
        scraper = self._make_scraper(comments)
        out = tmp_path / "reddit_testsub.txt"
        n = scraper.scrape_subreddit_history(
            "testsub", include_posts=False, output_file=out, max_comments=3, min_length=50
        )
        # 3 commentaires lus et écrits, le 4e déclenche le break avant filtrage
        assert n == 3
        content = out.read_text(encoding="utf-8")
        assert content.count("[r/testsub comment]") == 3

    def test_posts_inclus(self, tmp_path):
        posts = [{
            "id": "p1", "title": "Mon guide top lane",
            "selftext": "Voici mon guide détaillé pour la top lane " * 5,
            "score": 50, "num_comments": 10, "created_utc": 500, "author": "u",
        }]
        scraper = self._make_scraper([], posts=posts)
        out = tmp_path / "reddit_testsub.txt"
        n = scraper.scrape_subreddit_history("testsub", min_length=20, output_file=out)
        assert n == 1
        assert "Mon guide top lane" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# count_tokens
# ---------------------------------------------------------------------------


class TestCountTokens:
    def test_approx_bytes_sur_4(self, tmp_path):
        (tmp_path / "a.txt").write_text("x" * 400, encoding="utf-8")
        (tmp_path / "b.txt").write_text("y" * 800, encoding="utf-8")
        stats = count_corpus(tmp_path, approx=True)
        assert stats["approx"] is True
        assert stats["files"]["a.txt"]["tokens"] == 100
        assert stats["files"]["b.txt"]["tokens"] == 200
        assert stats["total_tokens"] == 300

    def test_dossier_vide_leve_erreur(self, tmp_path):
        with pytest.raises(ValueError):
            count_corpus(tmp_path, approx=True)
