"""Page Scripts — vue d'ensemble dynamique des jobs (scripts, agents).

Lit le registre ``runs/*.json`` (voir ``src/utils/job_registry.py``) et
s'actualise automatiquement toutes les 5 secondes. Trois parties bien
séparées pour visualiser ce qui tourne et ce qui ne tourne plus :
1. **Requêtes en cours** (running / queued) avec progression et objectif ;
2. **Requêtes obsolètes** (heartbeat perdu > 2 min — agent crashé, machine
   éteinte) ;
3. **Historique** des requêtes terminées ou échouées.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from dashboard.theme import DARK, GREY, ORANGE, RED, TEXT, YELLOW, apply_theme, hero
from src.utils.job_registry import HEARTBEAT_SECONDS, STALE_AFTER_SECONDS, load_jobs

STATUS_LABELS = {
    "running": "En cours",
    "queued": "En file",
    "done": "Terminé",
    "failed": "Échoué",
    "stale": "Obsolète",
}
STATUS_COLORS = {
    "running": ORANGE,
    "queued": YELLOW,
    "done": "#2E7D32",
    "failed": RED,
    "stale": GREY,
}


def _ago(iso: str) -> str:
    """Formate un horodatage ISO en « il y a X » lisible."""
    try:
        dt = datetime.fromisoformat(iso)
    except (ValueError, TypeError):
        return "?"
    seconds = max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
    if seconds < 60:
        return f"il y a {seconds} s"
    if seconds < 3600:
        return f"il y a {seconds // 60} min"
    if seconds < 86400:
        return f"il y a {seconds // 3600} h"
    return f"il y a {seconds // 86400} j"


def _pill(status: str) -> str:
    """Pastille de statut colorée aux couleurs Mistral."""
    color = STATUS_COLORS.get(status, GREY)
    label = STATUS_LABELS.get(status, status)
    text_color = DARK if status == "queued" else "white"
    return (
        f'<span style="background:{color}; color:{text_color}; padding:2px 12px; '
        f'border-radius:12px; font-size:0.85em; font-weight:600;">{label}</span>'
    )


def _job_card(job: dict, stale: bool = False) -> None:
    """Affiche la carte d'une requête (active ou obsolète)."""
    status = job["effective_status"]
    border_color = RED if stale else ORANGE
    with st.container(border=True):
        head = st.columns([3, 1])
        head[0].markdown(
            f"**`{job.get('script', '?')}`**  {_pill(status)}",
            unsafe_allow_html=True,
        )
        head[1].markdown(
            f"<div style='text-align:right; color:{TEXT}; font-size:0.85em;'>"
            f"lancé par <b>{job.get('launched_by', '?')}</b><br/>"
            f"{job.get('host', '?')} · pid {job.get('pid', '?')}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"🎯 {job.get('objective', '')}")
        progress = job.get("progress")
        message = job.get("message", "")
        if progress is not None:
            st.progress(float(progress), text=f"{progress:.0%} — {message}")
        elif message:
            st.caption(message)
        st.caption(
            f"Démarré {_ago(job.get('started_at', ''))} · "
            f"dernière activité {_ago(job.get('updated_at', ''))}"
        )
        if stale:
            st.markdown(
                f"<div style='color:{RED}; font-size:0.9em;'>⚠️ <b>Heartbeat perdu</b> — "
                f"plus de nouvelle depuis {_ago(job.get('updated_at', ''))} "
                f"(seuil {STALE_AFTER_SECONDS} s). Le processus est probablement mort "
                f"(agent crashé, machine éteinte) : à vérifier et relancer si besoin.</div>",
                unsafe_allow_html=True,
            )


@st.fragment(run_every="5s")
def jobs_panel() -> None:
    """Panneau auto-actualisé : métriques, requêtes en cours, obsolètes, historique."""
    jobs = load_jobs()
    running = [j for j in jobs if j["effective_status"] in ("running", "queued")]
    stale = [j for j in jobs if j["effective_status"] == "stale"]
    history = [j for j in jobs if j["effective_status"] in ("done", "failed")]

    cols = st.columns(5)
    cols[0].metric("▶️ En cours", sum(1 for j in running if j["effective_status"] == "running"))
    cols[1].metric("⏳ En file", sum(1 for j in running if j["effective_status"] == "queued"))
    cols[2].metric("⚠️ Obsolètes", len(stale))
    cols[3].metric("✅ Terminées", sum(1 for j in history if j["effective_status"] == "done"))
    cols[4].metric("❌ Échouées", sum(1 for j in history if j["effective_status"] == "failed"))

    # --- Partie 1 : ce qui tourne ------------------------------------------
    st.subheader("▶️ Requêtes en cours")
    if not running:
        st.info(
            "Aucune requête en cours pour le moment. Les scripts qui se déclarent dans "
            "`runs/` (via `src.utils.job_registry.track_job`) apparaissent ici "
            "automatiquement, toutes les 5 secondes."
        )
    for job in running:
        _job_card(job)

    # --- Partie 2 : ce qui ne tourne plus (heartbeat perdu) -----------------
    st.subheader("⚠️ Requêtes obsolètes")
    st.caption(
        f"Requêtes lancées dont le heartbeat n'a plus émis depuis plus de "
        f"{STALE_AFTER_SECONDS} s — le processus est probablement mort. "
        "Elles restent listées ici tant que personne ne les relance ou ne les purge."
    )
    if not stale:
        st.success("Aucune requête obsolète : tout ce qui a été lancé tourne encore ou s'est terminé proprement.")
    for job in stale:
        _job_card(job, stale=True)

    # --- Partie 3 : historique ----------------------------------------------
    st.subheader("📜 Historique")
    if history:
        rows = [
            {
                "Statut": STATUS_LABELS.get(j["effective_status"], j["effective_status"]),
                "Script": j.get("script", ""),
                "Objectif": j.get("objective", ""),
                "Lancé par": j.get("launched_by", ""),
                "Démarré": _ago(j.get("started_at", "")),
                "Message": j.get("message", ""),
            }
            for j in history[:25]
        ]
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            height=min(35 * (len(rows) + 1) + 10, 500),
        )
    else:
        st.caption("Aucune requête terminée pour l'instant.")


def main() -> None:
    """Rend la page Scripts."""
    apply_theme()
    hero(
        "⚙️ Scripts",
        "Vue d'ensemble dynamique des scripts qui tournent : objectif, progression, "
        "lanceur (manuel, agent, cron) — et ce qui ne tourne plus (obsolètes).",
    )
    st.caption(
        f"Actualisation automatique toutes les 5 s · registre `runs/` · "
        f"heartbeat {HEARTBEAT_SECONDS} s · requête marquée obsolète après "
        f"{STALE_AFTER_SECONDS} s sans nouvelle."
    )

    jobs_panel()

    with st.expander("Comment déclarer un job (pour les agents et les scripts)"):
        st.markdown(
            """
            ```python
            from src.utils.job_registry import track_job

            with track_job(
                script="mon.module",
                objective="Ce que fait le script en une phrase",
                launched_by="agent:ma-session",  # ou "manuel", "cron"…
            ) as job:
                job.set_progress(0.5, "étape 2/4")
            ```
            """
        )
        st.markdown(
            "Les scripts `collect_matches` et `feature_engineering.pipeline` "
            "acceptent aussi `--launched-by \"agent:<session>\"`. "
            "Schéma complet documenté dans `AGENTS.md` et "
            "`src/utils/job_registry.py`."
        )


main()
