@echo off
title Scraping Massif LoL - Boucle Autonome (checkpoint/reprise)
cd /d C:\Users\antoi\Documents\lol-predictor
REM Pagination temporelle complete, reprise automatique via checkpoints.
REM --start = debut de l'archive a collecter ; en --loop, seuls les nouveaux
REM commentaires sont recuperes a chaque iteration (fin = maintenant).
.venv\Scripts\python.exe -u -m src.data_collection.scrape_massive --all --start 2024-01-01 --delay 1 --loop --interval 3600
pause
