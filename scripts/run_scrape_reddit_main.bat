@echo off
title Scraping Reddit - r/leagueoflegends (pagination temporelle)
cd /d C:\Users\antoi\Documents\lol-predictor
REM Fenetre temporelle : modifier --start/--end pour choisir la periode.
REM Relancer ce script reprend automatiquement ou il s'etait arrete (checkpoint).
.venv\Scripts\python.exe -u -m src.data_collection.scrape_lol --source reddit --subreddit leagueoflegends --start 2024-01-01 --end 2024-12-31 --delay 1 --min-score 5 --min-length 100
pause
