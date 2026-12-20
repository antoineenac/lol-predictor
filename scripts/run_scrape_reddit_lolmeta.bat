@echo off
title Scraping Reddit - r/LeagueofLegendsMeta (pagination temporelle)
cd /d C:\Users\antoi\Documents\lol-predictor
.venv\Scripts\python.exe -u -m src.data_collection.scrape_lol --source reddit --subreddit LeagueofLegendsMeta --start 2024-01-01 --end 2024-12-31 --delay 1 --min-score 2 --min-length 100
pause
