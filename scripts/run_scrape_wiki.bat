@echo off
title Scraping Wiki LoL - Champions
cd /d C:\Users\antoi\Documents\lol-predictor
.venv\Scripts\python.exe -u -m src.data_collection.scrape_lol --source wiki --limit 173 --delay 1
pause
