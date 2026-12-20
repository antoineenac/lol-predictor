@echo off
title Scraping - Sorts Detilles (Data Dragon)
cd /d C:\Users\antoi\Documents\lol-predictor
.venv\Scripts\python.exe -u -m src.data_collection.scrape_lol --source spells
pause
