@echo off
title Scraping Wiki LoL - Deep (Runes, Items, Mecaniques)
cd /d C:\Users\antoi\Documents\lol-predictor
.venv\Scripts\python.exe -u -m src.data_collection.scrape_lol --source deep --delay 1
pause
