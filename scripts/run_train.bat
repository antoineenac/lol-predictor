@echo off
title Entrainement JEV v3 - 29k matchs
cd /d C:\Users\antoi\Documents\lol-predictor
.venv\Scripts\python.exe scripts\progress_display.py train --epochs 3 --output jev-v3
pause
