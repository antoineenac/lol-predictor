@echo off
title DAPT LoL - Test 100 steps
cd /d C:\Users\antoi\Documents\lol-predictor
.venv\Scripts\python.exe -u -m src.models.jev.dapt --max-steps 100 --batch-size 2 --gradient-accumulation 4 --output-dir models/dapt-test
pause
