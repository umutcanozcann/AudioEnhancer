@echo off
rem 2. TUR: 1. turun (runs\apollo_ft) en iyi modelinden devam + DSD klasik veri.
rem 1. tur ciktisi yoksa otomatik olarak orijinal Apollo'dan baslar.
rem Ilerleme: runs\apollo_ft_r2\egitim.log  |  sonuc: runs\apollo_ft_r2\best_model.bin
cd /d "%~dp0.."
"%LOCALAPPDATA%\Programs\Python\Python312\pythonw.exe" "training\finetune_r2.py" ^
  --musdb "data\musdb18hq" --dsd "data\dsd44k" ^
  --val-pairs "data\val_pairs" --val-pairs2 "data\val_pairs_klasik" ^
  --init-dir "runs\apollo_ft" --out "runs\apollo_ft_r2" ^
  --max-hours 8 --log "runs\apollo_ft_r2\egitim.log"
