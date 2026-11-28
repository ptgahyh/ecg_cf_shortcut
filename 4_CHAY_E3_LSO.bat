@echo off
rem ===== E3: leave-source-out tren 4 ho may. Lau nhat: moi nguon huan luyen lai classifier + diffusion =====
rem LUU Y: file .bat nay la ban tuan dau. Cach chay chinh hien nay: python run.py (menu) - xem README.md
rem Mac dinh chay ca 4 nguon (0 CS-12, 1 AT-6, 2 AT-60, 3 CS100). Chay 1 nguon: 4_CHAY_E3_LSO.bat 2
call "%~dp0windows\_env.bat" || exit /b 1
set SOURCES=%*
if "%SOURCES%"=="" set SOURCES=0 1 2 3
for %%k in (%SOURCES%) do (
  echo ===== Hold-out nguon %%k =====
  if not exist runs\lso\src%%k\clf.pt ( python -m ecgcf.cli train-clf --config configs\ptbxl_clean.yaml --set data.holdout_source=%%k classifier.out=runs/lso/src%%k/clf.pt diffusion.out=runs/lso/src%%k/diff.pt audit.out=runs/lso/src%%k/audit || goto :err )
  if not exist runs\lso\src%%k\diff.pt ( python -m ecgcf.cli train-diff --config configs\ptbxl_clean.yaml --set data.holdout_source=%%k classifier.out=runs/lso/src%%k/clf.pt diffusion.out=runs/lso/src%%k/diff.pt audit.out=runs/lso/src%%k/audit || goto :err )
  if not exist runs\lso\src%%k\audit\results.json ( python -m ecgcf.cli audit --config configs\ptbxl_clean.yaml --set data.holdout_source=%%k classifier.out=runs/lso/src%%k/clf.pt diffusion.out=runs/lso/src%%k/diff.pt audit.out=runs/lso/src%%k/audit || goto :err )
)
python scripts\collect_lso.py runs\lso || goto :err
pause & exit /b 0
:err
echo [LOI] Chup man hinh gui lai de sua. Chay lai file nay se bo qua phan da xong.
pause & exit /b 1
