@echo off
rem ===== E2: cay shortcut co dap an (4 muc rho x 5 seed, chi loai baseline; du 3 loai: python run.py e2 --kind all). Chay sau E1 =====
rem LUU Y: file .bat nay la ban tuan dau. Cach chay chinh hien nay: python run.py (menu) - xem README.md
call "%~dp0windows\_env.bat" || exit /b 1
if not exist data\processed\ptbxl_100.npz ( echo [!] Chay 1_CHUAN_BI_DU_LIEU.bat truoc. & pause & exit /b 1 )
python -m ecgcf.cli sweep --config configs\ptbxl_planted.yaml || goto :err
echo [OK] Ket qua: runs\ptbxl_planted_sweep\sweep_summary.json
pause & exit /b 0
:err
echo [LOI] Chup man hinh gui lai de sua.
pause & exit /b 1
