@echo off
rem ===== E1: kiem toan tren PTB-XL that (khong cay shortcut). Co the chay lai: diffusion tu tiep tuc tu checkpoint =====
rem LUU Y: file .bat nay la ban tuan dau. Cach chay chinh hien nay: python run.py (menu) - xem README.md
call "%~dp0windows\_env.bat" || exit /b 1
if not exist data\processed\ptbxl_100.npz ( echo [!] Chay 1_CHUAN_BI_DU_LIEU.bat truoc. & pause & exit /b 1 )
set CFG=configs\ptbxl_clean.yaml
if not exist runs\ptbxl_clean\clf.pt ( python -m ecgcf.cli train-clf --config %CFG% || goto :err )
if not exist runs\ptbxl_clean\diff.pt ( python -m ecgcf.cli train-diff --config %CFG% || goto :err )
echo === Cong E0: prior diffusion co dung duoc khong ===
python scripts\prior_check.py --config %CFG% || goto :err
python -m ecgcf.cli audit --config %CFG% || goto :err
echo [OK] Ket qua: runs\ptbxl_clean\audit_MI  (results.json, examples.png, budget_curves.png)
pause & exit /b 0
:err
echo [LOI] Chup man hinh gui lai de sua. Neu bi tat giua chung, chay lai file nay: se tiep tuc.
pause & exit /b 1
