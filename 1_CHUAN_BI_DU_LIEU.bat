@echo off
rem ===== Tao data\processed\ptbxl_100.npz tu PTB-XL 1.0.3 (100 Hz), khoang 3-5 phut =====
rem LUU Y: file .bat nay la ban tuan dau. Cach chay chinh hien nay: python run.py (menu) - xem README.md
call "%~dp0windows\_env.bat" || exit /b 1
set ROOT=%~dp0archive (1)\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3
if not "%~1"=="" set ROOT=%~1
if not exist "%ROOT%\ptbxl_database.csv" (
  echo [!] Khong thay ptbxl_database.csv trong: "%ROOT%"
  echo     Keo tha thu muc PTB-XL vao file nay, hoac sua dong "set ROOT=" o tren.
  pause & exit /b 1
)
python -m ecgcf.cli prepare-ptbxl --root "%ROOT%" --out data\processed\ptbxl_100.npz || goto :err
python scripts\list_sources.py data\processed\ptbxl_100.npz
echo.
echo Ket qua dung: 21388 ban ghi, 4 nguon (CS-12 6868, AT-6 7678, AT-60 956, CS100 5886).
pause & exit /b 0
:err
echo [LOI] Chup man hinh gui lai de sua.
pause & exit /b 1
