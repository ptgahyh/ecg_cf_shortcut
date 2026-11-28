@echo off
rem ===== Cai dat moi truong Python + PyTorch (GPU NVIDIA) - chi can chay 1 lan =====
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if "%PY%"=="" ( where python >nul 2>nul && set PY=python )
if "%PY%"=="" (
  echo [!] Khong tim thay Python. Cai Python 3.11 hoac 3.12 tu https://www.python.org/downloads/
  echo     ^(nho tick "Add python.exe to PATH"^), roi chay lai file nay.
  pause & exit /b 1
)
%PY% --version
if not exist ".venv\Scripts\activate.bat" %PY% -m venv .venv || goto :err
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip || goto :err
echo === Cai PyTorch ban CUDA (khoang 2.5 GB, mat vai phut) ===
pip install torch --index-url https://download.pytorch.org/whl/cu128 || goto :err
pip install -r requirements.txt || goto :err
pip install -e . || goto :err
echo === Kiem tra GPU ===
python -c "import torch; ok=torch.cuda.is_available(); print('CUDA:', ok, '|', torch.cuda.get_device_name(0) if ok else 'KHONG THAY GPU'); print('VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory/2**30,1) if ok else '-')"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || (
  echo [!] PyTorch khong thay GPU. Cap nhat driver NVIDIA ^(GeForce Experience / nvidia.com^) roi chay lai.
  pause & exit /b 1
)
echo === Chay thu toan bo pipeline tren du lieu gia (vai phut) ===
python -m pytest tests -q || goto :err
python -m ecgcf.cli synth --out data\processed\synthetic.npz --n 700 || goto :err
python -m ecgcf.cli all --config configs\smoke.yaml --set device=cuda || goto :err
echo.
echo [OK] Cai dat xong, GPU chay duoc. Tiep theo: 1_CHUAN_BI_DU_LIEU.bat
pause & exit /b 0
:err
echo.
echo [LOI] Co loi o buoc tren. Chup man hinh gui lai de sua.
pause & exit /b 1
