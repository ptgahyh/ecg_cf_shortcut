@echo off
rem ===== Kiem toan lai moi classifier sau khi sua loi Parseval (KHONG huan luyen lai, khoang 15-20 gio GPU) =====
rem Xem HUONG_DAN_KIEM_TOAN_LAI.md. Chay lai file nay bat ky luc nao: phan da xong se duoc bo qua.
rem Moi dong hien tren man hinh cung duoc ghi vao runs\reaudit\nhat_ky.txt
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
if not exist runs\reaudit mkdir runs\reaudit
python run.py reaudit --dry-run
echo.
echo Danh sach tren la viec se lam. Tu bat dau sau 30 giay - DONG CUA SO NAY neu muon huy.
echo KHONG dong cua so va KHONG gap nap may trong luc chay (15-20 gio).
timeout /t 30
powershell -NoProfile -ExecutionPolicy Bypass -Command "python run.py reaudit 2>&1 | Tee-Object -FilePath runs\reaudit\nhat_ky.txt -Append"
pause
