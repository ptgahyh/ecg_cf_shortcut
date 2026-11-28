# Kiểm toán lại sau khi sửa lỗi Parseval (20/11/2026)

## Việc này làm gì
- Kiểm toán lại **mọi classifier đã huấn luyện** bằng code đã sửa (`audit/decompose.py`). **Không huấn luyện lại** classifier, prior hay classifier máy đo. Nếu thiếu file nào thì job đó bị bỏ qua, không bao giờ tự train.
- Tổng cộng 310 lần kiểm toán:
  - 266 lần cho classifier CNN, gồm E1, E2, E3b, Inception1D, CinC, prior thứ hai, ablation t_start và 12 lần leave-source-out;
  - 32 lần cho HuBERT-ECG;
  - 12 lần mới: HuBERT-ECG hf kiểm toán trên **một tập ECG cố định** (`audit_seed = 0`, cùng ECG và cùng nhiễu cấy cho mọi classifier), lưu ở `runs/foundation/sweep_hf_fixedset`.
- Sau đó tính lại attribution (saliency, IG, GradientSHAP) cho 192 classifier chính và cho HuBERT-ECG hai lần: IG baseline 0 như cũ, và IG **baseline làm mờ** (`runs/foundation/attribution_blur`). Tiếp theo dựng lại mọi báo cáo.
- Cuối cùng ghi bảng so sánh trước/sau vào `runs/reaudit/so_sanh.md`.

## Kết quả cũ không bị xoá
Mỗi kết quả cũ được **chuyển** sang `runs/_truoc_sua_parseval/<cùng đường dẫn>`, ví dụ `runs/sweep_hf/audit_rho0.5_s0` → `runs/_truoc_sua_parseval/sweep_hf/audit_rho0.5_s0`. Các thư mục báo cáo được chép thêm một bản. Muốn quay lại bản cũ thì chuyển ngược về.

## Cách chạy
1. Cắm sạc, tắt chế độ ngủ của máy (script đã tự giữ máy thức khi đang chạy).
2. Mở thư mục `ecg_cf_shortcut`, bấm đúp `5_KIEM_TOAN_LAI.bat`. Cửa sổ sẽ hiện danh sách việc sẽ làm, chưa thay đổi gì. Sau 30 giây sẽ tự bắt đầu; đóng cửa sổ trong lúc đó nếu muốn huỷ.
   - Hoặc gõ trong cửa sổ lệnh: `python run.py reaudit --dry-run` (chỉ xem), rồi `python run.py reaudit`.
3. Thời gian khoảng **15–20 giờ** trên RTX 4050:
   - CNN khoảng 1,5–2,5 phút mỗi classifier;
   - HuBERT-ECG khoảng 6 phút mỗi classifier;
   - attribution khoảng 3 giờ.
4. Nếu bị dừng (tắt máy, lỗi GPU) thì **chạy lại đúng lệnh cũ**. Phần đã xong được bỏ qua, phần đã chuyển sang bản cũ không bị chuyển lại.

Tuỳ chọn:
- `python run.py reaudit --reaudit-only e1 e3b`: chỉ chạy các job có tên chứa `e1` hoặc `e3b`, để thử trước khoảng 45 phút. Sau đó chạy `python run.py reaudit` để làm nốt phần còn lại và dựng báo cáo.
- `--save-edits`: lưu mọi chỉnh sửa counterfactual (float16, khoảng 10 MB mỗi classifier, khoảng 3 GB tổng). Nếu lần sau đổi cách đọc kết quả thì tính lại trên CPU được, không cần GPU. Chỉ dùng khi ổ đĩa còn trống trên 10 GB.

## Kiểm tra nhanh khi đã chạy được vài job
Mở `runs/_truoc_sua_parseval/sweep_hf/sweep_rows.csv` và `runs/sweep_hf/sweep_rows.csv`:
- Các cột `free_flip`, `free_median_rel_l2`, `pgd_free_flip` gần như **giống hệt nhau**. Counterfactual giống hệt nên chỉ có cách đọc thay đổi.
- `free_ser` và `free_planted_share` **giảm vài điểm %**, thứ hạng gần như giữ nguyên.
Nếu `free_flip` khác nhiều thì dừng lại và gửi ảnh chụp màn hình.

## Xong thì gửi lại
- `runs/reaudit/so_sanh.md` và `runs/reaudit/so_sanh.json` (bảng trước/sau của mọi sweep).
- Hoặc chỉ cần nhắn "xong" khi chat đang liên kết với máy; Claude tự đọc các file `runs/...`.

## Code đã đổi
- `src/ecgcf/audit/decompose.py`: thêm `READOUT_VERSION = 2`. Mỗi `results.json` mới có khoá `readout_version`, nên phân biệt được bản cũ và bản mới.
- `src/ecgcf/pipeline.py`:
  - thêm `sweep.audit_only`: không bao giờ train, chỉ kiểm toán;
  - thêm `sweep.clf_dir` cho sweep cấy;
  - thêm `audit.audit_seed`: tập ECG và nhiễu cấy cố định;
  - thêm `audit.save_edits`.
- `run.py`: thêm bước `reaudit`.
- `scripts/reaudit_compare.py` (mới), `scripts/foundation_report.py` (`--fm-attr`, `--name`), `scripts/attribution_baseline.py` (theo `audit_seed`), `scripts/hubert_hf_floor.py` (cùng lỗi Parseval, đã sửa).
- Bản code trước khi sửa nằm ở `_backup_20261120b\`.
