#!/usr/bin/env python
"""Chạy toàn bộ dự án ecg_cf_shortcut bằng một file Python (Windows, Linux, server lab đều được).

    python run.py              -> hiện menu chọn bước
    python run.py setup        -> cài thư viện + PyTorch bản GPU, kiểm tra GPU, chạy thử dữ liệu giả
    python run.py data         -> tạo data/processed/ptbxl_100.npz từ thư mục PTB-XL 1.0.3
    python run.py e1           -> E1: kiểm toán trên PTB-XL thật (kèm cổng E0 kiểm tra prior)
    python run.py e0           -> chỉ chạy lại cổng E0 cho prior của E1
    python run.py e2           -> E2: cấy shortcut có đáp án (sweep rho x seed), mặc định loại baseline
    python run.py e2 --kind all  -> E2 cho cả 3 loại shortcut baseline, hf, gain (chạy nối tiếp)
    python run.py probe        -> E2b: kiểm tra bất biến (nhân biên độ...) trên các classifier E2, vài phút
    python run.py e3b          -> E3b: shortcut thật theo loại máy (CS-12 vs CS100), 5 seed, ~45 phút
    python run.py more         -> mọi phần còn thiếu cho bài: e3b 5 seed, arch2, controls, prior2 (~1 ngày)
    python run.py arch2        -> kiến trúc thứ hai (Inception1D) cho E2 + E3b (~3 giờ)
    python run.py attr         -> baseline attribution (saliency, Integrated Gradients, SHAP) trên mọi classifier (~1-2 giờ GPU)
    python run.py pooled       -> so sánh gộp 12 cấu hình (bootstrap phân tầng + không phân tầng) + thống kê bổ sung, ~2 phút CPU
    python run.py ablation     -> ablation t_start 150/400 trên 20 classifier E3b, không huấn luyện lại (~1,5 giờ)
    python run.py bandprobe    -> probe lọc dải 0,5-40 Hz trên mọi classifier (không nhãn, không cần prior), ~20-40 phút
    python run.py mitigate     -> lọc 0,5-40 Hz có xoá shortcut máy đo/bệnh viện không (lúc test + huấn luyện lại), ~30-60 phút/bộ
    python run.py controls     -> kiểm soát: chỉnh sửa ngẫu nhiên + probe mức nhiễu lệch (vài phút)
    python run.py prior2       -> prior diffusion thứ hai, kiểm toán lại E1 + E3b (~15-20 giờ)
    python run.py d2 --cinc-root D:/cinc2021 -> bộ dữ liệu thứ hai (Georgia + Chapman, AF): prior + E2 + E3b (~1 ngày)
    python run.py e3           -> E3: leave-source-out trên 4 họ máy x 3 seed (lâu nhất, ~1 ngày)
    python run.py reaudit      -> kiểm toán lại mọi classifier sau khi sửa lỗi Parseval (không huấn luyện lại, ~15-20 giờ)
    python run.py all          -> data + e1 + e2 + e3

Tuỳ chọn:
    --quick        chạy bản siêu nhỏ (vài phút) để kiểm tra mọi thứ chạy được, kết quả ghi vào runs/quick/
    --root PATH    thư mục PTB-XL chứa ptbxl_database.csv (mặc định: "archive (1)/ptb-xl-...-1.0.3")
    --lso-seeds N  E3: số seed classifier cho mỗi nguồn (mặc định 3)
    --sources ...  E3: chỉ chạy một số nguồn, ví dụ --sources 2 3  (0 CS-12, 1 AT-6, 2 AT-60, 3 CS100)
    --allow-cpu    cho phép chạy khi không có GPU (rất chậm, chỉ để thử)

Chạy lại bất kỳ lúc nào: bước nào đã xong thì bỏ qua; diffusion đang dở thì chạy tiếp từ checkpoint.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / "archive (1)" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
NPZ = Path("data/processed/ptbxl_100.npz")
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
SOURCES = {0: "CS-12", 1: "AT-6", 2: "AT-60", 3: "CS100"}
# --quick: tiny run on the real data, only to check that every step works end to end
# E2 shortcut strengths, chosen by a small CPU pilot (rho=0.9, 4000 ECGs, 4 epochs; 2026-10-21) so that each
# kind gives a reliance gap comparable to the baseline shortcut (pilot gap: baseline 0.3 mV -> 0.74):
#   hf   0.01 -> 0.00, 0.03 -> 0.20, 0.06 -> 0.67 mV RMS of 42-49 Hz noise
#   gain 0.15 -> 0.04, 0.4 -> 0.24, 0.8 -> 0.52; 1.0 (= x2 amplitude, like 10 vs 20 mm/mV) expected higher
HF_STRENGTH = 0.06
GAIN_STRENGTH = 1.0
QUICK = ["data.max_train=512", "classifier.epochs=1", "diffusion.steps=60", "diffusion.log_every=20", "diffusion.batch_size=16",
         "audit.n_samples=16", "audit.batch_size=8", "audit.pgd_steps=10"]

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass


def keep_awake() -> None:
    """Windows: stop the PC from sleeping (idle sleep) while this script runs. Released when it exits."""
    if os.name == "nt":
        try:
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            print("[i] Đã chặn máy tự ngủ trong lúc chạy (gập nắp vẫn theo cài đặt Power của Windows).")
        except Exception:
            pass


class StepFailed(Exception):
    pass


def free_ram_gb() -> float | None:
    """Available physical RAM in GB (Windows / Linux), None if unknown."""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 2**30
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    except Exception:
        return None
    return None


NEED_RAM_GB = 2.5   # measured peak of one E3 step: ~1.4 GB of data + PyTorch/CUDA (~1 GB)


def check_ram() -> None:
    g = free_ram_gb()
    if g is None:
        return
    print(f"[i] RAM trống hiện tại: {g:.1f} GB (cần khoảng {NEED_RAM_GB} GB).", flush=True)
    if g < NEED_RAM_GB:
        print("[!] RAM trống hơi ít. Nên đóng Chrome/Zalo/game và các cửa sổ run.py cũ rồi chạy lại. "
              "Nếu vẫn chạy và bị lỗi bộ nhớ, script tự thử lại sau 60 giây.", flush=True)


def banner(msg: str) -> None:
    print(f"\n{'=' * 70}\n{msg}\n{'=' * 70}", flush=True)


def py(*args: str, check: bool = True) -> int:
    """Run `python <args>` with the same interpreter, from the project folder, with src/ importable."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = str(HERE / "src") + os.pathsep + env.get("PYTHONPATH", "")
    print("$ python " + " ".join(f'"{a}"' if " " in a else a for a in args), flush=True)
    code = subprocess.call([sys.executable, *args], cwd=HERE, env=env)
    if check and code != 0:
        raise StepFailed(f"lệnh trên lỗi (mã {code})")
    return code


MAX_RETRIES = 6      # long GPU jobs: restart automatically after a crash (driver reset, cuDNN error...)
RETRY_WAIT_S = 60


def cli(cmd: str, cfg: str, sets: list[str]) -> None:
    """Run an ecgcf command; if it crashes, wait and run it again (training resumes from checkpoint).

    Gives up after MAX_RETRIES crashes, or after two crashes in a row that each happen within a
    minute of starting (that looks like a real bug, not a flaky GPU). Every crash is logged to
    runs/crash_log.txt with the time, so a pattern (e.g. always after N minutes = overheating) shows.
    """
    args = ("-m", "ecgcf.cli", cmd, "--config", cfg, "--set", *sets)
    fast_fails = 0
    for attempt in range(MAX_RETRIES + 1):
        t0 = time.time()
        code = py(*args, check=False)
        if code == 0:
            return
        ran = time.time() - t0
        log = HERE / "runs" / "crash_log.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {cmd}  exit={code}  ran={ran / 60:.1f} min  "
                    f"attempt={attempt + 1}\n")
        fast_fails = fast_fails + 1 if ran < 60 else 0
        if code in (130, -2, 3221225786) or fast_fails >= 2 or attempt == MAX_RETRIES:
            raise StepFailed(f"lệnh trên lỗi (mã {code}) sau {attempt + 1} lần thử. Xem runs/crash_log.txt")
        print(f"\n[!] Lệnh bị lỗi sau {ran / 60:.1f} phút (mã {code}). Tự chạy lại sau {RETRY_WAIT_S} giây "
              f"(lần {attempt + 2}/{MAX_RETRIES + 1}); huấn luyện sẽ tiếp tục từ checkpoint...", flush=True)
        time.sleep(RETRY_WAIT_S)


def done(p) -> bool:
    return (HERE / p).exists()


def device_sets(a) -> list[str]:
    return [] if not a.allow_cpu else ["device=auto"]


def require_gpu(a) -> None:
    if a.allow_cpu:
        return
    code = py("-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)", check=False)
    if code != 0:
        raise StepFailed("PyTorch không thấy GPU. Chạy `python run.py setup` trước "
                         "(hoặc thêm --allow-cpu nếu chỉ muốn thử, sẽ rất chậm).")


# ----------------------------------------------------------------------------- steps
def step_setup(a) -> None:
    banner("CÀI ĐẶT: thư viện + PyTorch GPU")
    if sys.version_info < (3, 9):
        raise StepFailed(f"Cần Python >= 3.9, đang dùng {sys.version.split()[0]}")
    print(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    code = py("-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)", check=False)
    if code == 0:
        print("PyTorch đã có và thấy GPU -> không cài lại.")
    elif a.allow_cpu and code == 3:
        print("PyTorch bản CPU (đã cho phép bằng --allow-cpu).")
    else:
        print("Cài PyTorch bản CUDA (~2.5 GB, mất vài phút)...")
        extra = ["--upgrade", "--force-reinstall"] if code == 3 else []
        py("-m", "pip", "install", *extra, "torch", "--index-url", TORCH_INDEX)
    py("-m", "pip", "install", "-r", "requirements.txt")
    py("-c", "import torch; ok=torch.cuda.is_available(); "
             "print('CUDA:', ok, '|', torch.cuda.get_device_name(0) if ok else 'KHÔNG THẤY GPU', '|', "
             "'VRAM %.1f GB' % (torch.cuda.get_device_properties(0).total_memory/2**30) if ok else '')")
    require_gpu(a)
    banner("CHẠY THỬ toàn bộ pipeline trên dữ liệu giả (vài phút)")
    py("-m", "pytest", "tests", "-q")
    py("-m", "ecgcf.cli", "synth", "--out", "data/processed/synthetic.npz", "--n", "700")
    cli("all", "configs/smoke.yaml", device_sets(a))
    print("\n[OK] Cài đặt xong. Bước tiếp: python run.py data")


def step_data(a) -> None:
    banner("DỮ LIỆU: tạo data/processed/ptbxl_100.npz")
    if done(NPZ) and not a.force:
        print(f"Đã có {NPZ} -> bỏ qua (thêm --force để tạo lại).")
    else:
        root = Path(a.root) if a.root else DEFAULT_ROOT
        if not (root / "ptbxl_database.csv").exists():
            raise StepFailed(f"Không thấy ptbxl_database.csv trong:\n  {root}\n"
                             "Dùng --root để chỉ đúng thư mục PTB-XL.")
        py("-m", "ecgcf.cli", "prepare-ptbxl", "--root", str(root), "--out", str(NPZ))
    py("scripts/list_sources.py", str(NPZ))
    print("Kết quả đúng: 21388 bản ghi, 4 nguồn (CS-12 6868, AT-6 7678, AT-60 956, CS100 5886).")


def _need_data() -> None:
    if not done(NPZ):
        raise StepFailed("Chưa có dữ liệu. Chạy `python run.py data` trước.")


def step_e1(a) -> None:
    banner("E1: kiểm toán trên PTB-XL thật" + (" [QUICK]" if a.quick else ""))
    _need_data()
    require_gpu(a)
    cfg, b = "configs/ptbxl_clean.yaml", ("runs/quick/e1" if a.quick else "runs/ptbxl_clean")
    sets = [f"classifier.out={b}/clf.pt", f"diffusion.out={b}/diff.pt", f"audit.out={b}/audit_MI"]
    sets += (QUICK if a.quick else []) + device_sets(a)
    if not done(f"{b}/clf.pt"):
        cli("train-clf", cfg, sets)
    else:
        print(f"Đã có {b}/clf.pt -> bỏ qua huấn luyện classifier.")
    if not done(f"{b}/diff.pt"):
        cli("train-diff", cfg, sets)
    else:
        print(f"Đã có {b}/diff.pt -> bỏ qua huấn luyện diffusion.")
    banner("Cổng E0: prior diffusion có đủ tốt để tin kết quả không")
    py("scripts/prior_check.py", "--config", cfg, "--set", *sets, *(["--n", "16"] if a.quick else []))
    cli("audit", cfg, sets)
    print(f"\n[OK] Kết quả E1: {b}/audit_MI  (results.json, examples.png, budget_curves.png)")


def step_e0(a) -> None:
    banner("Cổng E0: kiểm tra lại prior diffusion của E1 (khoảng 2-5 phút)")
    require_gpu(a)
    b = "runs/ptbxl_clean"
    if not done(f"{b}/diff.pt"):
        raise StepFailed("Chưa có runs/ptbxl_clean/diff.pt. Chạy `python run.py e1` trước.")
    py("scripts/prior_check.py", "--config", "configs/ptbxl_clean.yaml", "--set",
       f"classifier.out={b}/clf.pt", f"diffusion.out={b}/diff.pt", *device_sets(a))
    print(f"\n[OK] Kết quả: {b}/prior_check.json, prior_samples.png, prior_psd.png")


# planted-shortcut kinds for E2: strength (mV for additive kinds, relative factor for gain) and output folder.
# baseline keeps its original folder so the finished 3-seed sweep is reused (only new seeds are trained).
# order = run order for --kind all: hf first (the decisive test for gate G1), then gain, then the two
# extra baseline seeds (fast: its diffusion prior and first 12 classifiers are reused).
SHORTCUTS = {
    "hf": (HF_STRENGTH, "runs/sweep_hf"),
    "gain": (GAIN_STRENGTH, "runs/sweep_gain"),
    "baseline": (0.3, "runs/ptbxl_planted_sweep"),
}


def step_e2(a) -> None:
    kinds = list(SHORTCUTS) if a.kind == "all" else [a.kind]
    seeds = "[" + ",".join(str(i) for i in range(a.seeds)) + "]"
    for kind in kinds:
        strength, out = SHORTCUTS[kind]
        if a.quick:
            out = f"runs/quick/e2_{kind}"
        banner(f"E2: shortcut cấy loại '{kind}' (strength {strength}), {a.seeds} seed" + (" [QUICK]" if a.quick else ""))
        _need_data()
        require_gpu(a)
        check_ram()
        sets = [f"shortcut.kind={kind}", f"shortcut.strength={strength}", f"sweep.out={out}", f"sweep.seeds={seeds}"]
        if a.quick:
            sets += QUICK + ["sweep.rhos=[0.5,1.0]", "sweep.seeds=[0]"]
        cli("sweep", "configs/ptbxl_planted.yaml", sets + device_sets(a))
        print(f"\n[OK] Kết quả E2 ({kind}): {out}/sweep_summary.json")
    if len(kinds) > 1 and not a.quick:
        py("scripts/analyze_sweeps.py", *[SHORTCUTS[k][1] for k in kinds], "--out", "runs/e2_all")


def step_e3(a) -> None:
    banner("E3: leave-source-out" + (" [QUICK]" if a.quick else ""))
    _need_data()
    require_gpu(a)
    check_ram()
    root = "runs/quick/lso" if a.quick else "runs/lso"
    n_seeds = 2 if a.quick else a.lso_seeds  # quick: 2 seeds, to exercise the multi-seed layout
    # one diffusion prior per held-out source (trained without that source); n_seeds classifiers share it.
    # Seed 0 keeps the original file names (clf.pt, audit/) so earlier runs are reused.
    for k in a.sources:
        b = f"{root}/src{k}"
        for s in range(n_seeds):
            sfx = "" if s == 0 else f"_s{s}"
            banner(f"E3 - giữ ra nguồn {k} ({SOURCES.get(k, '?')}), seed {s}")
            sets = [f"seed={s}", f"data.holdout_source={k}", f"classifier.out={b}/clf{sfx}.pt",
                    f"diffusion.out={b}/diff.pt", f"audit.out={b}/audit{sfx}"] + (QUICK if a.quick else []) + device_sets(a)
            if not done(f"{b}/clf{sfx}.pt"):
                cli("train-clf", "configs/ptbxl_clean.yaml", sets)
            if not done(f"{b}/diff.pt"):
                cli("train-diff", "configs/ptbxl_clean.yaml", sets)
            if not done(f"{b}/audit{sfx}/results.json"):
                cli("audit", "configs/ptbxl_clean.yaml", sets)
            else:
                print(f"Nguồn {k}, seed {s} đã xong -> bỏ qua.")
    py("scripts/collect_lso.py", root)
    probe = ["scripts/invariance_probe.py", "--lso", root, "--out", f"{root}/probe"] + (["--n", "200"] if a.quick else [])
    if not a.quick and done("runs/ptbxl_clean/clf.pt"):
        probe += ["--extra", "runs/ptbxl_clean/clf.pt"]
    py(*probe)
    py("scripts/collect_lso.py", root)  # again, now joined with the probe scores
    print(f"\n[OK] Kết quả E3: {root}/lso_table.csv  và  {root}/probe/")


def _e3b(a, out, extra=(), title="E3b") -> None:
    sets = [f"sweep.out={out}", "sweep.seeds=[" + ",".join(str(i) for i in range(a.e3b_seeds)) + "]",
            *extra] + device_sets(a)
    if a.quick:
        sets += ["classifier.epochs=1", "device_epochs=1", "audit.n_samples=16", "audit.batch_size=8",
                 "audit.pgd_steps=10", "sweep.rhos=[0.5,1.0]", "sweep.seeds=[0]"]
    cli("confound", "configs/ptbxl_confound.yaml", sets)
    py("scripts/invariance_probe.py", out, "--out", f"{out}/probe", *(["--n", "200"] if a.quick else []),
       *(["--device", "cpu"] if a.allow_cpu else []))
    print(f"\n[OK] Kết quả {title}: {out}/sweep_summary.json, {out}/sweep_rows.csv, {out}/probe/summary.md")


def _need_prior_e1(a) -> str:
    p = "runs/quick/e1/diff.pt" if a.quick else "runs/ptbxl_clean/diff.pt"
    if not done(p):
        raise StepFailed(f"Cần prior diffusion của E1 ({p}). Chạy `python run.py e1` trước.")
    return p


def step_e3b(a) -> None:
    """E3b: real recorder shortcut (CS-12 vs CS100) with controlled strength; reuses the E1 diffusion prior."""
    banner(f"E3b: shortcut thật theo loại máy (CS-12 vs CS100), 4 mức rho x {a.e3b_seeds} seed" + (" [QUICK]" if a.quick else ""))
    _need_data(); require_gpu(a); check_ram()
    prior = _need_prior_e1(a)
    _e3b(a, "runs/quick/e3b" if a.quick else "runs/e3b_device", [f"diffusion.out={prior}"])


def step_arch2(a) -> None:
    """Second classifier architecture (Inception1D): E2 (3 artefacts x 4 rho x 3 seeds) + E3b, reusing every prior."""
    banner("ARCH2: kiến trúc thứ hai (Inception1D) cho E2 và E3b, dùng lại prior đã có" + (" [QUICK]" if a.quick else ""))
    _need_data(); require_gpu(a); check_ram()
    root = "runs/quick/arch2" if a.quick else "runs/arch2"
    dirs = []
    for kind, (strength, src) in SHORTCUTS.items():
        prior = f"runs/quick/e2_{kind}/diff.pt" if a.quick else f"{src}/diff.pt"
        if not done(prior):
            print(f"[bỏ qua] chưa có prior của E2 loại {kind} ({prior})")
            continue
        out = f"{root}/sweep_{kind}"
        sets = [f"shortcut.kind={kind}", f"shortcut.strength={strength}", f"sweep.out={out}", f"sweep.prior={prior}",
                "classifier.arch=inception1d", "sweep.seeds=[0,1,2]"] + device_sets(a)
        if a.quick:
            sets += QUICK + ["sweep.rhos=[0.5,1.0]", "sweep.seeds=[0]"]
        banner(f"ARCH2 - E2 loại {kind}")
        cli("sweep", "configs/ptbxl_planted.yaml", sets)
        dirs.append(out)
    if len(dirs) > 1:
        py("scripts/analyze_sweeps.py", *dirs, "--out", f"{root}/e2_all")
    if dirs:
        py("scripts/invariance_probe.py", *dirs, "--out", f"{root}/e2b_probe", *(["--n", "200"] if a.quick else []),
           *(["--device", "cpu"] if a.allow_cpu else []))
    prior = _need_prior_e1(a)
    banner("ARCH2 - E3b")
    _e3b(a, f"{root}/e3b_device", [f"diffusion.out={prior}", "classifier.arch=inception1d"], "ARCH2 E3b")


def step_controls(a) -> None:
    """Controls on every finished classifier: random equal-norm edits + probe battery with mismatched strengths."""
    banner("CONTROLS: chỉnh sửa ngẫu nhiên cùng chuẩn + phép thử bất biến với mức nhiễu lệch")
    _need_data()
    dev = ["--device", "cpu"] if a.allow_cpu else []
    py("scripts/random_edit_control.py", "--out", "runs/controls/random_edits", *dev)
    dirs = [d for d in ("runs/ptbxl_planted_sweep", "runs/sweep_hf", "runs/sweep_gain", "runs/e3b_device") if done(d)]
    py("scripts/invariance_probe.py", *dirs, "--battery", "alt", "--out", "runs/controls/probe_alt", *dev)
    print("\n[OK] Kết quả: runs/controls/random_edits/summary.json, runs/controls/probe_alt/summary.md")


def step_prior2(a) -> None:
    """Second diffusion prior (seed 1) for E1/E3b: are the audit conclusions the same with another prior?"""
    banner("PRIOR2: prior diffusion thứ hai (seed 1), rồi kiểm toán lại E1 và E3b (~15-20 giờ, chạy qua đêm)")
    _need_data(); require_gpu(a); check_ram()
    _need_prior_e1(a)
    root = "runs/quick/prior2" if a.quick else "runs/prior2"
    clf = "runs/quick/e1/clf.pt" if a.quick else "runs/ptbxl_clean/clf.pt"
    sets = ["seed=1", f"classifier.out={clf}", f"diffusion.out={root}/diff.pt", f"audit.out={root}/audit_MI"]
    sets += (QUICK if a.quick else []) + device_sets(a)
    if not done(f"{root}/diff.pt"):
        cli("train-diff", "configs/ptbxl_clean.yaml", sets)
    if not done(f"{root}/audit_MI/results.json"):
        cli("audit", "configs/ptbxl_clean.yaml", [x if x != "seed=1" else "seed=0" for x in sets])
    clf_dir = "runs/quick/e3b" if a.quick else "runs/e3b_device"
    _e3b(a, f"{root}/e3b_device", [f"diffusion.out={root}/diff.pt", f"sweep.clf_dir={clf_dir}"], "PRIOR2 E3b")


CINC_NPZ = Path("data/processed/cinc_100.npz")


def step_d2(a) -> None:
    """Second dataset (CinC 2021 Georgia + Chapman-Shaoxing, target AF): prior -> E2 (3 artefacts) -> E3b (site)."""
    banner("D2: bộ dữ liệu thứ hai (Georgia + Chapman-Shaoxing, nhãn AF)" + (" [QUICK]" if a.quick else ""))
    if not done(CINC_NPZ):
        if a.cinc_root and (Path(a.cinc_root) / "georgia").exists():
            py("scripts/prepare_cinc2021.py", "build", "--root", a.cinc_root, "--out", str(CINC_NPZ))
        else:
            raise StepFailed("Chưa có data/processed/cinc_100.npz. Tải dữ liệu trước:\n"
                             "  python scripts/prepare_cinc2021.py download --out D:/cinc2021\n"
                             "rồi chạy: python run.py d2 --cinc-root D:/cinc2021")
    require_gpu(a); check_ram()
    root = "runs/quick/cinc" if a.quick else "runs/cinc"
    prior = f"{root}/diff.pt"
    qd = ["diffusion.steps=60", "diffusion.log_every=20", "diffusion.batch_size=16", "data.max_train=512"] if a.quick else []
    if not done(prior):
        banner("D2 - prior diffusion (~15-20 giờ; dừng giữa chừng thì chạy lại, sẽ tiếp tục từ checkpoint)")
        cli("train-diff", "configs/cinc_prior.yaml", [f"diffusion.out={prior}", f"classifier.out={root}/_unused.pt"] + qd + device_sets(a))
    dirs = []
    for kind, (strength, _) in SHORTCUTS.items():
        out = f"{root}/sweep_{kind}"
        sets = [f"shortcut.kind={kind}", f"shortcut.strength={strength}", f"sweep.out={out}", f"sweep.prior={prior}",
                "sweep.seeds=[0,1,2]"] + device_sets(a)
        if a.quick:
            sets += QUICK + ["sweep.rhos=[0.5,1.0]", "sweep.seeds=[0]"]
        banner(f"D2 - E2 loại {kind}")
        cli("sweep", "configs/cinc_planted.yaml", sets)
        dirs.append(out)
    py("scripts/analyze_sweeps.py", *dirs, "--out", f"{root}/e2_all")
    probe = ["--npz", str(CINC_NPZ), "--target", "0"] + (["--n", "200"] if a.quick else []) + (["--device", "cpu"] if a.allow_cpu else [])
    py("scripts/invariance_probe.py", *dirs, "--out", f"{root}/e2b_probe", *probe)
    banner("D2 - E3b: shortcut theo bệnh viện (Georgia vs Chapman-Shaoxing)")
    sets = [f"sweep.out={root}/e3b_site", f"diffusion.out={prior}",
            "sweep.seeds=[" + ",".join(str(i) for i in range(a.e3b_seeds)) + "]"] + device_sets(a)
    if a.quick:
        sets += ["classifier.epochs=1", "device_epochs=1", "audit.n_samples=16", "audit.batch_size=8",
                 "audit.pgd_steps=10", "sweep.rhos=[0.5,1.0]", "sweep.seeds=[0]"]
    cli("confound", "configs/cinc_confound.yaml", sets)
    py("scripts/invariance_probe.py", f"{root}/e3b_site", "--out", f"{root}/e3b_site/probe", *probe)
    print(f"\n[OK] Kết quả D2: {root}/e2_all/summary.md, {root}/e3b_site/sweep_summary.json")


def step_more(a) -> None:
    """Everything still missing for the paper, shortest first: E3b 5 seeds -> arch2 -> controls -> D2 -> prior2."""
    steps = [step_e3b, step_arch2, step_controls]
    if done(CINC_NPZ) or (a.cinc_root and (Path(a.cinc_root) / "georgia").exists()):
        steps.append(step_d2)
    else:
        print("[i] Chưa có dữ liệu thứ hai -> bỏ qua D2 (tải về rồi chạy `python run.py d2 --cinc-root ...`).")
    for f in steps + [step_prior2]:
        f(a)


def step_probe(a) -> None:
    """E2b: nuisance-invariance probe on the finished E2 classifiers (a few minutes, no training)."""
    banner("E2b: kiểm tra bất biến (nhân biên độ, trôi nền, nhiễu cao tần) trên các classifier E2")
    _need_data()
    if a.quick:
        dirs = [d for d in (f"runs/quick/e2_{k}" for k in SHORTCUTS) if done(d)]
        out, extra = "runs/quick/e2b_invariance", ["--n", "200"]
    else:
        dirs = [SHORTCUTS[k][1] for k in ("baseline", "hf", "gain") if done(SHORTCUTS[k][1])]
        out, extra = "runs/e2b_invariance", []
    if not dirs:
        raise StepFailed("Chưa có kết quả E2 nào. Chạy `python run.py e2 --kind all` trước.")
    py("scripts/invariance_probe.py", *dirs, "--out", out, *extra, *(["--device", "cpu"] if a.allow_cpu else []))
    print(f"\n[OK] Kết quả: {out}/summary.md và {out}/probe_spearman.png")


def step_attr(a) -> None:
    """Attribution baseline (saliency / Integrated Gradients / GradientSHAP) on every finished classifier."""
    banner("ATTR: baseline attribution (saliency, IG, SHAP) trên mọi classifier đã kiểm toán" + (" [QUICK]" if a.quick else ""))
    _need_data()
    check_ram()
    args = ["--quick"] if a.quick else []
    py("scripts/attribution_baseline.py", *args, *(["--device", "cpu"] if a.allow_cpu else []))
    out = "runs/quick/attribution" if a.quick else "runs/attribution"
    print(f"\n[OK] Kết quả: {out}/summary.md, {out}/attribution_rows.csv")


TSTART_ABLATION = (150, 400)   # main analysis uses 250


def step_ablation(a) -> None:
    """Re-audit the finished E3b classifiers with other diffusion inversion depths (no retraining)."""
    banner("ABLATION: độ sâu nghịch đảo diffusion t_start (150, 400; chính = 250) trên 20 classifier E3b"
           + (" [QUICK]" if a.quick else ""))
    _need_data(); require_gpu(a); check_ram()
    prior = _need_prior_e1(a)
    clf_dir = "runs/quick/e3b" if a.quick else "runs/e3b_device"
    if not done(f"{clf_dir}/sweep_rows.csv"):
        raise StepFailed(f"Chưa có kết quả E3b ({clf_dir}). Chạy `python run.py e3b` trước.")
    root = "runs/quick/ablation" if a.quick else "runs/ablation"
    seeds = "[0]" if a.quick else "[" + ",".join(str(i) for i in range(a.e3b_seeds)) + "]"
    folders = [f"{clf_dir}=250"]
    for t in TSTART_ABLATION:
        out = f"{root}/tstart{t}"
        sets = [f"sweep.out={out}", f"sweep.clf_dir={clf_dir}", f"sweep.seeds={seeds}", f"audit.t_start={t}",
                f"diffusion.out={prior}"] + device_sets(a)
        if a.quick:
            sets += ["audit.n_samples=16", "audit.batch_size=8", "audit.pgd_steps=10", "sweep.rhos=[0.5,1.0]"]
        cli("confound", "configs/ptbxl_confound.yaml", sets)
        folders.append(f"{out}={t}")
    py("scripts/ablation_report.py", *folders, "--out", f"{root}/tstart_summary")
    print(f"\n[OK] Kết quả: {root}/tstart_summary.md")


def step_bandprobe(a) -> None:
    """Band-restriction probe (label-free, no prior) on every audited classifier: forward passes only."""
    banner("BANDPROBE: probe lọc về dải 0,5-40 Hz + probe biên độ trên mọi classifier đã kiểm toán" + (" [QUICK]" if a.quick else ""))
    _need_data(); check_ram()
    py("scripts/band_probe.py", *(["--quick"] if a.quick else []), *(["--device", "cpu"] if a.allow_cpu else []))
    out = "runs/quick/band_probe" if a.quick else "runs/band_probe"
    print(f"\n[OK] Kết quả: {out}/summary.md, {out}/band_probe_rows.csv")


def step_mitigate(a) -> None:
    """Mitigation of the recorder / site shortcut by a uniform 0.5-40 Hz band-pass (test-time + retrained)."""
    banner("MITIGATE: lọc 0,5-40 Hz có xoá được shortcut máy đo / bệnh viện không (E3b: lúc test + huấn luyện lại)"
           + (" [QUICK]" if a.quick else ""))
    _need_data(); require_gpu(a); check_ram()
    todo = [("configs/ptbxl_confound.yaml", "runs/quick/e3b" if a.quick else "runs/e3b_device", "ptbxl")]
    if not a.quick and done("runs/cinc/e3b_site/sweep_rows.csv") and CINC_NPZ.exists():
        todo.append(("configs/cinc_confound.yaml", "runs/cinc/e3b_site", "cinc"))
    for cfg, clf_dir, name in todo:
        if not done(f"{clf_dir}/sweep_rows.csv"):
            raise StepFailed(f"Chưa có kết quả E3b ({clf_dir}). Chạy `python run.py e3b` trước.")
        out = f"runs/quick/mitigation/{name}" if a.quick else f"runs/mitigation/{name}"
        extra = ["--rhos", "0.5", "1.0", "--seeds", "0", "--set", "classifier.epochs=1", "device_epochs=1"] if a.quick else \
                ["--seeds", *[str(i) for i in range(a.e3b_seeds)]]
        sets = device_sets(a)
        if sets:
            extra += (sets if "--set" in extra else ["--set", *sets])
        py("scripts/mitigation.py", "--config", cfg, "--clf-dir", clf_dir, "--out", out, *extra)
        print(f"\n[OK] Kết quả: {out}/summary.md")


# HuBERT-ECG fine-tuning recipe (Coppola et al.): small encoder rate, frozen conv encoder; larger rate for the
# new linear head; gradient clipping for the Transformer. Numbers written so yaml reads them as floats.
FM_SETS = ["classifier.arch=hubert_ecg", "classifier.pretrained=true", "classifier.lr=3.0e-05",
           "classifier.head_lr=1.0e-03", "classifier.wd=1.0e-02", "classifier.dropout=0.1",
           "classifier.batch_size=32", "classifier.clip=1.0"]


def step_foundation(a) -> None:
    """Pretrained Transformer (HuBERT-ECG small, 30 M parameters): E3b recorder sweep (4 rho x 5 seeds) and
    planted sweeps (default hf, 4 rho x 3 seeds), then every audit read-out and the band probe, then a report
    next to the two CNNs. Follow-up: kept out of the 12 main configurations."""
    banner("FOUNDATION: mô hình nền tảng HuBERT-ECG (Transformer tiền huấn luyện) - E3b + shortcut cấy, rồi kiểm toán"
           + (" [QUICK]" if a.quick else ""))
    _need_data(); require_gpu(a); check_ram()
    code = py("-c", "import transformers, huggingface_hub, safetensors", check=False)
    if code != 0:
        raise StepFailed("Thiếu thư viện. Chạy: pip install \"transformers>=4.40,<5\" huggingface_hub safetensors")
    root = "runs/quick/foundation" if a.quick else "runs/foundation"
    # download the pretrained weights once (~122 MB) before the long jobs, so a network error shows up now
    py("-c", "from ecgcf.models.hubert_ecg import pretrained_path; print('[fm] weights:', pretrained_path())")
    dirs = []
    for kind in [k for k in a.fm_kinds if k != "none"]:
        strength, src = SHORTCUTS[kind]
        prior = f"runs/quick/e2_{kind}/diff.pt" if a.quick else f"{src}/diff.pt"
        if not done(prior):
            print(f"[bỏ qua] chưa có prior của E2 loại {kind} ({prior})")
            continue
        out = f"{root}/sweep_{kind}"
        sets = [f"shortcut.kind={kind}", f"shortcut.strength={strength}", f"sweep.out={out}", f"sweep.prior={prior}",
                "sweep.seeds=[0,1,2]", *FM_SETS, "classifier.epochs=10", "audit.batch_size=16"] + device_sets(a)
        if a.quick:
            sets += QUICK + ["sweep.rhos=[0.5,1.0]", "sweep.seeds=[0]"]
        banner(f"FOUNDATION - E2 loại {kind}")
        cli("sweep", "configs/ptbxl_planted.yaml", sets)
        dirs.append(out)
    prior = _need_prior_e1(a)
    e3b_out = f"{root}/e3b_device"
    ref = HERE / ("runs/quick/e3b" if a.quick else "runs/e3b_device") / "device_clf.pt"
    if ref.exists() and not done(f"{e3b_out}/device_clf.pt"):  # same recorder ruler as the main E3b sweep
        (HERE / e3b_out).mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref, HERE / e3b_out / "device_clf.pt")
    banner("FOUNDATION - E3b (loại máy CS-12 vs CS100)")
    _e3b(a, e3b_out, [f"diffusion.out={prior}", *FM_SETS, "classifier.epochs=15", "audit.batch_size=16"], "FOUNDATION E3b")
    if dirs:
        py("scripts/invariance_probe.py", *dirs, "--out", f"{root}/e2b_probe", *(["--n", "200"] if a.quick else []),
           *(["--device", "cpu"] if a.allow_cpu else []))
    cpu = ["--device", "cpu"] if a.allow_cpu else []
    py("scripts/attribution_baseline.py", "--only", root, "--out", f"{root}/attribution", "--chunk", "4",
       *(["--quick"] if a.quick else []), *cpu)
    py("scripts/band_probe.py", "--only", root, "--out", f"{root}/band_probe", *(["--quick"] if a.quick else []), *cpu)
    py("scripts/foundation_report.py", "--fm", root, *(["--n-boot", "200"] if a.quick else []))
    print(f"\n[OK] Kết quả: {root}/report.md")


def step_single(a) -> None:
    """Single-model PASS / FAIL decisions from clean reference classifiers (CPU, seconds)."""
    banner("SINGLE: quyết định ĐẠT / KHÔNG ĐẠT cho MỘT classifier, ngưỡng lấy từ các classifier sạch (rho = 0,5)")
    for p in ("runs/band_probe/band_probe_rows.csv", "runs/attribution/attribution_rows.csv"):
        if not done(p):
            raise StepFailed(f"Chưa có {p}. Chạy `python run.py attr` và `python run.py bandprobe` trước.")
    py("scripts/single_model.py")
    py("scripts/sensitivity.py")


def step_pooled(a) -> None:
    """Pooled 12-configuration bootstrap of the label-free read-out (CPU, about a minute)."""
    banner("POOLED: so sánh gộp 12 cấu hình (bootstrap phân tầng theo rho và không phân tầng)")
    rows = "runs/quick/attribution/attribution_rows.csv" if a.quick else "runs/attribution/attribution_rows.csv"
    if not done(rows):
        raise StepFailed(f"Chưa có {rows}. Chạy `python run.py attr` trước.")
    py("scripts/pooled_bootstrap.py", "--rows", rows, *(["--n-boot", "200"] if a.quick else []))
    if not a.quick:
        py("scripts/extra_stats.py")



# ----------------------------------------------------------------------------- re-audit (Parseval fix, 20/11/2026)
OLD_ROOT = Path("runs/_truoc_sua_parseval")   # old audits are MOVED here (nothing is deleted)


def _move_old(job: str, folder: str, patterns) -> None:
    """Move the old audits of one folder to runs/_truoc_sua_parseval/<same path>, once.

    A marker file is written when the move is complete; after that the folder is never touched again, so a
    re-run continues where it stopped and never moves new audits away."""
    src = HERE / folder
    dst = HERE / OLD_ROOT / Path(folder).relative_to("runs")
    mark = dst / f"DA_CHUYEN_{job}.txt"
    if mark.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for pat in patterns:
        for p in sorted(src.glob(pat)):
            t = dst / p.name
            if t.exists():
                t = dst / (p.name + "_trung")
            shutil.move(str(p), str(t))
            n += 1
    mark.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: đã chuyển {n} mục của {folder} (bản trước khi sửa lỗi "
                    "Parseval trong audit/decompose.py)\n", encoding="utf-8")
    print(f"[reaudit] {folder}: đã chuyển {n} kết quả cũ sang {dst}", flush=True)


def _copy_old(folder: str) -> None:
    """Keep a copy of a report folder (it is rewritten later)."""
    src, dst = HERE / folder, HERE / OLD_ROOT / Path(folder).relative_to("runs")
    if src.exists() and not dst.exists():
        shutil.copytree(src, dst)


def _grid(folder: str):
    import re
    tags = [re.match(r"clf_rho([\d.]+)_s(\d+)\.pt$", p.name) for p in (HERE / folder).glob("clf_rho*_s*.pt")]
    tags = [t for t in tags if t]
    rhos = sorted({float(t.group(1)) for t in tags})
    seeds = sorted({int(t.group(2)) for t in tags})
    return "[" + ",".join(str(r) for r in rhos) + "]", "[" + ",".join(str(x) for x in seeds) + "]", len(tags)


def _old_strength(folder: str, kind: str) -> float:
    import json
    for p in (HERE / folder / "sweep_summary.json", HERE / OLD_ROOT / Path(folder).relative_to("runs") / "sweep_summary.json"):
        if p.exists():
            sh = json.loads(p.read_text(encoding="utf-8")).get("shortcut") or {}
            if sh.get("kind") not in (None, kind):
                raise StepFailed(f"{folder}: loại shortcut trong sweep_summary.json là {sh.get('kind')}, không phải {kind}")
            if sh.get("strength") is not None:
                return float(sh["strength"])
    return SHORTCUTS[kind][0]


def reaudit_jobs():
    """Every audit whose numbers are in the paper, most important first. Same settings as when they were made."""
    J = [("e1", "audit", "configs/ptbxl_clean.yaml", "runs/ptbxl_clean", ["audit_MI"],
          ["classifier.out=runs/ptbxl_clean/clf.pt", "diffusion.out=runs/ptbxl_clean/diff.pt",
           "audit.out=runs/ptbxl_clean/audit_MI"], "runs/ptbxl_clean/audit_MI")]
    for kind in ("hf", "baseline", "gain"):          # E2, PTB-XL ResNet1D (prior inside the sweep folder)
        J.append((f"e2_{kind}", "sweep", "configs/ptbxl_planted.yaml", SHORTCUTS[kind][1], None, [f"kind={kind}"], None))
    J.append(("e3b", "confound", "configs/ptbxl_confound.yaml", "runs/e3b_device", None,
              ["diffusion.out=runs/ptbxl_clean/diff.pt"], None))
    for kind in ("hf", "baseline", "gain"):
        J.append((f"arch2_{kind}", "sweep", "configs/ptbxl_planted.yaml", f"runs/arch2/sweep_{kind}", None,
                  [f"kind={kind}", f"sweep.prior={SHORTCUTS[kind][1]}/diff.pt", "classifier.arch=inception1d"], None))
    J.append(("arch2_e3b", "confound", "configs/ptbxl_confound.yaml", "runs/arch2/e3b_device", None,
              ["diffusion.out=runs/ptbxl_clean/diff.pt", "classifier.arch=inception1d"], None))
    for kind in ("hf", "baseline", "gain"):
        J.append((f"cinc_{kind}", "sweep", "configs/cinc_planted.yaml", f"runs/cinc/sweep_{kind}", None,
                  [f"kind={kind}", "sweep.prior=runs/cinc/diff.pt"], None))
    J.append(("cinc_site", "confound", "configs/cinc_confound.yaml", "runs/cinc/e3b_site", None,
              ["diffusion.out=runs/cinc/diff.pt"], None))
    J.append(("prior2_e1", "audit", "configs/ptbxl_clean.yaml", "runs/prior2", ["audit_MI"],
              ["seed=0", "classifier.out=runs/ptbxl_clean/clf.pt", "diffusion.out=runs/prior2/diff.pt",
               "audit.out=runs/prior2/audit_MI"], "runs/prior2/audit_MI"))
    J.append(("prior2_e3b", "confound", "configs/ptbxl_confound.yaml", "runs/prior2/e3b_device", None,
              ["diffusion.out=runs/prior2/diff.pt", "sweep.clf_dir=runs/e3b_device"], None))
    for t in TSTART_ABLATION:
        J.append((f"tstart{t}", "confound", "configs/ptbxl_confound.yaml", f"runs/ablation/tstart{t}", None,
                  ["diffusion.out=runs/ptbxl_clean/diff.pt", "sweep.clf_dir=runs/e3b_device", f"audit.t_start={t}"], None))
    J.append(("fm_hf", "sweep", "configs/ptbxl_planted.yaml", "runs/foundation/sweep_hf", None,
              ["kind=hf", "sweep.prior=runs/sweep_hf/diff.pt", *FM_SETS, "classifier.epochs=10", "audit.batch_size=16"], None))
    J.append(("fm_e3b", "confound", "configs/ptbxl_confound.yaml", "runs/foundation/e3b_device", None,
              ["diffusion.out=runs/ptbxl_clean/diff.pt", *FM_SETS, "classifier.epochs=15", "audit.batch_size=16"], None))
    # new: HuBERT-ECG hf audited on ONE fixed set of ECGs (audit_seed 0) for every classifier (Note S7)
    J.append(("fm_hf_fixed", "sweep", "configs/ptbxl_planted.yaml", "runs/foundation/sweep_hf_fixedset", [],
              ["kind=hf", "sweep.prior=runs/sweep_hf/diff.pt", "sweep.clf_dir=runs/foundation/sweep_hf", "audit.audit_seed=0",
               *FM_SETS, "classifier.epochs=10", "audit.batch_size=16"], None))
    for k in SOURCES:                                   # E3 leave-one-recorder-out (not in the paper's tables)
        b = f"runs/lso/src{k}"
        for s in range(3):
            sfx = "" if s == 0 else f"_s{s}"
            J.append((f"lso{k}_s{s}", "audit", "configs/ptbxl_clean.yaml", b, [f"audit{sfx}"],
                      [f"seed={s}", f"data.holdout_source={k}", f"classifier.out={b}/clf{sfx}.pt",
                       f"diffusion.out={b}/diff.pt", f"audit.out={b}/audit{sfx}"], f"{b}/audit{sfx}"))
    return J


def step_reaudit(a) -> None:
    """Audit every trained classifier again with the fixed read-outs (no training), then rebuild every report."""
    banner("REAUDIT: kiểm toán lại mọi classifier sau khi sửa lỗi Parseval (KHÔNG huấn luyện lại; ~15-20 giờ GPU)")
    if a.dry_run:  # list what would be done, change nothing
        tot = 0
        for job, cmd, cfg, folder, patterns, sets, single_out in reaudit_jobs():
            clf_src = next((x.split("=", 1)[1] for x in sets if x.startswith("sweep.clf_dir=")), folder)
            if cmd == "audit":
                clf = next(x.split("=", 1)[1] for x in sets if x.startswith("classifier.out="))
                n = int(done(clf))
                state = "xong" if done(f"{single_out}/results.json") and (HERE / OLD_ROOT / Path(folder).relative_to("runs") / f"DA_CHUYEN_{job}.txt").exists() else "chờ"
            else:
                _, _, n = _grid(clf_src)
                mark = (HERE / OLD_ROOT / Path(folder).relative_to("runs") / f"DA_CHUYEN_{job}.txt").exists()
                new = len(list((HERE / folder).glob("audit_rho*_s*/results.json"))) if mark else 0
                state = f"{new}/{n} xong" if mark else "chờ"
            tot += n
            print(f"  {job:13s} {cmd:8s} {folder:38s} {n:3d} classifier   [{state}]")
        print(f"\nTổng {tot} lần kiểm toán. Chưa thay đổi gì (--dry-run).")
        return
    _need_data(); require_gpu(a); check_ram()
    if not CINC_NPZ.exists():
        raise StepFailed(f"Thiếu {CINC_NPZ} (cần cho các sweep CinC).")
    code = py("-c", "from ecgcf.audit import decompose as d; import sys; sys.exit(0 if getattr(d, 'READOUT_VERSION', 1) >= 2 else 4)",
              check=False)
    if code != 0:
        raise StepFailed("src/ecgcf/audit/decompose.py chưa phải bản đã sửa (READOUT_VERSION < 2).")
    py("-m", "pytest", "tests", "-q", "-k", "parseval or band_energy")
    jobs = reaudit_jobs()
    if a.reaudit_only:
        jobs = [j for j in jobs if any(o in j[0] for o in a.reaudit_only)]
    extra = ["sweep.audit_only=true"] + (["audit.save_edits=true"] if a.save_edits else []) + device_sets(a)
    t_all = time.time()
    for i, (job, cmd, cfg, folder, patterns, sets, single_out) in enumerate(jobs, 1):
        banner(f"REAUDIT {i}/{len(jobs)}: {job}  ({folder})   đã chạy {(time.time() - t_all) / 3600:.1f} giờ")
        clf_src = next((x.split("=", 1)[1] for x in sets if x.startswith("sweep.clf_dir=")), folder)
        if cmd == "audit":
            clf = next(x.split("=", 1)[1] for x in sets if x.startswith("classifier.out="))
            if not done(clf):
                print(f"[bỏ qua] không có {clf}")
                continue
        elif not list((HERE / clf_src).glob("clf_rho*_s*.pt")):
            print(f"[bỏ qua] không có classifier trong {clf_src}")
            continue
        if patterns is None:
            patterns = ["audit_rho*_s*", "sweep_rows.csv", "sweep_summary.json"]
        _move_old(job, folder, patterns)
        if cmd == "audit":
            if done(f"{single_out}/results.json"):
                print(f"[reaudit] {single_out} đã xong -> bỏ qua")
                continue
            cli("audit", cfg, sets + extra)
            continue
        rhos, seeds, n = _grid(clf_src)
        sets = list(sets)
        if sets and sets[0].startswith("kind="):
            kind = sets.pop(0).split("=", 1)[1]
            sets = [f"shortcut.kind={kind}", f"shortcut.strength={_old_strength(folder if clf_src == folder else clf_src, kind)}"] + sets
        print(f"[reaudit] {n} classifier, rho {rhos}, seed {seeds}", flush=True)
        cli(cmd, cfg, [f"sweep.out={folder}", f"sweep.rhos={rhos}", f"sweep.seeds={seeds}"] + sets + extra)
    if a.reaudit_only:
        print("\n[OK] Xong các job đã chọn (--reaudit-only). Chạy lại không có tuỳ chọn này để làm phần còn lại + báo cáo.")
        return

    banner("REAUDIT: dựng lại báo cáo (CPU) và attribution (GPU ~2-3 giờ)")
    for f in ("runs/e2_all", "runs/arch2/e2_all", "runs/cinc/e2_all", "runs/band_probe", "runs/single_model",
              "runs/robustness", "runs/foundation/band_probe"):
        _copy_old(f)
    for f in ("runs/foundation/report.md", "runs/foundation/report.json", "runs/foundation/rows.csv",
              "runs/ablation/tstart_summary.md", "runs/ablation/tstart_summary.json", "runs/lso/lso_table.csv"):
        dst = HERE / OLD_ROOT / Path(f).relative_to("runs")
        if (HERE / f).exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(HERE / f, dst)
    py("scripts/analyze_sweeps.py", "runs/sweep_hf", "runs/sweep_gain", "runs/ptbxl_planted_sweep", "--out", "runs/e2_all")
    py("scripts/analyze_sweeps.py", *[f"runs/arch2/sweep_{k}" for k in SHORTCUTS], "--out", "runs/arch2/e2_all")
    py("scripts/analyze_sweeps.py", *[f"runs/cinc/sweep_{k}" for k in SHORTCUTS], "--out", "runs/cinc/e2_all")
    py("scripts/collect_lso.py", "runs/lso")
    py("scripts/ablation_report.py", "runs/e3b_device=250", *[f"runs/ablation/tstart{t}={t}" for t in TSTART_ABLATION],
       "--out", "runs/ablation/tstart_summary")
    py("scripts/robustness_report.py")
    py("scripts/band_probe.py", "--report-only")
    py("scripts/band_probe.py", "--only", "runs/foundation", "--out", "runs/foundation/band_probe", "--report-only")
    cpu = ["--device", "cpu"] if a.allow_cpu else []
    # attribution maps do not change, but their SER / planted share do: recompute (old rows kept for comparison)
    _move_old("attr", "runs/attribution", ["*"])
    py("scripts/attribution_baseline.py", *cpu)
    _move_old("attr_fm", "runs/foundation/attribution", ["*"])
    py("scripts/attribution_baseline.py", "--only", "runs/foundation", "--out", "runs/foundation/attribution", "--chunk", "4", *cpu)
    py("scripts/attribution_baseline.py", "--only", "runs/foundation", "--out", "runs/foundation/attribution_blur",
       "--chunk", "4", "--ig-baseline", "blur", *cpu)
    py("scripts/single_model.py")
    py("scripts/sensitivity.py")
    py("scripts/pooled_bootstrap.py")
    py("scripts/extra_stats.py")
    py("scripts/foundation_report.py")
    py("scripts/foundation_report.py", "--fm-attr", "runs/foundation/attribution_blur/attribution_rows.csv",
       "--name", "report_ig_blur")
    py("scripts/hubert_hf_floor.py", "runs")
    py("scripts/reaudit_compare.py")
    print(f"\n[OK] Xong sau {(time.time() - t_all) / 3600:.1f} giờ. Gửi lại file runs/reaudit/so_sanh.md (và so_sanh.json).")

STEPS = {"setup": step_setup, "data": step_data, "e0": step_e0, "e1": step_e1, "e2": step_e2, "probe": step_probe,
         "e3": step_e3, "e3b": step_e3b, "arch2": step_arch2, "controls": step_controls, "prior2": step_prior2,
         "d2": step_d2, "more": step_more, "attr": step_attr, "ablation": step_ablation, "pooled": step_pooled,
         "bandprobe": step_bandprobe, "mitigate": step_mitigate, "single": step_single,
         "foundation": step_foundation, "reaudit": step_reaudit}
MENU = [
    ("setup", "Cài đặt + kiểm tra GPU + chạy thử dữ liệu giả (làm 1 lần)"),
    ("data", "Tạo dữ liệu PTB-XL (3-5 phút)"),
    ("e1 --quick", "Thử nhanh E1+E2+E3 trên dữ liệu thật (vài phút) - nên chạy trước"),
    ("e1", "E1: kiểm toán PTB-XL (ước lượng 4-6 giờ)"),
    ("e0", "Chạy lại cổng E0 (kiểm tra prior của E1, vài phút)"),
    ("e2", "E2: sweep cấy shortcut baseline (5 seed)"),
    ("e2 --kind all", "E2 đủ 3 loại shortcut: hf -> gain -> baseline (khoảng 11 giờ, chạy qua đêm)"),
    ("probe", "E2b: kiểm tra bất biến biên độ trên 60 classifier E2 (vài phút)"),
    ("e3", "E3: leave-source-out 4 nguồn x 3 seed (khoảng 1 ngày, chạy qua đêm)"),
    ("e3b", "E3b: shortcut thật theo loại máy CS-12 vs CS100, 5 seed (khoảng 45 phút, dùng lại prior E1)"),
    ("d2", "Bộ dữ liệu thứ hai (Georgia + Chapman-Shaoxing): prior + E2 + E3b (~1 ngày)"),
    ("more", "BỔ SUNG CHO BÀI: E3b 5 seed -> kiến trúc 2 -> kiểm soát -> prior 2 (khoảng 1 ngày, chạy qua đêm)"),
    ("attr", "Baseline attribution (saliency, IG, SHAP) trên mọi classifier (~1-2 giờ GPU, chạy lại được)"),
    ("pooled", "So sánh gộp 12 cấu hình bằng bootstrap (CPU, khoảng 1 phút)"),
    ("ablation", "Ablation t_start (150, 400) trên 20 classifier E3b, không huấn luyện lại (~1,5 giờ GPU)"),
    ("bandprobe", "Probe lọc dải 0,5-40 Hz + probe biên độ trên mọi classifier (không nhãn, chỉ forward; ~20-40 phút)"),
    ("mitigate", "Lọc 0,5-40 Hz có xoá shortcut máy đo không: đánh giá lúc test + huấn luyện lại 20 classifier (~30-60 phút/bộ dữ liệu)"),
    ("single", "Quyết định ĐẠT/KHÔNG ĐẠT cho một classifier từ ngưỡng của classifier sạch (CPU, vài giây)"),
    ("foundation --quick", "Thử nhanh mô hình nền tảng HuBERT-ECG (tải trọng số ~122 MB; khoảng 10-20 phút)"),
    ("foundation", "Mô hình nền tảng HuBERT-ECG: E3b 20 + hf 12 classifier, kiểm toán + probe (~6-9 giờ GPU, chạy qua đêm)"),
    ("reaudit", "KIỂM TOÁN LẠI sau sửa lỗi Parseval: mọi classifier, không huấn luyện lại, rồi dựng lại báo cáo (~15-20 giờ GPU)"),
    ("all", "Chạy hết: data -> e1 -> e2 -> e3"),
]


def menu() -> list[str] | None:
    print("\nECG counterfactual shortcut audit - chọn bước:")
    for i, (_, desc) in enumerate(MENU, 1):
        print(f"  {i}. {desc}")
    print("  0. Thoát")
    ch = input("Nhập số: ").strip()
    if not ch.isdigit() or not (1 <= int(ch) <= len(MENU)):
        return None
    cmd = MENU[int(ch) - 1][0]
    return ["quick"] if cmd == "e1 --quick" else cmd.split()


def _venv_python() -> Path | None:
    for p in (HERE / ".venv" / "Scripts" / "python.exe", HERE / ".venv" / "bin" / "python"):
        if p.exists():
            return p
    return None


def main(argv=None) -> int:
    # If the project's .venv exists (created by setup / 0_CAI_DAT.bat), always run inside it,
    # so `python run.py` works from any Python without reinstalling torch.
    vp = _venv_python()
    if vp is not None and Path(sys.prefix).resolve() != (HERE / ".venv").resolve():
        return subprocess.call([str(vp), str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
    from_menu = False
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        argv = menu()
        from_menu = True
        if argv is None:
            return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all", "quick"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--root", default=None)
    ap.add_argument("--sources", type=int, nargs="+", default=list(SOURCES))
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--force", action="store_true", help="data: tạo lại npz kể cả khi đã có")
    ap.add_argument("--kind", default="baseline", choices=["baseline", "hf", "gain", "all"],
                    help="e2: loại shortcut cấy (all = baseline + hf + gain, chạy nối tiếp)")
    ap.add_argument("--seeds", type=int, default=5, help="e2: số seed classifier cho mỗi mức rho")
    ap.add_argument("--lso-seeds", type=int, default=3, help="e3: số seed classifier cho mỗi nguồn giữ ra")
    ap.add_argument("--e3b-seeds", type=int, default=5, help="e3b: số seed classifier cho mỗi mức rho")
    ap.add_argument("--fm-kinds", nargs="+", default=["hf"], choices=["hf", "baseline", "gain", "none"],
                    help="foundation: shortcut cấy cho HuBERT-ECG (mặc định hf; gain vô nghĩa vì mô hình bất biến biên độ)")
    ap.add_argument("--cinc-root", default=None, help="d2: thư mục chứa georgia/ và chapman_shaoxing/ (CinC 2021)")
    ap.add_argument("--reaudit-only", nargs="+", default=None,
                    help="reaudit: chỉ chạy các job có tên chứa chuỗi này (vd e1 e3b); không dựng báo cáo")
    ap.add_argument("--dry-run", action="store_true", help="reaudit: chỉ liệt kê việc sẽ làm, không thay đổi gì")
    ap.add_argument("--save-edits", action="store_true",
                    help="reaudit: lưu mọi chỉnh sửa counterfactual (float16, ~10 MB mỗi classifier, ~3 GB tổng)")
    a = ap.parse_args(argv)
    if a.step == "quick":  # quick check of every experiment on the real data
        a.quick, order = True, ["data", "e1", "e2", "probe", "e3"]
    elif a.step == "all":
        order = ["data", "e1", "e2", "probe", "e3"]
    else:
        order = [a.step]
    keep_awake()
    t0 = time.time()
    code = 0
    try:
        for s in order:
            STEPS[s](a)
        print(f"\nXong sau {(time.time() - t0) / 60:.1f} phút.")
    except StepFailed as e:
        print(f"\n[LỖI] {e}\nChụp màn hình gửi lại để sửa. Chạy lại lệnh cũ sẽ bỏ qua phần đã xong.")
        code = 1
    except KeyboardInterrupt:
        print("\n[Đã dừng] Chạy lại lệnh cũ để tiếp tục.")
        code = 130
    if from_menu:
        input("\nNhấn Enter để đóng...")
    return code


if __name__ == "__main__":
    sys.exit(main())
