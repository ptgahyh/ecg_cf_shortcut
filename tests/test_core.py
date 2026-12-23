import numpy as np
import pytest
import torch

from ecgcf.audit import decompose, metrics
from ecgcf.data.synthetic import synth_ecg
from ecgcf.diffusion.constraints import PhysConstraint, bandpass
from ecgcf.diffusion.gaussian import Diffusion
from ecgcf.models.resnet1d import ResNet1D
from ecgcf.models.unet1d import UNet1D
from ecgcf.shortcuts.plant import ShortcutSpec, plant


@pytest.mark.parametrize("C,L", [(12, 1000), (2, 500), (3, 333)])
def test_unet_shapes(C, L):
    m = UNet1D(C, base=8, mults=(1, 2, 4), n_res=1, attn_levels=(2,))
    x = torch.randn(2, C, L)
    assert m(x, torch.tensor([3, 40])).shape == x.shape


def test_resnet_embed_and_forward():
    m = ResNet1D(12, 5, base=8, blocks=(1, 1, 1, 1))
    x = torch.randn(2, 12, 1000)
    assert m(x).shape == (2, 5) and m.embed(x).shape == (2, m.feat_dim)


def test_ddim_invert_denoise_is_exact_with_oracle_eps():
    """With the exact eps for a point-mass prior, invert+denoise must reproduce x."""
    diff = Diffusion(1000)
    x_star = torch.randn(4, 2, 64)

    def oracle(x, t):
        a = diff.ac(t).view(-1, 1, 1)
        return (x - a.sqrt() * x_star) / (1 - a).sqrt()

    xT = diff.invert(oracle, x_star, 300, 15)
    x = xT
    seq = diff.timesteps(300, 15)
    for i, t in enumerate(seq):
        tp = seq[i + 1] if i + 1 < len(seq) else -1
        eps = oracle(x, torch.full((4,), t))
        x = diff.ddim_step(x, eps, t, tp)
    assert torch.allclose(x, x_star, atol=1e-4)


def test_constraint_is_idempotent_band_limited_and_gain_locked():
    fs = 100.0
    x = torch.randn(3, 2, 500)
    c = PhysConstraint(fs, 0.5, 40.0, True)
    c.prepare(x)
    z = torch.randn(3, 2, 500)
    p = c.project(z)
    assert torch.allclose(c.project(p), p, atol=1e-4)
    assert torch.allclose(bandpass(p, fs, 0.5, 40.0), p, atol=1e-4)
    inner = (p * c.x_bp).sum((1, 2))
    assert inner.abs().max() < 1e-3
    # a pure rescaling of x is removed
    assert c.project(0.3 * x).pow(2).sum() < 0.3 ** 2 * x.pow(2).sum() * 0.2


def test_plant_modes_correlate_as_specified():
    X, y = synth_ecg(400, n_leads=2, length=250, seed=1)
    spec = ShortcutSpec("dc", 0.5, 0.9, target=1)
    a = y[:, 1] > 0
    for mode, expect in [("aligned", 1.0), ("conflict", 0.0), ("none", None)]:
        _, present = plant(X, y, spec, 100, mode, 0)
        if expect is None:
            assert not present.any()
        else:
            assert np.mean(present == a) == expect
    _, p_tr = plant(X, y, spec, 100, "train", 0)
    assert 0.8 < np.mean(p_tr == a) < 0.98
    _, p_ne = plant(X, y, spec, 100, "neutral", 0)
    assert abs(np.mean(p_ne[a]) - np.mean(p_ne[~a])) < 0.2


@pytest.mark.parametrize("kind", ["baseline", "hf", "gain", "spike", "dc"])
def test_planted_attribution_picks_its_own_subspace(kind):
    fs = 100
    X, y = synth_ecg(30, n_leads=2, length=500, seed=2)
    y1 = np.ones((30, 4), dtype=np.uint8)
    spec = ShortcutSpec(kind, 0.5 if kind != "gain" else 0.3, 1.0, 1)
    Xp, _ = plant(X, y1, spec, fs, "aligned", 0)
    delta = Xp - X
    share = decompose.planted_attribution(delta, X, kind, fs).mean()
    noise = np.random.default_rng(0).standard_normal(X.shape).astype("float32")
    null = decompose.planted_attribution(noise, X, kind, fs).mean()
    assert share > 0.5 and share > 5 * null


def test_budget_curve_monotone_and_auc_bounds():
    fl = np.array([1, 1, 0, 1], dtype=bool)
    rel = np.array([0.1, 0.5, 2.0, 0.9])
    b = np.linspace(0, 1, 11)
    c = metrics.budget_curve(fl, rel, b)
    assert np.all(np.diff(c) >= 0) and c[-1] == 0.75
    assert 0 <= metrics.curve_auc(c, b) <= 1


def test_pgd_flip_flips_a_linear_classifier_and_respects_constraint():
    from ecgcf.audit.baselines import pgd_flip

    torch.manual_seed(0)

    class Lin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(1, 2, 200))

        def forward(self, x):
            return (x * self.w).sum((1, 2)).unsqueeze(1)

    clf = Lin()
    x = torch.randn(8, 2, 200)
    xc, done, rel = pgd_flip(clf, x, 0, steps=80, max_rel=3.0)
    assert done.float().mean() > 0.9
    con = PhysConstraint(100.0, 0.5, 40.0, True)
    con.prepare(x)
    xc2, done2, _ = pgd_flip(clf, x, 0, steps=80, max_rel=3.0, constraint=con)
    d = xc2 - x
    assert torch.allclose(bandpass(d, 100.0, 0.5, 40.0), d, atol=1e-3)


def test_leave_source_out_split_is_disjoint(tmp_path):
    from ecgcf.data.synthetic import make_synthetic_dataset
    from ecgcf.pipeline import prepare_splits

    path = tmp_path / "s.npz"
    make_synthetic_dataset(path, n=300, n_leads=2, length=250)
    cfg = {"seed": 0, "data": {"path": str(path), "train_folds": [1, 2, 3, 4, 5, 6, 7, 8],
                               "val_folds": [9], "test_folds": [10], "holdout_source": 1},
           "shortcut": {"enabled": False}}
    S = prepare_splits(cfg)
    D = S["D"]
    for k in ("train", "val", "test"):
        assert not np.any(D["source"][S["idx"][k]] == 1)
    assert len(S["X"]["test_holdout"]) == int((D["source"] == 1).sum())


def test_unconditional_sampler_recovers_point_mass_with_oracle():
    diff = Diffusion(1000)
    x_star = torch.randn(1, 2, 64).expand(4, -1, -1).contiguous()

    def oracle(x, t):
        a = diff.ac(t).view(-1, 1, 1)
        return (x - a.sqrt() * x_star) / (1 - a).sqrt()

    out = diff.sample(oracle, (4, 2, 64), n_steps=20)
    assert torch.allclose(out, x_star, atol=1e-3)


def test_ptbxl_device_family():
    import pandas as pd
    from ecgcf.data.ptbxl import device_family

    raw = pd.Series(["CS-12   E", "CS-12", "AT-6 C 5.5", "AT-6     6", "AT-60    3", "CS100    3", None])
    assert device_family(raw).tolist() == ["CS-12", "CS-12", "AT-6", "AT-6", "AT-60", "CS100", "unknown"]


def test_sweep_stats_primary_metrics_and_g1():
    from ecgcf.audit import sweep_stats

    rows = []
    for i, rho in enumerate([0.5, 0.5, 0.7, 0.7, 0.9, 0.9, 1.0, 1.0]):
        gap = (rho - 0.5) * 2 + 0.01 * i
        rows.append({"rho": rho, "reliance_gap": gap, "constraint_cost": 0.0, "constraint_cost_pgd": 0.0,
                     "free_ser": 0.04 + gap, "pgd_free_ser": 0.13 + 0.1 * gap,
                     "free_planted_share": gap, "pgd_free_planted_share": 0.5 * gap,
                     "free_curve_auc": 1 - gap, "pgd_free_curve_auc": 1 - gap,
                     "free_median_rel_l2": gap, "pgd_free_median_rel_l2": gap})
    s = sweep_stats.summarize(rows, n_boot=200)
    assert s["metrics"]["free:ser"]["spearman"] > 0.99
    assert s["metrics"]["free:ser"]["auroc_rho>=0.9_vs_lowest"] == 1.0
    assert "g1_spearman_diff_ser" in s
    assert sweep_stats._auroc([1, 2], [0, 0]) == 1.0 and sweep_stats._auroc([0], [0]) == 0.5


def test_invariance_battery():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("probe", Path(__file__).resolve().parents[1] / "scripts" / "invariance_probe.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    X = np.random.default_rng(0).standard_normal((6, 12, 1000)).astype(np.float32)
    b = m.make_battery(X, 100)
    assert set(b) == set(m.PROBES)
    T = {k: [m.apply(X, tr) for tr in v] for k, v in b.items()}
    assert np.allclose(T["gain"][0], 2 * X) and np.allclose(T["gain"][1], 0.5 * X)
    assert np.array_equal(m.apply(X, b["hf"][0], 2, 4), T["hf"][0][2:4])   # batch == slice of whole
    f = np.fft.rfftfreq(1000, 0.01)
    P = (np.abs(np.fft.rfft(T["hf"][0] - X, axis=-1)) ** 2).sum((0, 1))
    assert P[f < 41.9].sum() / P.sum() < 1e-6          # hf probe lies outside the ECG band
    P = (np.abs(np.fft.rfft(T["control"][0] - X, axis=-1)) ** 2).sum((0, 1))
    assert P[(f >= 0.5) & (f <= 40)].sum() / P.sum() > 0.999   # control lies inside it
    for k in ("hf", "control"):                               # same energy: 0.05 mV RMS
        assert abs(np.sqrt(((T[k][0] - X) ** 2).mean()) - 0.05) < 2e-3


def test_memmap_loader_and_fit(tmp_path):
    from ecgcf.data.io import load_dataset, save_dataset
    from ecgcf.utils import Normalizer
    X = (np.random.default_rng(1).standard_normal((50, 3, 40)) * 0.3).astype(np.float16)
    p = tmp_path / "d.npz"
    save_dataset(p, X=X, y=np.zeros((50, 2), np.uint8), fold=np.arange(50) % 10 + 1, fs=np.int64(100))
    D = load_dataset(p)
    assert isinstance(D["X"], np.memmap) and np.array_equal(D["X"][[3, 7]], X[[3, 7]])
    assert abs(Normalizer.fit(D["X"][:40], chunk=7).scale - (float(np.std(X[:40].astype(np.float32))) + 1e-8)) < 1e-6
    assert np.array_equal(load_dataset(p, mmap=False)["X"], X)


def test_second_architecture_roundtrip(tmp_path):
    import torch
    from ecgcf import pipeline
    m = pipeline.build_classifier({"arch": "inception1d"}, 12, 5)
    p = tmp_path / "c.pt"
    torch.save({"state": m.state_dict(), "norm": {"scale": 0.2}, "in_ch": 12, "n_classes": 5,
                "arch": {"name": "inception1d", "base": None, "blocks": None, "dropout": 0.2}, "classes": list("abcde")}, p)
    m2, norm, _ = pipeline.load_classifier(p, "cpu")
    x = torch.randn(2, 12, 1000)
    assert type(m2).__name__ == "Inception1D" and torch.allclose(m.eval()(x), m2(x), atol=1e-6)


def test_confound_equal_classes():
    from ecgcf import confound
    rng = np.random.default_rng(0)
    cells = {("A", 0): np.arange(0, 500), ("A", 1): np.arange(500, 540),
             ("B", 0): np.arange(600, 900), ("B", 1): np.arange(900, 1000)}
    al, co = confound.balanced(cells, rng, equal_classes=True)
    assert len(al) == len(co) == 80          # 40 positives + 40 negatives each
    al2, _ = confound.balanced(cells, rng)
    assert len(al2) == 40 + 300


def test_attribution_baseline_linear_model():
    from pathlib import Path
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("attr", Path(__file__).resolve().parents[1] / "scripts" / "attribution_baseline.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    torch.manual_seed(0)
    lin = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2 * 50, 3))
    for p in lin.parameters():
        p.requires_grad_(False)
    x = torch.randn(4, 2, 50)
    A, compl = m.attribution_maps(lin, x, 1, steps=8, n_bg=8, chunk=3, bg_pool=x, gen=torch.Generator().manual_seed(0))
    w = lin[1].weight[1].reshape(2, 50)
    assert torch.allclose(A["saliency"], w.expand_as(x), atol=1e-6)
    assert torch.allclose(A["ig"], x * w, atol=1e-5)          # IG of a linear model = x * w exactly
    assert float(compl.max()) < 1e-3                           # completeness
    # read-outs: an attribution map that is pure high-frequency noise has planted share ~1 for 'hf'
    t = np.arange(1000) / 100.0
    xx = np.random.default_rng(0).standard_normal((3, 2, 1000)).astype(np.float32)
    hf = np.broadcast_to(np.sin(2 * np.pi * 45 * t), (3, 2, 1000)).astype(np.float32)
    r = m.readouts(xx, hf, 100, "hf")
    assert r["planted_share"] > 0.99 and r["ser"] > 0.99


def test_delta_summary_matches_edit_summary_and_keeps_small_edits():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 2, 1000)).astype(np.float32)
    d = 1e-3 * rng.standard_normal((3, 2, 1000)).astype(np.float32)
    a, b = decompose.edit_summary(x, x + d, 100), decompose.delta_summary(x, d, 100)
    for k in ("ser", "low", "phys", "high", "gain", "beat_locked"):
        assert np.allclose(a[k], b[k], atol=1e-4), k
    # an edit near the float32 resolution of x (~1e-7 for |x| ~ 1) is still read out exactly
    tiny = 1e-6 * np.broadcast_to(np.sin(2 * np.pi * 45 * np.arange(1000) / 100.0), x.shape).astype(np.float32)
    assert decompose.delta_summary(x, tiny, 100)["high"].min() > 0.99


def test_pooled_bootstrap_spearman_and_ci():
    from pathlib import Path
    import importlib.util
    from scipy.stats import spearmanr
    spec = importlib.util.spec_from_file_location("pb", Path(__file__).resolve().parents[1] / "scripts" / "pooled_bootstrap.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 4, 30).astype(float), rng.standard_normal(30)
    assert abs(m.spearman(a, b) - spearmanr(a, b).correlation) < 1e-12
    assert np.isnan(m.spearman(np.ones(5), np.arange(5.0)))
    # two configurations where 'diffusion' tracks the gap exactly and every other method is noise
    rho = np.repeat([0.5, 0.7, 0.9, 1.0], 5)
    configs = []
    for _ in range(2):
        gap = rho + 0.01 * rng.standard_normal(len(rho))
        v = {k: rng.standard_normal(len(rho)) for k in m.METHODS}
        v["diffusion"] = gap.copy()
        configs.append({"setting": "s", "kind": "k", "n": len(rho), "rho": rho, "gap": gap, "v": v})
    r = m.pooled(configs, n_boot=200, seed=0, stratified=True)
    assert np.allclose(r["point"]["diffusion"], 1.0)
    for k in ("PGD", "saliency", "IG", "SHAP"):
        assert r["diffs"][k]["ci95"][0] > 0


def test_mean_ci_contains_mean_and_is_reproducible():
    from ecgcf.audit.sweep_stats import mean_ci
    d = np.r_[np.zeros(10), -np.ones(10)]
    lo, hi = mean_ci(d)
    assert lo < d.mean() < hi and mean_ci(d) == [lo, hi]
    se = d.std() / np.sqrt(len(d))
    assert abs((hi - lo) / 2 - 1.96 * se) < 0.03
    assert mean_ci(np.full(5, 0.3)) == pytest.approx([0.3, 0.3])


def test_band_limit_and_band_probe_on_a_linear_model():
    from pathlib import Path
    import importlib.util
    from ecgcf.pipeline import band_limit
    fs, L = 100, 1000
    t = np.arange(L) / fs
    slow, mid, fast = np.sin(2 * np.pi * 0.2 * t), np.sin(2 * np.pi * 5 * t), np.sin(2 * np.pi * 45 * t)
    X = np.stack([slow + mid + fast, mid])[:, None, :].astype(np.float32)          # (2, 1, L)
    assert np.allclose(band_limit(X, fs, 0.5, 40.0)[0, 0], mid, atol=1e-4)
    assert np.allclose(band_limit(X, fs, 0.5, None)[0, 0], mid + fast, atol=1e-4)
    assert np.allclose(band_limit(X, fs, None, 40.0)[0, 0], slow + mid, atol=1e-4)
    spec = importlib.util.spec_from_file_location("band_probe", Path(__file__).resolve().parents[1] / "scripts" / "band_probe.py")
    bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)

    class Lin(torch.nn.Module):                      # logit = <w, x>: reads only the given template
        def __init__(self, w):
            super().__init__(); self.w = torch.tensor(w, dtype=torch.float32)

        def forward(self, x):
            return (x[:, 0, :] * self.w).sum(-1, keepdim=True)
    T = bp.transforms(X, fs)
    r_slow = bp.probe(Lin(slow / L), 1.0, X, T, 0, torch.device("cpu"))
    r_mid = bp.probe(Lin(mid / L), 1.0, X, T, 0, torch.device("cpu"))
    assert r_slow["br"] > 0.2 and r_slow["br_low"] > 0.2 and r_slow["br_high"] < 1e-3   # reliance below the band is seen
    assert r_mid["br"] < 1e-3 and r_mid["gain"] > 0.2                                    # in-band reliance: only the gain probe moves
    assert r_slow["br_signed"] < 0                                                       # removing the slow content lowers the logit


def test_hubert_ecg_wrapper(tmp_path):
    """Foundation-model arm: shapes, input gradients, global-gain invariance, checkpoint round trip (random init,
    no download)."""
    import pytest
    pytest.importorskip("transformers")
    import torch
    from ecgcf import pipeline
    torch.manual_seed(0)
    m = pipeline.build_classifier({"arch": "hubert_ecg", "dropout": 0.1}, 12, 3).eval()
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        z = m(x)
        assert z.shape == (2, 3)
        assert torch.allclose(m(2 * x), z, atol=1e-4)          # per-channel GroupNorm after a bias-free conv
    xg = x.clone().requires_grad_(True)
    m(xg)[:, 1].sum().backward()
    assert xg.grad.abs().sum() > 0
    p = tmp_path / "clf.pt"
    torch.save({"state": m.state_dict(), "norm": {"scale": 1.0}, "in_ch": 12, "n_classes": 3,
                "arch": {"name": "hubert_ecg", "base": None, "blocks": None, "dropout": 0.1}}, p)
    clf, _, _ = pipeline.load_classifier(p, "cpu")
    with torch.no_grad():
        assert torch.allclose(clf(x), z, atol=1e-5)


def test_band_energy_split_obeys_parseval():
    """Shares must be true energy fractions: a pure DC edit and a pure in-band sinusoid of equal energy split 50/50."""
    fs, L = 100.0, 1000
    t = np.arange(L) / fs
    dc = np.ones((1, 1, L))
    sine = np.sqrt(2.0) * np.sin(2 * np.pi * 10.0 * t)[None, None]  # same energy as dc
    b = decompose.band_energy_split(dc + sine, fs)
    assert abs(b["low"][0] - 0.5) < 1e-6 and abs(b["phys"][0] - 0.5) < 1e-6
    rng = np.random.default_rng(0)
    d = rng.normal(size=(4, 12, L))
    b = decompose.band_energy_split(d, fs)
    assert np.allclose(b["low"] + b["phys"] + b["high"], 1.0)
