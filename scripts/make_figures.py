"""Faz 5: görsel karşılaştırma, istatistik ve hata analizi (yalnızca hazır tahmin/metrik dosyalarını okur).

Üretir (results/figures/, 300 dpi, Türkçe etiketler):
  qualitative_grid.png, dice_boxplot.png, dice_vs_tumor_size.png, speed_accuracy.png,
  yolo_versions.png, unet_encoders.png, error_examples.png
ve results/stats.csv, results/dice_by_tumor_size.csv, results/error_analysis.md

Kullanım:  python scripts/make_figures.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from common.data import read_image, read_mask  # noqa: E402
from common.evaluate import read_pred  # noqa: E402
from common.figstyle import (MODEL_COLORS, MODEL_MARKERS, TEXT, TEXT2, apply_style,  # noqa: E402
                             short_name)
from common.viz import overlay  # noqa: E402
from scripts.pipeline import ORDER_TABLE, display  # noqa: E402

RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
PRED = ROOT / "predictions"
DPI = 300
MAIN = {"yolo": "yolo11s_seg", "unet": "unet_effb0"}
YOLOS = ["yolov8s_seg", "yolo11s_seg", "yolo26s_seg"]
UNETS = ["unet_effb0", "unet_resnet50"]
# Tümör alanı aralıkları (piksel, 256×256 kesitte): küçük < 500 ≤ orta < 2000 ≤ büyük
SIZE_BINS = [0, 500, 2000, np.inf]
SIZE_LABELS = ["Küçük\n(<500 px)", "Orta\n(500–1999 px)", "Büyük\n(≥2000 px)"]


# ----------------------------------------------------------------------------- veri
def load_per_slice() -> pd.DataFrame:
    frames = []
    for mid in ORDER_TABLE:
        d = pd.read_csv(RESULTS / "per_slice" / f"{mid}.csv")
        d["model_id"] = mid
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_per_patient() -> pd.DataFrame:
    frames = []
    for mid in ORDER_TABLE:
        d = pd.read_csv(RESULTS / "per_patient" / f"{mid}.csv")
        d["model_id"] = mid
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


INDEX = pd.read_csv(ROOT / "data" / "index.csv").set_index("slice_id")


def load_slice(sid: str) -> tuple[np.ndarray, np.ndarray, dict]:
    r = INDEX.loc[sid]
    img = read_image(ROOT / r["image_path"])
    gt = read_mask(ROOT / r["mask_path"])
    preds = {m: read_pred(PRED / m / f"{sid}.png") for m in ORDER_TABLE}
    return img, gt, preds


def wide(ps: pd.DataFrame, col: str, tumor_only: bool = True) -> pd.DataFrame:
    d = ps[ps["has_tumor"] == 1] if tumor_only else ps
    return d.pivot(index="slice_id", columns="model_id", values=col)[ORDER_TABLE]


# ----------------------------------------------------------------------------- 1. nitel ızgara
def pick_qualitative(ps: pd.DataFrame) -> list[tuple[str, str]]:
    """unet_effb0 Dice'ına göre iyi/orta/kötü ikişer (farklı hastalardan) + en az bir küçük tümör."""
    t = ps[(ps["model_id"] == "unet_effb0") & (ps["has_tumor"] == 1)].copy()
    t = t.sort_values(["dice", "gt_pixels"], ascending=[False, False])
    chosen: list[tuple[str, str]] = []
    used_pat: set[str] = set()

    def take(df: pd.DataFrame, label: str, k: int = 2) -> None:
        for _, r in df.iterrows():
            if len([c for c in chosen if c[1].startswith(label)]) >= k:
                break
            if r["patient_id"] in used_pat or r["slice_id"] in [c[0] for c in chosen]:
                continue
            chosen.append((r["slice_id"], label))
            used_pat.add(r["patient_id"])

    # iyi: en yüksek Dice
    take(t, "İyi")
    # orta: medyana en yakın
    med = t["dice"].median()
    take(t.iloc[(t["dice"] - med).abs().argsort()], "Orta")
    # kötü: en düşük Dice; eşitlikte (Dice=0) daha büyük kaçırılan tümör önce
    take(t.sort_values(["dice", "gt_pixels"], ascending=[True, False]), "Kötü")
    small_ids = set(t.loc[t["gt_pixels"] < SIZE_BINS[1], "slice_id"])
    if not any(c[0] in small_ids for c in chosen):
        # bir "orta" örneğini medyana en yakın küçük tümörlü kesitle değiştir
        s = t[t["slice_id"].isin(small_ids) & ~t["patient_id"].isin(used_pat)]
        s = s.iloc[(s["dice"] - med).abs().argsort()]
        i = max(i for i, c in enumerate(chosen) if c[1] == "Orta")
        chosen[i] = (s.iloc[0]["slice_id"], "Orta")
    order = {"İyi": 0, "Orta": 1, "Kötü": 2}
    return sorted(chosen, key=lambda c: order[c[1]])


def qualitative_grid(ps: pd.DataFrame) -> list[dict]:
    picks = pick_qualitative(ps)
    dice = ps.pivot(index="slice_id", columns="model_id", values="dice")
    cols = ["FLAIR", "GT"] + ORDER_TABLE
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.0 * len(cols), 2.15 * len(picks)), squeeze=False)
    info = []
    for i, (sid, label) in enumerate(picks):
        img, gt, preds = load_slice(sid)
        area = int(gt.sum())
        for j, c in enumerate(cols):
            ax = axes[i, j]
            if c == "FLAIR":
                overlay(ax, img)
            elif c == "GT":
                overlay(ax, img, gt=gt)
            else:
                overlay(ax, img, gt=gt, pred=preds[c])
                ax.text(4, 250, f"Dice {dice.loc[sid, c]:.2f}", color="yellow", fontsize=7.5, va="bottom",
                        fontweight="bold")
            if i == 0:
                ax.set_title("FLAIR" if c == "FLAIR" else ("Uzman maskesi (GT)" if c == "GT" else short_name(c)),
                             fontsize=8.5)
            if j == 0:
                small = " · küçük tümör" if area < SIZE_BINS[1] else ""
                ax.set_ylabel(f"{label}{small}\n{sid}\nalan {area} px", fontsize=6.5)
        info.append({"slice_id": sid, "group": label, "gt_pixels": area,
                     **{f"dice_{m}": round(float(dice.loc[sid, m]), 4) for m in ORDER_TABLE}})
    fig.suptitle("Test kesitlerinde nitel karşılaştırma (yeşil: uzman maskesi konturu, kırmızı: model tahmini)\n"
                 "Satırlar U-Net+EfficientNet-B0 Dice'ına göre seçildi: iyi / orta / kötü ikişer", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "qualitative_grid.png", dpi=DPI)
    plt.close(fig)
    return info


# ----------------------------------------------------------------------------- 2. kutu grafikleri
def _box(ax, data: list[np.ndarray], mids: list[str], jitter_pts: bool) -> None:
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=not jitter_pts,
                    medianprops=dict(color=TEXT, lw=1.6), whiskerprops=dict(color=TEXT2),
                    capprops=dict(color=TEXT2), flierprops=dict(marker=".", ms=3, mfc=TEXT2, mec="none"))
    for patch, m in zip(bp["boxes"], mids):
        patch.set_facecolor(MODEL_COLORS[m])
        patch.set_alpha(0.35)
        patch.set_edgecolor(MODEL_COLORS[m])
    rng = np.random.default_rng(42)
    for k, (vals, m) in enumerate(zip(data, mids), start=1):
        if jitter_pts:
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(vals)), vals, s=14, color=MODEL_COLORS[m],
                       edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter([k], [np.mean(vals)], marker="D", s=30, color="white", edgecolor=TEXT, zorder=4)
    ax.set_xticks(range(1, len(mids) + 1), [short_name(m) for m in mids], rotation=20)


def dice_boxplot(ps: pd.DataFrame, pp: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    w = wide(ps, "dice")
    _box(a1, [w[m].values for m in ORDER_TABLE], ORDER_TABLE, jitter_pts=False)
    a1.set(title=f"Kesit Dice (tümörlü test kesitleri, n = {len(w)})", ylabel="Dice", ylim=(-0.03, 1.03))
    pw = pp.pivot(index="patient_id", columns="model_id", values="dice_3d")[ORDER_TABLE]
    _box(a2, [pw[m].values for m in ORDER_TABLE], ORDER_TABLE, jitter_pts=True)
    a2.set(title=f"Hasta bazlı 3B Dice (n = {len(pw)} hasta)", ylabel="3B Dice", ylim=(0.0, 1.0))
    worst = pw["unet_resnet50"].idxmin()
    k = ORDER_TABLE.index("unet_resnet50") + 1
    a2.annotate(f"{worst}\n(3B Dice {pw.loc[worst, 'unet_resnet50']:.2f})", xy=(k, pw.loc[worst, "unet_resnet50"]),
                xytext=(k - 1.6, 0.12), fontsize=7, color=TEXT2,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    fig.text(0.5, -0.01, "Kutu: çeyrekler arası aralık, çizgi: medyan, beyaz elmas: ortalama. "
             "Sol grafikteki Dice = 0 yığılması tahmini boş kalan tümörlü kesitlerdir.",
             ha="center", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGS / "dice_boxplot.png", dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- 3. tümör boyutu
def dice_vs_size(ps: pd.DataFrame) -> pd.DataFrame:
    t = ps[ps["has_tumor"] == 1].copy()
    t["size_bin"] = pd.cut(t["gt_pixels"], SIZE_BINS, right=False, labels=["small", "medium", "large"])
    g = t.groupby(["model_id", "size_bin"], observed=True)
    tab = g.agg(n=("dice", "size"), dice_mean=("dice", "mean"), dice_std=("dice", "std"),
                dice_median=("dice", "median"), n_pred_empty=("pred_empty", "sum")).reset_index()
    tab["dice_sem"] = tab["dice_std"] / np.sqrt(tab["n"])
    tab.round(4).to_csv(RESULTS / "dice_by_tumor_size.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bins = ["small", "medium", "large"]
    width = 0.15
    for k, m in enumerate(ORDER_TABLE):
        d = tab[tab["model_id"] == m].set_index("size_bin").loc[bins]
        x = np.arange(3) + (k - 2) * (width + 0.012)
        ax.bar(x, d["dice_mean"], width=width, color=MODEL_COLORS[m], label=short_name(m),
               yerr=d["dice_sem"], error_kw=dict(ecolor=TEXT2, lw=0.8, capsize=2))
        for xi, v in zip(x, d["dice_mean"]):
            ax.text(xi, 0.012, f"{v:.2f}", rotation=90, ha="center", va="bottom", fontsize=6.5, color="white",
                    fontweight="bold")
    ns = tab[tab["model_id"] == ORDER_TABLE[0]].set_index("size_bin").loc[bins, "n"].tolist()
    ax.set_xticks(range(3), [f"{lab}\nn = {n} kesit" for lab, n in zip(SIZE_LABELS, ns)])
    ax.set(ylabel="Ortalama Dice (± standart hata)", ylim=(0, 1),
           title="Tümör alanına göre ortalama kesit Dice'ı (tümörlü test kesitleri)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=1, loc="upper left", fontsize=8)
    fig.text(0.5, -0.01, "Alan: uzman maskesindeki tümör pikseli sayısı (256×256 = 65 536 piksel; 500 px ≈ %0.8, "
             "2000 px ≈ %3.1 kesit alanı).", ha="center", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGS / "dice_vs_tumor_size.png", dpi=DPI)
    plt.close(fig)
    return tab


# ----------------------------------------------------------------------------- 4. hız-doğruluk
def speed_accuracy() -> None:
    ms = pd.read_csv(RESULTS / "metrics_summary.csv").set_index("model_id")
    ef = pd.read_csv(RESULTS / "efficiency.csv").set_index("model_id")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    offsets = {"yolov8s_seg": (8, -14), "yolo11s_seg": (8, -4), "yolo26s_seg": (8, 4),
               "unet_effb0": (8, 6), "unet_resnet50": (-24, -34)}
    for m in ORDER_TABLE:
        x, y, p = ef.loc[m, "ms_per_image_mean"], ms.loc[m, "dice_mean"], ef.loc[m, "params_M"]
        ax.scatter(x, y, s=p * 22, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], alpha=0.85,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{short_name(m)}\n{p:.1f} M param", (x, y), xytext=offsets[m], textcoords="offset points",
                    fontsize=7.5, color=TEXT, va="center")
    ax.set(xlabel="Çıkarım süresi (ms/görüntü, batch=1, RTX 4050 Laptop, FP32)",
           ylabel="Dice (tümörlü kesitler, ortalama)",
           title="Hız – doğruluk dengesi (nokta alanı ∝ parametre sayısı)")
    ax.set_xlim(6.8, 10.4)
    ax.set_ylim(0.735, 0.795)
    fig.text(0.5, -0.02, "Daire: YOLO ailesi, kare: U-Net ailesi. Süre: girdi görüntüsü → ikili maske "
             "(ön/son işleme dahil), 681 test kesiti ortalaması.", ha="center", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGS / "speed_accuracy.png", dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- 5. aile içi karşılaştırma
def family_figure(mids: list[str], title: str, out: str, ps: pd.DataFrame, pp: pd.DataFrame) -> None:
    ms = pd.read_csv(RESULTS / "metrics_summary.csv").set_index("model_id")
    ef = pd.read_csv(RESULTS / "efficiency.csv").set_index("model_id")
    metrics = [("dice", "Dice"), ("iou", "IoU"), ("precision", "Precision"), ("recall", "Recall"),
               ("patient_dice3d", "Hasta 3B Dice")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    width = 0.8 / len(mids)
    for k, m in enumerate(mids):
        x = np.arange(len(metrics)) + (k - (len(mids) - 1) / 2) * width
        vals = [ms.loc[m, f"{c}_mean"] for c, _ in metrics]
        lab = (f"{short_name(m)} — {ef.loc[m, 'params_M']:.1f} M param, {ef.loc[m, 'gflops']:.1f} GFLOPs, "
               f"{ef.loc[m, 'ms_per_image_mean']:.1f} ms")
        a1.bar(x, vals, width=width * 0.92, color=MODEL_COLORS[m], label=lab)
        for xi, v in zip(x, vals):
            a1.text(xi, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color=TEXT, rotation=90)
    a1.set_xticks(range(len(metrics)), [n for _, n in metrics])
    a1.set(ylim=(0, 1.32), yticks=np.arange(0, 1.01, 0.2), ylabel="Ortalama (tümörlü test kesitleri / hastalar)", title="Test metrikleri")
    a1.grid(axis="x", visible=False)
    a1.legend(fontsize=7, loc="upper left")
    # hasta bazlı eşleştirilmiş çizgiler
    pw = pp.pivot(index="patient_id", columns="model_id", values="dice_3d")[mids]
    xs = np.arange(len(mids))
    for _, row in pw.iterrows():
        a2.plot(xs, row.values, color="#9a9a9a", lw=0.8, alpha=0.7, zorder=1)
    for k, m in enumerate(mids):
        a2.scatter(np.full(len(pw), k), pw[m], s=16, color=MODEL_COLORS[m], edgecolor="white", linewidth=0.6,
                   zorder=3)
        a2.scatter([k], [pw[m].median()], marker="_", s=600, color=TEXT, zorder=4)
    a2.set_xticks(xs, [short_name(m) for m in mids])
    a2.set(ylabel="3B Dice", title=f"Hasta bazlı 3B Dice (n = {len(pw)}; çizgi = aynı hasta, — medyan)",
           xlim=(-0.4, len(mids) - 0.6))
    a2.title.set_fontsize(8.5)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / out, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- 6. istatistik
def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def stats(ps: pd.DataFrame, pp: pd.DataFrame) -> pd.DataFrame:
    comps = [("yolo11s_seg", "unet_effb0", "ana modeller (YOLO vs U-Net)"),
             ("yolov8s_seg", "yolo11s_seg", "YOLO sürüm (Nevin)"),
             ("yolo26s_seg", "yolo11s_seg", "YOLO sürüm (Nevin)"),
             ("unet_resnet50", "unet_effb0", "U-Net kodlayıcı (Yusuf)")]
    rows = []
    for level, df, col, key in [("hasta 3B Dice", pp, "dice_3d", "patient_id"),
                                ("kesit Dice (tümörlü)", ps[ps["has_tumor"] == 1], "dice", "slice_id")]:
        w = df.pivot(index=key, columns="model_id", values=col)
        block = []
        for a, b, grp in comps:
            d = (w[a] - w[b]).dropna()
            nz = int((d != 0).sum())
            res = wilcoxon(w[a], w[b], zero_method="wilcox", alternative="two-sided")
            block.append({
                "level": level, "group": grp, "model_a": a, "model_b": b, "n_pairs": len(d), "n_nonzero_diff": nz,
                "mean_a": w[a].mean(), "mean_b": w[b].mean(), "median_a": w[a].median(), "median_b": w[b].median(),
                "mean_diff_a_minus_b": d.mean(), "median_diff_a_minus_b": d.median(),
                "n_a_better": int((d > 0).sum()), "n_b_better": int((d < 0).sum()),
                "wilcoxon_W": float(res.statistic), "p_value": float(res.pvalue),
            })
        for r, adj in zip(block, holm([r["p_value"] for r in block])):
            r["p_holm"] = adj
            r["significant_0.05_holm"] = adj < 0.05
        rows += block
    out = pd.DataFrame(rows)
    out.round(5).to_csv(RESULTS / "stats.csv", index=False)
    return out


# ----------------------------------------------------------------------------- 7. hata analizi
def classify(r: pd.Series) -> str:
    if r["pred_pixels"] == 0:
        return "yanlış negatif (tahmin boş)"
    if r["recall"] < 0.2:
        return "yanlış negatif (tümörün çoğu kaçırıldı)" if r["precision"] >= 0.2 else "yanlış konum (FN + FP)"
    if r["precision"] < 0.2:
        return "yanlış pozitif (tahmin taşıyor / yanlış bölge)"
    return "sınır hatası (kısmi örtüşme)"


def tumor_edge_flag(ps_model: pd.DataFrame) -> pd.Series:
    """Kesit, hastanın tümörlü kesit aralığının ilk/son 2 kesitinden biri mi (tümörün üst/alt ucu)?"""
    t = ps_model[ps_model["has_tumor"] == 1]
    rng = t.groupby("patient_id")["slice_no"].agg(["min", "max"])
    lo = t["patient_id"].map(rng["min"])
    hi = t["patient_id"].map(rng["max"])
    return ((t["slice_no"] - lo) <= 1) | ((hi - t["slice_no"]) <= 1)


def outlier_patients(pp: pd.DataFrame, ps: pd.DataFrame, low: float = 0.5, others_min: float = 0.7) -> list[str]:
    """Bir modelin 3B Dice < low aldığı, diğer modellerin medyanının ≥ others_min olduğu hastalar (metin satırları)."""
    w = pp.pivot(index="patient_id", columns="model_id", values="dice_3d")
    out = []
    for m in ORDER_TABLE:
        for pid in w.index[w[m] < low]:
            others = w.loc[pid].drop(m)
            if others.median() < others_min:
                continue
            t = ps[(ps.model_id == m) & (ps.patient_id == pid) & (ps.has_tumor == 1)]
            mm = pp[pp.model_id == m]["dice_3d"]
            out.append(f"- **{display(m)}, {pid}:** 3B Dice {w.loc[pid, m]:.2f}; tahmini boş tümörlü kesit "
                       f"{int(t['pred_empty'].sum())}/{len(t)}. Aynı hastada diğer modeller "
                       f"{others.min():.2f}–{others.max():.2f}. Modelin hasta ortalaması {mm.mean():.3f} "
                       f"(medyan {mm.median():.3f}); bu tek hasta ortalamayı aşağı çekiyor.")
    return out


def error_analysis(ps: pd.DataFrame, pp: pd.DataFrame, qual: list[dict], size_tab: pd.DataFrame,
                   st: pd.DataFrame) -> None:
    L = ["# Hata analizi — ana modeller (YOLO11s-seg ve U-Net+EfficientNet-B0)", "",
         f"Üretim: {time.strftime('%Y-%m-%d %H:%M')} (`scripts/make_figures.py`). Test kümesi: 17 hasta, "
         "681 kesit (240 tümörlü). Görsel: `results/figures/error_examples.png`.", "",
         "**Hata türü tanımları** (tümörlü kesitler): *yanlış negatif* = tahmin boş ya da recall < 0.2 "
         "(precision ≥ 0.2); *yanlış pozitif* = precision < 0.2 (recall ≥ 0.2); *yanlış konum* = ikisi de < 0.2; "
         "*sınır hatası* = tahmin tümörle örtüşüyor ama kontur uyuşmuyor (recall ve precision ≥ 0.2). "
         "Tümörsüz kesitlerdeki yanlış pozitifler ayrıca sayılmıştır.", ""]
    examples: dict = {}
    large_missed: dict = {}
    for m in [MAIN["yolo"], MAIN["unet"]]:
        d = ps[ps["model_id"] == m].copy()
        t = d[d["has_tumor"] == 1].copy()
        t["edge"] = tumor_edge_flag(d)
        t["type"] = t.apply(classify, axis=1)
        worst = t.sort_values(["dice", "gt_pixels"], ascending=[True, False]).head(5)
        L += [f"## {display(m)}", "",
              "### En kötü 5 tümörlü kesit (Dice artan; eşitlikte büyük tümör önce)", "",
              "| # | Kesit | GT alanı (px) | Tahmin alanı (px) | Dice | Precision | Recall | HD95 | Tümörün ucu mu | Tür |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, (_, r) in enumerate(worst.iterrows(), 1):
            hd = "–" if pd.isna(r["hd95"]) else f"{r['hd95']:.1f}"
            L.append(f"| {k} | {r['slice_id']} | {int(r['gt_pixels'])} | {int(r['pred_pixels'])} | {r['dice']:.3f} | "
                     f"{r['precision']:.3f} | {r['recall']:.3f} | {hd} | {'evet' if r['edge'] else 'hayır'} | {r['type']} |")
        bad = t[t["dice"] < 0.5]
        cnt = bad["type"].value_counts()
        L += ["", f"**Dice < 0.5 olan tümörlü kesitler: {len(bad)}/240.** Tür dağılımı: "
              + ", ".join(f"{k}: {v}" for k, v in cnt.items()) + ".", ""]
        fn = t[t["pred_empty"] == 1]
        L.append(f"- Tahmini boş kalan {len(fn)} tümörlü kesit: medyan GT alanı {fn['gt_pixels'].median():.0f} px "
                 f"(tüm tümörlü kesitlerde {t['gt_pixels'].median():.0f} px); {int(fn['edge'].sum())} tanesi "
                 f"(%{100 * fn['edge'].mean():.0f}) tümörün üst/alt uç kesitlerinde (hastanın tümörlü aralığının "
                 f"ilk/son 2 kesiti; bu uç kesitler tüm tümörlü kesitlerin yüzde {100 * t['edge'].mean():.0f}'ini oluşturur).")
        bnd = t[t["type"] == "sınır hatası (kısmi örtüşme)"]
        ok = bnd[bnd["dice"] < 0.5]
        L.append(f"- Sınır hatası türündeki Dice < 0.5 kesitler: {len(ok)}; bunlarda ortalama precision "
                 f"{ok['precision'].mean():.2f}, recall {ok['recall'].mean():.2f}"
                 + (" (model tümörü küçük bölütlüyor)." if ok["recall"].mean() < ok["precision"].mean()
                    else " (model tümörü büyük bölütlüyor)."))
        e = d[d["has_tumor"] == 0]
        fp = e[e["pred_pixels"] > 0].sort_values("pred_pixels", ascending=False)
        L.append(f"- Tümörsüz 441 kesitin {len(fp)}'inde yanlış pozitif (oran {len(fp) / len(e):.4f}); en büyük FP "
                 "alanları: " + ", ".join(f"{r.slice_id} ({int(r.pred_pixels)} px)" for r in fp.head(3).itertuples())
                 + ".")
        sz = size_tab[size_tab["model_id"] == m].set_index("size_bin")
        L.append(f"- Tümör boyutuna göre Dice: küçük {sz.loc['small', 'dice_mean']:.3f} "
                 f"(boş tahmin {int(sz.loc['small', 'n_pred_empty'])}/{int(sz.loc['small', 'n'])}), "
                 f"orta {sz.loc['medium', 'dice_mean']:.3f}, büyük {sz.loc['large', 'dice_mean']:.3f}.")
        big_miss = fn[fn["gt_pixels"] >= 1000]
        L.append(f"- GT alanı ≥ 1000 px olduğu hâlde tahmini tamamen boş kalan kesit: **{len(big_miss)}**"
                 + (" (" + ", ".join(f"{r.slice_id} ({int(r.gt_pixels)} px)" for r in big_miss.itertuples()) + ")"
                    if len(big_miss) else "") + ".")
        part = t[(t["pred_pixels"] > 0)].sort_values("dice").head(3)
        L += ["", "### Kategori başına en kötü örnekler", "",
              "| Kategori | Kesit | GT (px) | Tahmin (px) | Dice | Precision | Recall | HD95 |", "|---|---|---|---|---|---|---|---|"]
        for r in part.itertuples():
            hd = "–" if pd.isna(r.hd95) else f"{r.hd95:.1f}"
            L.append(f"| {classify(t.loc[r.Index])} | {r.slice_id} | {int(r.gt_pixels)} | {int(r.pred_pixels)} | "
                     f"{r.dice:.3f} | {r.precision:.3f} | {r.recall:.3f} | {hd} |")
        for r in fp.head(3).itertuples():
            L.append(f"| yanlış pozitif (tümörsüz kesit) | {r.slice_id} | 0 | {int(r.pred_pixels)} | – | 0.000 | – | – |")
        examples[m] = {"worst": worst, "partial": part, "fp": fp.head(2)}
        large_missed[m] = big_miss
        L.append("")
    # iki modelin ortak/ayrık hataları
    a, b = MAIN["yolo"], MAIN["unet"]
    w = wide(ps, "dice")
    both = int(((w[a] < 0.5) & (w[b] < 0.5)).sum())
    only_a = int(((w[a] < 0.5) & (w[b] >= 0.5)).sum())
    only_b = int(((w[a] >= 0.5) & (w[b] < 0.5)).sum())
    e1 = set(ps[(ps.model_id == a) & (ps.has_tumor == 1) & (ps.pred_empty == 1)].slice_id)
    e2 = set(ps[(ps.model_id == b) & (ps.has_tumor == 1) & (ps.pred_empty == 1)].slice_id)
    s_main = st[(st.model_a == a) & (st.model_b == b)].set_index("level")
    gt_by_sid = ps[ps.model_id == a].set_index("slice_id")["gt_pixels"]
    tw = w  # tümörlü kesitler, index = slice_id
    med_only_a = float(gt_by_sid.reindex(tw.index[(tw[a] < 0.5) & (tw[b] >= 0.5)]).median()) if only_a else float("nan")
    med_only_b = float(gt_by_sid.reindex(tw.index[(tw[a] >= 0.5) & (tw[b] < 0.5)]).median()) if only_b else float("nan")
    med_both = float(gt_by_sid.reindex(tw.index[(tw[a] < 0.5) & (tw[b] < 0.5)]).median()) if both else float("nan")
    L += ["## İki ana modelin karşılaştırmalı hata profili", "",
          f"- Dice < 0.5 olan tümörlü kesitler: ikisinde birden **{both}**, yalnız {short_name(a)}'de {only_a}, "
          f"yalnız {short_name(b)}'de {only_b}. Tahmini boş kalan kesitler: ortak {len(e1 & e2)}, yalnız "
          f"{short_name(a)} {len(e1 - e2)}, yalnız {short_name(b)} {len(e2 - e1)}. Bu grupların medyan GT alanı: "
          f"ortak {med_both:.0f} px, yalnız {short_name(a)} {med_only_a:.0f} px, yalnız {short_name(b)} "
          f"{med_only_b:.0f} px.",
          f"- Wilcoxon (hasta 3B Dice, n = 17): p = {s_main.loc['hasta 3B Dice', 'p_value']:.3f} "
          f"(Holm {s_main.loc['hasta 3B Dice', 'p_holm']:.3f}); kesit Dice (n = 240): "
          f"p = {s_main.loc['kesit Dice (tümörlü)', 'p_value']:.3f} (Holm {s_main.loc['kesit Dice (tümörlü)', 'p_holm']:.3f}). "
          "Çoklu karşılaştırma düzeltmesinden sonra ana modeller arasında anlamlı fark yok; kesit düzeyindeki test "
          "aynı hastanın kesitlerini bağımsız saydığı için ikincil kabul edilmelidir (ayrıntı `results/stats.csv`).",
          "",
          "## Aykırı hastalar (bir model < 0.5 3B Dice, diğerlerinin medyanı ≥ 0.7)", ""]
    L += outlier_patients(pp, ps) or ["- Yok: hiçbir model, diğerlerinin iyi bölütlediği bir hastada tek başına "
                                      "başarısız olmadı."]
    L += ["",
          "## Nitel ızgarada kullanılan kesitler (`qualitative_grid.png`)", "",
          "| Grup | Kesit | GT alanı (px) | " + " | ".join(short_name(m) for m in ORDER_TABLE) + " |",
          "|---|---|---|" + "---|" * len(ORDER_TABLE)]
    for q in qual:
        L.append(f"| {q['group']} | {q['slice_id']} | {q['gt_pixels']} | "
                 + " | ".join(f"{q[f'dice_{m}']:.3f}" for m in ORDER_TABLE) + " |")
    ya, ub = large_missed[a], large_missed[b]
    big_all = {m: ps[(ps.model_id == m) & (ps.has_tumor == 1) & (ps.pred_empty == 1) & (ps.gt_pixels >= 1000)]
               for m in ORDER_TABLE}
    big_txt = ", ".join(f"{short_name(m)} {len(d)}" for m, d in big_all.items())
    big_cat = pd.concat(big_all.values())
    if len(big_cat):
        top_pid, top_n = big_cat["patient_id"].value_counts().index[0], int(big_cat["patient_id"].value_counts().iloc[0])
        conc = f"; {len(big_cat)} vakanın {top_n}'i tek hastada ({top_pid})"
    else:
        conc = ""
    neg = ps[ps.has_tumor == 0]
    fp_rates = neg.groupby("model_id")["pred_empty"].apply(lambda x: 1 - x.mean())
    fp_med_area = float(neg[neg.pred_empty == 0]["pred_pixels"].median()) if (neg.pred_empty == 0).any() else 0.0
    eb = ps[(ps.model_id == b) & (ps.has_tumor == 1)].copy()
    eb["edge"] = tumor_edge_flag(ps[ps.model_id == b])
    eb_empty = eb[eb.pred_empty == 1]
    small_share = float((eb_empty.gt_pixels < 500).mean()) if len(eb_empty) else float("nan")
    edge_share = float(eb_empty["edge"].mean()) if len(eb_empty) else float("nan")
    L += ["", "## Çıkarımlar", "",
          f"1. Baskın hata türü **yanlış negatif** (tahmin boş). {short_name(b)}: tahmini boş tümörlü kesit "
          f"{len(eb_empty)}; bunlarda küçük tümör (< 500 px) oranı %{100 * small_share:.0f}, tümörün üst/alt uç "
          f"kesiti olma oranı %{100 * edge_share:.0f}. Kesit başına ortalama Dice bu kesitlerde 0 aldığından ortalamayı belirgin biçimde düşürür; "
          "hasta bazlı 3B Dice bu kesitlere daha az duyarlıdır.",
          f"2. **Büyük tümörün tamamen kaçırılması:** alanı ≥ 1000 px olup tahmini tamamen boş kalan tümörlü kesit "
          f"sayısı: {short_name(a)} {len(ya)}, {short_name(b)} {len(ub)} (tüm modeller: {big_txt}{conc}). YOLO'da "
          "maske ancak tespit güveni ≥ 0.25 ise oluşur; tespit eşiğin altında kalırsa tümör kısmen değil tamamen "
          "kaybolur. U-Net'te piksel bazlı karar olduğundan zor kesitlerde genellikle kısmi maske üretilir.",
          "3. Tümör tespit edildiğinde iki yaklaşım da benzer başarıdadır; farklar sınır ayrıntısındadır (YOLO maskeleri "
          "düşük çözünürlüklü prototip maskelerden yukarı örneklenir, konturlar daha yuvarlaktır).",
          f"4. Tümörsüz kesitlerde yanlış pozitif oranı modellerde %{100 * fp_rates.min():.1f}–"
          f"%{100 * fp_rates.max():.1f} aralığında; FP alanının medyanı {fp_med_area:.0f} px.",
          "5. 2B kesit bazlı modeller komşu kesit bağlamını kullanmadığından uç kesitlerdeki küçük tümörlerde "
          "zorlanıyor; 2.5B (komşu kesitleri kanal olarak verme) veya 3B yaklaşımlar ileriki çalışma olabilir. "
          "YOLO için daha düşük güven eşiği doğrulama kümesinde ayarlanabilir (test kümesine dokunmadan)."]
    (RESULTS / "error_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # görsel: her ana model için 2 satır: (a) en kötü 5 tümörlü kesit, (b) kısmi örtüşme 3 + tümörsüz kesitte FP 2
    fig, axes = plt.subplots(4, 5, figsize=(11, 10.2), squeeze=False)
    for i, m in enumerate([MAIN["yolo"], MAIN["unet"]]):
        ex = examples[m]
        rows = [list(ex["worst"].iterrows()), list(ex["partial"].iterrows()) + list(ex["fp"].iterrows())]
        for k, items in enumerate(rows):
            ri = 2 * i + k
            for j in range(5):
                ax = axes[ri, j]
                if j >= len(items):
                    ax.axis("off")
                    continue
                _, r = items[j]
                img, gt, preds = load_slice(r["slice_id"])
                overlay(ax, img, gt=gt, pred=preds[m])
                if r["has_tumor"] == 0:
                    t2 = f"tümörsüz kesit · FP {int(r['pred_pixels'])} px"
                else:
                    t2 = f"Dice {r['dice']:.2f} · GT {int(r['gt_pixels'])} / tahmin {int(r['pred_pixels'])} px"
                ax.set_title(r["slice_id"].replace("TCGA_", "") + "\n" + t2, fontsize=6)
                if j == 0:
                    ax.set_ylabel(f"{short_name(m)}\n" +("en kötü 5 (Dice)" if k == 0 else "kısmi örtüşme / FP"),
                                  fontsize=8)
    fig.suptitle("Ana modellerin hata örnekleri (yeşil: uzman maskesi, kırmızı: tahmin)", fontsize=10)
    fig.tight_layout(h_pad=1.6)
    fig.savefig(FIGS / "error_examples.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    apply_style()
    FIGS.mkdir(parents=True, exist_ok=True)
    ps, pp = load_per_slice(), load_per_patient()
    qual = qualitative_grid(ps)
    dice_boxplot(ps, pp)
    size_tab = dice_vs_size(ps)
    speed_accuracy()
    family_figure(YOLOS, "YOLO sürümleri: YOLOv8s-seg / YOLO11s-seg / YOLO26s-seg (Nevin Çavuşoğlu)",
                  "yolo_versions.png", ps, pp)
    family_figure(UNETS, "U-Net kodlayıcıları: EfficientNet-B0 / ResNet-50 (Yusuf Olcay Dirik)",
                  "unet_encoders.png", ps, pp)
    st = stats(ps, pp)
    error_analysis(ps, pp, qual, size_tab, st)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(st[["level", "model_a", "model_b", "mean_a", "mean_b", "n_a_better", "n_b_better", "p_value", "p_holm"]])
        print(size_tab)
    print("qualitative:", qual)


if __name__ == "__main__":
    main()
