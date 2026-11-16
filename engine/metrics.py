"""Equal-error rate and calibration error, with person-group bootstrap intervals.

EER: the error rate at the threshold where false alarms (real videos flagged) equal misses (fakes not flagged). Lower is better; it
does not depend on calibration.
Calibration: the engine's scores are fitted with balanced class weights, so a score s claims "probability s of being fake if real and
fake videos were equally common". The class-balanced ECE checks exactly that claim: each class carries half the weight, whatever the
real:fake mix of the test set. The plain ECE is reported too, but it also reflects the set's mix (FaceForensics++ test has 4 fakes
per real video), so it is not a fair test of these scores."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s) -> tuple[float, float]:
    """(equal-error rate, threshold), interpolated where the miss rate and the false-alarm rate cross."""
    y, s = np.asarray(y), np.asarray(s, float)
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    d = fnr - fpr                                          # starts at +1 (flag nothing), ends at -1 (flag everything)
    j = int(np.argmax(d <= 0))
    if j == 0:
        return float(fpr[0]), float(thr[0])
    t = d[j - 1] / (d[j - 1] - d[j])
    rate = fpr[j - 1] + t * (fpr[j] - fpr[j - 1])
    th = thr[j - 1] + t * (thr[j] - thr[j - 1]) if np.isfinite(thr[j - 1]) else thr[j]
    return float(rate), float(th)


def group_bootstrap(y, s, groups, fn, n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of fn(y, s) when whole person groups are resampled."""
    y, s, g = np.asarray(y), np.asarray(s, float), np.asarray(groups)
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n_boot):
        pick = np.concatenate([idx[k] for k in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[pick])) == 2:
            vals.append(fn(y[pick], s[pick]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"), float("nan"))


def calibration(y, s, bins: int = 10, balanced: bool = True) -> dict:
    """Expected calibration error, Brier score and the reliability table (equal-width bins on the score)."""
    y, s = np.asarray(y, float), np.clip(np.asarray(s, float), 0, 1)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    w = np.where(y == 1, 0.5 / n1, 0.5 / n0) if balanced else np.full(len(y), 1.0 / len(y))
    b = np.clip(np.digitize(s, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    table, ece = [], 0.0
    for k in range(bins):
        m = b == k
        W = w[m].sum()
        if W <= 0:
            continue
        conf, frac = float((w[m] * s[m]).sum() / W), float((w[m] * y[m]).sum() / W)
        ece += W * abs(frac - conf)
        table.append({"bin": k, "lo": k / bins, "hi": (k + 1) / bins, "videos": int(m.sum()), "weight": float(W),
                      "mean_score": conf, "share_fake": frac})
    return {"ece": float(ece), "brier": float((w * (s - y) ** 2).sum()), "table": table}


def evaluate(y, s, groups, bins: int = 10, n_boot: int = 300) -> dict:
    """Everything reported for one test set."""
    y, s = np.asarray(y), np.asarray(s, float)
    rate, thr = eer(y, s)
    bal, plain = calibration(y, s, bins, True), calibration(y, s, bins, False)
    return {"real": int((y == 0).sum()), "fake": int((y == 1).sum()), "auc": float(roc_auc_score(y, s)),
            "eer": rate, "eer_ci": group_bootstrap(y, s, groups, lambda a, b: eer(a, b)[0], n_boot), "eer_threshold": thr,
            "ece_balanced": bal["ece"], "ece_balanced_ci": group_bootstrap(y, s, groups, lambda a, b: calibration(a, b, bins)["ece"], n_boot),
            "brier_balanced": bal["brier"], "ece_plain": plain["ece"], "table": bal["table"]}


COLOURS = ["#1f6f8b", "#c0392b", "#d68910", "#7d3c98", "#2e7d32", "#555555"]


def reliability_svg(curves: dict, title: str = "Reliability (class-balanced)") -> str:
    """A self-contained SVG reliability diagram. curves: name -> calibration table rows (mean_score, share_fake, weight)."""
    W, H, L, R, T, B = 560, 470, 60, 190, 40, 50
    pw, ph = W - L - R, H - T - B
    X = lambda v: L + v * pw                                    # noqa: E731
    Y = lambda v: T + (1 - v) * ph                              # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Arial, sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>', f'<text x="{L}" y="24" font-size="14" font-weight="bold">{title}</text>']
    for v in np.linspace(0, 1, 6):
        out.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{T + ph}" stroke="#e5e5e5"/>')
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{L + pw}" y2="{Y(v):.1f}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{X(v):.1f}" y="{T + ph + 16}" text-anchor="middle">{v:.1f}</text>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    out.append(f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="none" stroke="#333"/>')
    out.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" stroke="#888" stroke-dasharray="5,4"/>')
    out.append(f'<text x="{L + pw / 2}" y="{H - 12}" text-anchor="middle">mean calibrated score in bin</text>')
    out.append(f'<text transform="translate(16,{T + ph / 2}) rotate(-90)" text-anchor="middle">share of fakes (class-balanced)</text>')
    for i, (name, rows) in enumerate(curves.items()):
        c = COLOURS[i % len(COLOURS)]
        pts = " ".join(f"{X(r['mean_score']):.1f},{Y(r['share_fake']):.1f}" for r in rows)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>')
        for r in rows:
            rad = 2.5 + 6 * min(1.0, r["weight"] / 0.25) ** 0.5
            out.append(f'<circle cx="{X(r["mean_score"]):.1f}" cy="{Y(r["share_fake"]):.1f}" r="{rad:.1f}" fill="{c}" fill-opacity="0.75"/>')
        ly = T + 14 + 20 * i
        out.append(f'<line x1="{L + pw + 14}" y1="{ly}" x2="{L + pw + 34}" y2="{ly}" stroke="{c}" stroke-width="3"/>')
        out.append(f'<text x="{L + pw + 40}" y="{ly + 4}">{name}</text>')
    out.append(f'<text x="{L + pw + 14}" y="{T + 14 + 20 * len(curves) + 8}" fill="#555">dashed: perfect calibration</text>')
    out.append(f'<text x="{L + pw + 14}" y="{T + 14 + 20 * len(curves) + 24}" fill="#555">dot size: weight of the bin</text>')
    out.append("</svg>")
    return "\n".join(out)
