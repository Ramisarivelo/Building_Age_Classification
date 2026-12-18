"""Cinq vues agrégées, recréées sans consulter les tables privées."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path("reports")
INK = "#142f42"
GRAY = "#516980"
SEA = "#02786f"
ORANGE = "#d36033"
BLUE = "#3769b4"
BG = "#f8fafb"


def label(value, precision=3):
    return f"{value:.{precision}f}".replace(".", ",")


def sheet(n, title, sub, foot):
    fig = plt.figure(figsize=(13, 7.5), facecolor=BG)

    def text(x, y, s, sz=13, col=INK, **kw):
        fig.text(x, y, s, fontsize=sz, color=col, **kw)

    text(
        0.065,
        0.916,
        "HACK4DEV    /    LANDSAT                                      MADRID   ×   AMSTERDAM",
        12,
        SEA,
        weight="bold",
    )
    text(0.94, 0.916, f"0{n}   /   05", 12, GRAY, ha="right", weight="bold")
    text(0.062, 0.818, title, 27, weight="bold")
    text(0.065, 0.755, sub, 14, GRAY)
    text(0.065, 0.055, foot, 12, GRAY)
    return fig, text


def axes(fig):
    ax = fig.add_axes([0.12, 0.20, 0.80, 0.46], facecolor=BG)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10, colors=GRAY, labelsize=13)
    ax.grid(axis="y", color="#dce5ea")
    ax.set_axisbelow(True)
    return ax


def save(fig, name):
    fig.savefig(ROOT / f"{name}.png", dpi=120)
    if name == "overview":
        fig.savefig(ROOT / "overview-thumb.png", dpi=56)
    plt.close(fig)


def render():
    data = json.loads((ROOT / "metrics.json").read_text(encoding="utf8"))
    hist = json.loads((ROOT / "history.json").read_text(encoding="utf8"))
    fig, t = sheet(
        1,
        "À quelle époque a-t-on construit ces quartiers ?",
        "Périodes de construction par pixel de 30 m • Observations de 1984 à 2025",
        "La première coupure varie selon la ville. Les deux autres correspondent à 1984 et 2004.",
    )
    colors = [INK, BLUE, SEA, ORANGE]
    for k, (city, meta) in enumerate(data["data"].items()):
        y = 0.635 - 0.29 * k
        t(0.065, y, city, 20, weight="bold")
        t(0.94, y, f"{meta['pixels']:,} pixels".replace(",", " "), 16, GRAY, ha="right")
        x = 0.065
        for n, c in zip(meta["counts"], colors):
            fraction = n / sum(meta["counts"])
            w = 0.875 * fraction
            fig.add_artist(
                plt.Rectangle((x, y - 0.142), w - 0.002, 0.11, transform=fig.transFigure, color=c)
            )
            t(
                x + w / 2,
                y - 0.102,
                label(fraction * 100, 1) + " %",
                14,
                "white",
                ha="center",
                weight="bold",
            )
            x += w
        cut = 1960 if city == "Madrid" else 1945
        for j, term in enumerate(
            [f"Jusqu’à {cut}", f"]{cut}, 1984]", "]1984, 2004]", "Après 2004"]
        ):
            t(0.065 + j * 0.227, y - 0.196, "■  " + term, 13, colors[j], weight="bold")
    save(fig, "overview")

    m = data["spatial_madrid"]
    delta = 100 * (m["temporal"]["mean"] - m["spectral"]["mean"])
    fig, t = sheet(
        2,
        "Madrid • L’apport des séries temporelles",
        f"Gain moyen de {label(delta, 2)} points de F1 macro sur les mêmes blocs de validation.",
        "LightGBM • Chaque bloc géographique est réservé à la validation une fois sur cinq.",
    )
    ax = axes(fig)
    x = np.arange(1, 6)
    for shift, key, name, col in [
        (-0.18, "spectral", "6 bandes moyennes", GRAY),
        (0.18, "temporal", "70 variables temporelles", SEA),
    ]:
        y = m[key]["folds"]
        bars = ax.bar(
            x + shift, y, width=0.33, color=col, label=name + "   " + label(m[key]["mean"], 4)
        )
        ax.bar_label(
            bars, labels=[label(v) for v in y], padding=6, color=col, fontsize=13, weight="bold"
        )
    ax.set_xticks(x, [f"Pli {i}" for i in x])
    ax.set_ylim(0, 0.72)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=13)
    save(fig, "madrid")

    fig, t = sheet(
        3,
        "Madrid • Quelles périodes se confondent ?",
        "Pour chaque période réelle, les quatre valeurs montrent la répartition des prédictions.",
        "LightGBM temporel • Prédictions sur les cinq plis réservés. Chaque ligne totalise 100 % avant arrondi.",
    )
    a = fig.add_axes([0.22, 0.177, 0.70, 0.445])
    cm = np.array(m["temporal"]["confusion"])
    pct = 100 * cm / cm.sum(1, keepdims=True)
    a.imshow(
        pct,
        aspect="auto",
        vmin=0,
        vmax=70,
        cmap=LinearSegmentedColormap.from_list("geo", ["#ecf2f0", "#94d5c6", SEA, INK]),
    )
    a.spines[:].set_visible(False)
    terms = ["≤ 1960", "]1960, 1984]", "]1984, 2004]", "> 2004"]
    a.set_xticks(range(4), terms)
    a.set_yticks(range(4), terms)
    a.tick_params(length=0, pad=12, labelsize=13, colors=GRAY)
    a.xaxis.tick_top()
    t(0.067, 0.65, "Réelle  ↓", 13, INK, weight="bold")
    t(0.57, 0.116, "Période prédite →", 13, INK, weight="bold", ha="center")
    for i, j in np.ndindex(4, 4):
        a.text(
            j,
            i,
            label(pct[i, j], 1) + " %",
            ha="center",
            va="center",
            fontsize=16,
            color="white" if pct[i, j] > 41 else INK,
            weight="bold",
        )
    save(fig, "confusion")

    tr = data["spatial_amsterdam"]
    x = np.array([int(n) for n in tr if int(n) > 0])
    fig, t = sheet(
        4,
        "Amsterdam • Combien d’exemples annoter ?",
        "F1 macro moyen avec des annotations locales par classe • Bande à ± un écart-type entre les plis.",
        "Les exemples annotés sont tirés hors des blocs évalués. L’axe horizontal est logarithmique en base 2.",
    )
    ax = axes(fig)
    ax.set_xscale("log", base=2)
    y = np.array([tr[str(n)]["mean"] for n in x])
    sd = np.array([tr[str(n)]["std"] for n in x])
    ax.fill_between(x, y - sd, y + sd, color="#c0e5de")
    ax.plot(x, y, "o-", lw=3, color=SEA, ms=10)
    ref = tr["0"]["mean"]
    ax.axhline(ref, color=ORANGE, ls="--", lw=2)
    ax.text(
        195,
        ref + 0.012,
        "Madrid seul   " + label(ref, 4),
        ha="right",
        fontsize=13,
        weight="bold",
        color=ORANGE,
    )
    for n, v, s in zip(x, y, sd):
        ax.text(n, v + s + 0.01, label(v), ha="center", weight="bold", fontsize=13, color=SEA)
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_ylim(0.40, 0.755)
    ax.set_xlabel("Pixels annotés par classe", labelpad=12, fontsize=13, color=INK)
    save(fig, "transfer")

    x = np.arange(len(hist))
    fig, t = sheet(
        5,
        "Hackathon • De V24 à V26",
        "Amsterdam • Gain de F1 macro en points, sur dix tirages communs à chaque budget.",
        "Journal des essais historiques • Le budget de 10 est exploratoire. Protocole distinct des validations par blocs.",
    )
    ax = axes(fig)
    gain = [100 * r["gain"] for r in hist.values()]
    bars = ax.bar(x, gain, width=0.58, color=[ORANGE if n == "10" else SEA for n in hist])
    ax.bar_label(
        bars,
        labels=["+" + label(v, 2) for v in gain],
        fontsize=16,
        weight="bold",
        color=INK,
        padding=6,
    )
    ax.set_xticks(x, list(hist))
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("Pixels annotés par classe", labelpad=12, fontsize=13, color=INK)
    save(fig, "history")
