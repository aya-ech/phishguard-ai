"""EDA locale de PhiUSIIL : aucune URL du CSV n'est ouverte ni résolue."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv"
FIGURES = ROOT / "reports/url/figures"
SUMMARY = ROOT / "reports/url/01_eda_summary.json"
CLASS_NAMES = {0: "Phishing", 1: "Légitime"}
COLORS = {0: "#c44953", 1: "#247ba0"}


def parse_host(value: object) -> tuple[str | None, str | None]:
    """Analyse syntaxique seulement ; urlsplit ne fait aucune requête réseau."""
    if not isinstance(value, str) or not value:
        return None, "url_absente"
    if re.search(r"\s|[\x00-\x1f\x7f]", value):
        return None, "espace_ou_controle"
    try:
        parts = urlsplit(value)
        if parts.scheme.lower() not in {"http", "https"}:
            return None, "schema_non_http"
        host = parts.hostname
        _ = parts.port  # Valide la syntaxe et la plage du port.
        if not host:
            return None, "hote_absent"
        return host.lower().rstrip("."), None
    except ValueError:
        return None, "syntaxe_invalide"


def describe(series: pd.Series) -> dict[str, float | int | None]:
    clean = series.dropna()
    if clean.empty:
        return {"n": 0, "min": None, "mean": None, "median": None,
                "p90": None, "p95": None, "p99": None, "max": None}
    return {
        "n": int(clean.size), "min": int(clean.min()),
        "mean": round(float(clean.mean()), 2),
        "median": round(float(clean.median()), 2),
        "p90": round(float(clean.quantile(.90)), 2),
        "p95": round(float(clean.quantile(.95)), 2),
        "p99": round(float(clean.quantile(.99)), 2),
        "max": int(clean.max()),
    }


def analyze(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    if not {"URL", "label"}.issubset(df.columns):
        raise ValueError("Colonnes URL et label requises")
    rows = len(df)
    counts = df["label"].value_counts(dropna=False)
    url_labels = df.dropna(subset=["URL"]).groupby("URL", sort=False)["label"].nunique(dropna=False)
    url_counts = df["URL"].value_counts()
    conflicting_urls = url_labels[url_labels > 1].index
    parsed = df["URL"].map(parse_host)
    hosts = parsed.map(lambda pair: pair[0])
    issues = parsed.map(lambda pair: pair[1])
    url_lengths = df["URL"].astype("string").str.len().astype("Float64")
    host_lengths = hosts.astype("string").str.len().astype("Float64")
    work = pd.DataFrame({
        "label": df["label"], "url_length": url_lengths,
        "host": hosts, "domain_length": host_lengths,
        "url_issue": issues,
    })
    host_labels = work.dropna(subset=["host"]).groupby("host")["label"].nunique(dropna=False)
    shared_hosts = host_labels[host_labels > 1].index
    host_counts = work["host"].value_counts()
    missing = df.isna().sum()
    classes = {str(int(k)): {"count": int(counts.get(k, 0)),
                             "pct": round(100 * int(counts.get(k, 0)) / rows, 3)}
               for k in (0, 1)}
    summary = {
        "rows": rows, "columns": len(df.columns),
        "column_types": {name: str(dtype) for name, dtype in df.dtypes.items()},
        "missing_total": int(missing.sum()),
        "missing_by_column": {name: int(n) for name, n in missing.items() if n},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_url_rows": int(df["URL"].duplicated().sum()),
        "repeated_url_count": int(url_counts.gt(1).sum()),
        "repeated_url_total_rows": int(url_counts[url_counts > 1].sum()),
        "distinct_urls": int(df["URL"].nunique(dropna=True)),
        "conflicting_url_count": int(len(conflicting_urls)),
        "conflicting_url_rows": int(df["URL"].isin(conflicting_urls).sum()),
        "classes_original": classes,
        "unexpected_labels": {str(k): int(v) for k, v in counts.items() if k not in (0, 1)},
        "invalid_url_count": int(issues.notna().sum()),
        "invalid_url_reasons": {str(k): int(v) for k, v in issues.value_counts().items()},
        "distinct_hosts": int(work["host"].nunique(dropna=True)),
        "distinct_hosts_by_class": {str(k): int(work.loc[work.label.eq(k), "host"].nunique()) for k in (0, 1)},
        "hosts_with_both_labels": int(host_labels.gt(1).sum()),
        "rows_on_hosts_with_both_labels": int(work["host"].isin(shared_hosts).sum()),
        "top_host_rows": int(host_counts.iloc[0]) if not host_counts.empty else 0,
        "top_10_hosts_row_pct": round(100 * host_counts.head(10).sum() / rows, 3) if rows else 0,
        "url_length": {str(k): describe(work.loc[work.label.eq(k), "url_length"]) for k in (0, 1)},
        "domain_length": {str(k): describe(work.loc[work.label.eq(k), "domain_length"]) for k in (0, 1)},
        "published_url_length_mismatches": int((df["URLLength"] != url_lengths).sum()) if "URLLength" in df else None,
        "published_url_length_delta_counts": {str(k): int(v) for k, v in (df["URLLength"] - url_lengths).value_counts().items()} if "URLLength" in df else None,
        "published_domain_length_mismatches": int((df["DomainLength"] != host_lengths).sum()) if "DomainLength" in df else None,
        "published_domain_length_internal_mismatches": int((df["DomainLength"] != df["Domain"].astype("string").str.len()).sum()) if {"DomainLength", "Domain"}.issubset(df.columns) else None,
        "published_domain_mismatches": int((df["Domain"].astype("string").str.lower().str.rstrip(".") != hosts.astype("string")).sum()) if "Domain" in df else None,
    }
    return summary, work


def make_figures(work: pd.DataFrame, summary: dict) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10})
    paths = []

    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    values = [summary["classes_original"][str(k)]["count"] for k in (0, 1)]
    bars = ax.bar([CLASS_NAMES[k] for k in (0, 1)], values,
                  color=[COLORS[k] for k in (0, 1)], width=.58)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * .015,
                f"{value:,} ({100 * value / summary['rows']:.1f} %)",
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(values) * 1.15)
    ax.set_ylabel("Nombre d'URL")
    ax.set_title("PhiUSIIL — distribution des classes (labels UCI)", loc="left", fontweight="bold")
    paths.append(FIGURES / "01_classes.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)

    def histogram(column: str, title: str, filename: str) -> None:
        valid = work[column].dropna()
        cutoff = max(1, int(np.ceil(valid.quantile(.99))))
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        for label in (0, 1):
            lengths = work.loc[work.label.eq(label), column].dropna()
            ax.hist(lengths[lengths <= cutoff].to_numpy(dtype=float), bins=45,
                    range=(0, cutoff), alpha=.6, color=COLORS[label],
                    label=f"{CLASS_NAMES[label]} (n={len(lengths):,})")
        ax.set_xlabel("Longueur (caractères)")
        ax.set_ylabel("Nombre d'URL")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(frameon=False)
        ax.text(.99, .98, f"Affichage limité au p99 global : {cutoff} caractères",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
        path = FIGURES / filename
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    histogram("url_length", "PhiUSIIL — longueur des URL par classe", "02_url_lengths.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    data = [work.loc[work.label.eq(k), "url_length"].dropna().to_numpy(dtype=float) for k in (0, 1)]
    boxes = ax.boxplot(data, tick_labels=[CLASS_NAMES[k] for k in (0, 1)],
                       showfliers=False, patch_artist=True, widths=.5)
    for patch, label in zip(boxes["boxes"], (0, 1)):
        patch.set_facecolor(COLORS[label])
        patch.set_alpha(.75)
    ax.set_ylabel("Longueur d'URL (caractères)")
    ax.set_title("PhiUSIIL — dispersion des longueurs d'URL", loc="left", fontweight="bold")
    fig.text(.99, .01, "Valeurs extrêmes masquées dans la figure ; statistiques complètes dans le rapport",
             ha="right", va="bottom", fontsize=8)
    paths.append(FIGURES / "03_url_lengths_boxplot.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)

    histogram("domain_length", "PhiUSIIL — longueur des hôtes par classe", "04_domain_lengths.png")
    return paths


def save_summary(summary: dict) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
