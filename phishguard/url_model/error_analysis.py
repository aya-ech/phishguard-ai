"""Audit local des erreurs et de la généralisation des ANN URL figés.

Les URL ne servent qu'à l'analyse lexicale. Aucune fonction réseau n'est appelée.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from phishguard.url_model.ann_baseline import validation_metrics
from phishguard.url_model.feature_extraction import FEATURE_NAMES, extract_features, _parse
from phishguard.url_model.model_comparison import MODEL_FILES, NAMES, RESULT_FILES, verify_fingerprints
from phishguard.url_model.preprocessing import file_sha256, registrable_domain_group


def verify_frozen(processed: Path, models: Path, reports: Path) -> dict:
    """Contrôle toutes les empreintes qui fixent modèles, données et seuil."""
    selection_path = reports / "06_selection.json"
    selection = json.loads(selection_path.read_text())
    comparison = json.loads((reports / "06_validation_comparison.json").read_text())
    baseline = json.loads((reports / RESULT_FILES[NAMES[0]]).read_text())
    improved = json.loads((reports / RESULT_FILES[NAMES[1]]).read_text())
    hashes = verify_fingerprints(processed, models, baseline, improved)
    if (selection["selected_model"] != "ann_improved" or selection["threshold"] != 0.52
            or file_sha256(selection_path) != comparison["selection_sha256"]
            or file_sha256(models / "selected_model_metadata.json") != file_sha256(selection_path)
            or selection["input_fingerprints"] != hashes
            or selection["model_sha256"] != improved["model_sha256"]):
        raise ValueError("Sélection ou seuil de phase 07 modifié")
    return {"input_fingerprints": hashes,
            "model_sha256": {name: source["model_sha256"] for name, source in zip(NAMES, (baseline, improved), strict=True)},
            "selection_sha256": file_sha256(selection_path), "threshold": selection["threshold"]}


def vector_overlap(partitions: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Comptage des représentations float32 identiques entre partitions."""
    sets = {}
    counts = {}
    label_sets = {}
    for name, (matrix, labels) in partitions.items():
        keys = [sha256(np.ascontiguousarray(row).tobytes()).digest() for row in matrix]
        sets[name] = set(keys)
        counts[name] = Counter(keys)
        label_sets[name] = {}
        for key, label in zip(keys, labels, strict=True):
            label_sets[name].setdefault(key, set()).add(int(label))
    pairs = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = sets[a] & sets[b]
        pairs[f"{a}_{b}"] = {"shared_unique_vectors": len(shared),
                              f"{a}_rows_affected": sum(counts[a][key] for key in shared),
                              f"{b}_rows_affected": sum(counts[b][key] for key in shared),
                              "shared_vectors_with_cross_partition_label_conflict": sum(
                                  label_sets[a][key] != label_sets[b][key] or
                                  len(label_sets[a][key] | label_sets[b][key]) > 1 for key in shared)}
    return pairs


def error_group_summary(raw: np.ndarray, scores: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    groups = {"false_negative": (y == 1) & ~predicted,
              "true_positive": (y == 1) & predicted,
              "false_positive": (y == 0) & predicted,
              "true_negative": (y == 0) & ~predicted}
    selected = ("url_length", "hostname_length", "path_length", "query_length", "url_entropy",
                "is_https", "subdomain_count", "has_ip", "digit_ratio", "special_char_ratio",
                "suspicious_keyword_count", "has_percent_encoding", "has_userinfo", "has_punycode")
    positions = {name: FEATURE_NAMES.index(name) for name in selected}
    result = {}
    for name, mask in groups.items():
        rows = raw[mask]
        result[name] = {"count": int(mask.sum()),
                        "score": {"median": float(np.median(scores[mask])),
                                  "p10": float(np.quantile(scores[mask], .1)),
                                  "p90": float(np.quantile(scores[mask], .9))},
                        "features": {feature: {"median": float(np.median(rows[:, i])),
                                                "mean": float(np.mean(rows[:, i])),
                                                "positive_fraction": float(np.mean(rows[:, i] > 0))}
                                     for feature, i in positions.items()}}
    return result


def permutation_importance(model: tf.keras.Model, x: np.ndarray, y: np.ndarray,
                           threshold: float, repeats: int = 3, seed: int = 42) -> dict:
    """Baisse du F1 sur Validation après permutation individuelle, seed fixe."""
    rng = np.random.default_rng(seed)
    baseline_scores = model(x, training=False).numpy().ravel()
    baseline_f1 = _f1(y, baseline_scores >= threshold)
    work = x.copy()
    drops = {}
    for j, name in enumerate(FEATURE_NAMES):
        values = []
        for _ in range(repeats):
            work[:, j] = x[rng.permutation(len(x)), j]
            scores = model(work, training=False).numpy().ravel()
            values.append(float(baseline_f1 - _f1(y, scores >= threshold)))
        work[:, j] = x[:, j]
        drops[name] = {"mean_f1_drop": float(np.mean(values)), "std_f1_drop": float(np.std(values)),
                       "repeats": values}
    return {"dataset": "validation", "seed": seed, "repeats": repeats,
            "baseline_f1": float(baseline_f1), "features": drops}


def _f1(y: np.ndarray, predicted: np.ndarray) -> float:
    tp = np.count_nonzero((y == 1) & predicted)
    fp = np.count_nonzero((y == 0) & predicted)
    fn = np.count_nonzero((y == 1) & ~predicted)
    return float(2 * tp / (2 * tp + fp + fn))


def anonymous_example(url: str, row_index: int, score: float) -> dict:
    """Empreinte courte et schéma textuel sans hôte, chemin, ni lien cliquable."""
    parts, _, is_ip = _parse(url)
    return {"row_id_sha256_prefix": sha256(str(row_index).encode()).hexdigest()[:12],
            "structure": f"{parts.scheme.upper()} · [hôte masqué{' IP' if is_ip else ''}] · "
                         f"{sum(bool(p) for p in parts.path.split('/'))} segment(s) de chemin · "
                         f"{'requête présente' if parts.query else 'sans requête'}",
            "score_sigmoid": float(score)}


def functional_cases(model: tf.keras.Model, scaler) -> list[dict]:
    """Cas synthétiques réservés : vérification du parcours, sans vérité terrain."""
    cases = {"simple": "https://www.example.com/",
             "legitimate_complex": "https://docs.example.org:8443/a/b/c?lang=fr&view=full#top",
             "suspicious_indicators": "http://login-verify.example.test/account/confirm?user=demo",
             "invalid": "not an url",
             "very_long": "https://long.example.net/" + "a" * 2048,
             "encoded": "https://www.example.com/a%20b?next=%2Fhome",
             "ip_address": "http://192.0.2.1/login"}
    output = []
    for kind, url in cases.items():
        try:
            features = np.array([tuple(extract_features(url).values())], dtype=np.float32)
            scaled = scaler.transform(features).astype(np.float32)
            score = float(model(scaled, training=False).numpy()[0, 0])
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Score non fini ou hors plage")
            output.append({"case": kind, "valid": True, "score_sigmoid": score})
        except (TypeError, ValueError) as exc:
            if kind != "invalid":
                raise
            output.append({"case": kind, "valid": False, "reason": type(exc).__name__})
    return output


def save_error_figures(groups: dict, importance: dict, scores: np.ndarray, y: np.ndarray,
                       threshold: float, figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    predicted = scores >= threshold
    masks = {"FN": (y == 1) & ~predicted, "TP": (y == 1) & predicted,
             "FP": (y == 0) & predicted, "TN": (y == 0) & ~predicted}
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, mask in masks.items():
        ax.hist(scores[mask], bins=np.linspace(0, 1, 31), weights=np.ones(mask.sum()) / mask.sum(),
                histtype="step", linewidth=2, label=f"{name} (n={mask.sum():,})")
    ax.axvline(threshold, color="#334155", linestyle="--", label="Seuil 0,52")
    ax.set(xlabel="Score sigmoid (non calibré)", ylabel="Proportion dans le groupe",
           title="Distribution des scores sur Test")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "23_test_error_scores.png", dpi=170); plt.close(fig)
    keys = ["url_length", "hostname_length", "url_entropy", "subdomain_count", "digit_ratio", "is_https"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, feature in zip(axes.flat, keys, strict=True):
        vals = [groups[g]["features"][feature]["median"] for g in ("false_negative", "true_positive", "false_positive", "true_negative")]
        ax.bar(["FN", "TP", "FP", "TN"], vals, color=["#dc2626", "#16a34a", "#f97316", "#2563eb"])
        ax.set(title=feature, ylabel="Médiane")
    fig.suptitle("Caractéristiques des erreurs et des prédictions correctes — Test")
    fig.tight_layout(); fig.savefig(figures / "24_test_error_features.png", dpi=170); plt.close(fig)
    ranked = sorted(importance["features"].items(), key=lambda item: item[1]["mean_f1_drop"], reverse=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh([name for name, _ in ranked][::-1], [v["mean_f1_drop"] for _, v in ranked][::-1], color="#2563eb")
    ax.set(xlabel="Baisse moyenne de F1 après permutation", title="Association des features au F1 — Validation")
    fig.tight_layout(); fig.savefig(figures / "25_validation_permutation_importance.png", dpi=170); plt.close(fig)


def analyze(root: Path, repeats: int = 3) -> dict:
    """Audit reproductible des artefacts de phase 07, sans sauvegarde de modèle."""
    started = perf_counter()
    root = Path(root)
    processed, models, reports = root / "data/processed/urls", root / "models/url", root / "reports/url"
    frozen = verify_frozen(processed, models, reports)
    partitions = {}
    for name in ("train", "val", "test"):
        with np.load(processed / f"{name}.npz", allow_pickle=False) as archive:
            partitions[name] = {key: archive[key] for key in ("X", "y", "row_index")}
    overlaps = vector_overlap({name: (value["X"], value["y"]) for name, value in partitions.items()})
    scaler = joblib.load(models / "url_standard_scaler.joblib")
    x, y = partitions["test"]["X"], partitions["test"]["y"]
    model = tf.keras.models.load_model(models / MODEL_FILES["ann_improved"], compile=False)
    baseline = tf.keras.models.load_model(models / MODEL_FILES["ann_baseline"], compile=False)
    if model.count_params() != 14337 or baseline.count_params() != 4097:
        raise ValueError("Architecture des modèles différente des phases 05–07")
    scores = model(x, training=False).numpy().ravel()
    baseline_scores = baseline(x, training=False).numpy().ravel()
    metric = validation_metrics(y, scores, frozen["threshold"])
    baseline_metric = validation_metrics(y, baseline_scores, .5)
    previous = json.loads((reports / "06_test_results.json").read_text())
    if any(metric[k] != previous["selected_at_optimized_threshold"][k] for k in ("tn", "fp", "fn", "tp")):
        raise ValueError("Matrice Test ANN 2 différente de la phase 07")
    if any(baseline_metric[k] != previous["models"]["ann_baseline"]["metrics_at_05"][k]
           for k in ("tn", "fp", "fn", "tp")):
        raise ValueError("Matrice Test ANN 1 différente de la phase 07")
    with np.load(processed / "phiusiil_static_features.npz", allow_pickle=False) as archive:
        raw = archive["features"][partitions["test"]["row_index"]]
    if not np.array_equal(scaler.transform(raw).astype(np.float32), x):
        raise ValueError("Caractéristiques Test non alignées sur la matrice source")
    groups = error_group_summary(raw, scores, y, frozen["threshold"])
    importance = permutation_importance(model, partitions["val"]["X"], partitions["val"]["y"],
                                         frozen["threshold"], repeats=repeats)
    source = pd.read_csv(root / "data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL"])
    ids = partitions["test"]["row_index"]
    predicted = scores >= frozen["threshold"]
    examples = {}
    for label, mask in (("false_negative", (y == 1) & ~predicted),
                        ("false_positive", (y == 0) & predicted)):
        indices = np.flatnonzero(mask)
        chosen = indices[np.argsort(np.abs(scores[indices] - frozen["threshold"]))[:3]]
        examples[label] = [anonymous_example(source.at[int(ids[i]), "URL"], int(ids[i]), scores[i]) for i in chosen]
    cases = functional_cases(model, scaler)
    save_error_figures(groups, importance, scores, y, frozen["threshold"], reports / "figures")
    result = {"frozen": frozen, "test_rows": len(y), "test_metrics_ann2": metric,
              "test_metrics_ann1": baseline_metric, "groups": groups,
              "representation_overlap": overlaps, "permutation_importance": importance,
              "anonymous_examples": examples, "functional_cases": cases,
              "external": {"status": "not_evaluated_no_local_csv", "metrics": None},
              "elapsed_seconds": perf_counter() - started}
    (reports / "07_error_analysis_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result
