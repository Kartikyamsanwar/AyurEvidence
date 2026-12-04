"""Data Analysis Agent back-end: Prakriti questionnaire analytics.

Methods (from the seminar's 'Correlation & Analytical Methods' slide):
  * Chi-square test of independence + Cramér's V for each categorical feature vs Dosha class
  * Logistic Regression, Random Forest and XGBoost baselines with stratified 5-fold CV
  * Feature-importance rankings
All results are correlational / predictive — never causal.

The real Prakriti200 file is not publicly downloadable at the time of writing, so a clearly-flagged
synthetic demo dataset (is_synthetic = true) is generated until the team imports the real CSV with
`python -m scripts.import_prakriti path/to/file.csv --dataset prakriti200 --label-column dosha`.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sqlalchemy import delete, func, select

from app.db.models import PrakritiRecord
from app.db.postgres import session_scope

# 24 questionnaire-style items; option order is (Vata-typical, Pitta-typical, Kapha-typical)
DEMO_FEATURES = {
    "body_frame": ("thin", "medium", "large"),
    "body_weight": ("hard_to_gain", "moderate", "gains_easily"),
    "skin_texture": ("dry_rough", "warm_oily", "smooth_thick"),
    "complexion": ("dull_dark", "reddish_fair", "pale_white"),
    "hair": ("dry_frizzy", "fine_early_grey", "thick_oily"),
    "appetite": ("irregular", "strong_sharp", "low_steady"),
    "digestion": ("variable_gas", "quick_burning", "slow_heavy"),
    "thirst": ("variable", "excessive", "low"),
    "bowel": ("dry_constipated", "loose_frequent", "regular_heavy"),
    "sweating": ("scanty", "profuse", "moderate"),
    "sleep": ("light_interrupted", "moderate_sound", "deep_long"),
    "dreams": ("flying_anxious", "fiery_violent", "watery_romantic"),
    "energy_pattern": ("bursts", "intense_sustained", "slow_steady"),
    "physical_activity": ("very_active", "moderate_competitive", "lethargic"),
    "speech": ("fast_talkative", "sharp_precise", "slow_melodious"),
    "temperament": ("anxious", "irritable", "calm"),
    "memory": ("quick_forgets", "sharp_clear", "slow_retains"),
    "decision_making": ("indecisive", "decisive", "deliberate"),
    "stress_response": ("fear_worry", "anger", "withdrawal"),
    "weather_preference": ("dislikes_cold", "dislikes_heat", "dislikes_damp"),
    "voice": ("thin_hoarse", "sharp_loud", "deep_pleasant"),
    "joints": ("cracking_prominent", "flexible", "well_padded"),
    "eyes": ("small_dry", "sharp_penetrating", "large_calm"),
    "pulse": ("fast_irregular", "strong_bounding", "slow_steady"),
}
DOSHAS = ("Vata", "Pitta", "Kapha")


def ensure_demo_dataset(log=print, n: int = 200, seed: int = 42) -> None:
    with session_scope() as s:
        if s.scalar(select(func.count()).select_from(PrakritiRecord)):
            return
        rng = np.random.default_rng(seed)
        labels = rng.choice(DOSHAS, size=n, p=[0.36, 0.34, 0.30])
        for i, label in enumerate(labels):
            k = DOSHAS.index(label)
            feats = {}
            for f, opts in DEMO_FEATURES.items():
                # typical option with probability 0.55, otherwise uniform among the other two
                feats[f] = opts[k] if rng.random() < 0.55 else opts[rng.choice([j for j in range(3) if j != k])]
            s.add(PrakritiRecord(dataset="demo_synthetic", subject_code=f"SYN-{i + 1:03d}", features=feats,
                                 dosha_label=str(label), is_synthetic=True))
    log(f"prakriti: generated {n} SYNTHETIC demo records (replace with Prakriti200 via scripts.import_prakriti)")


def import_csv(path: str, dataset: str, label_column: str, id_column: str | None = None) -> int:
    df = pd.read_csv(path)
    with session_scope() as s:
        s.execute(delete(PrakritiRecord).where(PrakritiRecord.dataset == dataset))
        for i, row in df.iterrows():
            feats = {c: (None if pd.isna(v) else str(v)) for c, v in row.items() if c not in (label_column, id_column)}
            s.add(PrakritiRecord(dataset=dataset, subject_code=str(row[id_column]) if id_column else f"{dataset}-{i + 1}",
                                 features=feats, dosha_label=str(row[label_column]), is_synthetic=False))
    return len(df)


def datasets() -> list[dict]:
    with session_scope() as s:
        rows = s.execute(
            select(PrakritiRecord.dataset, PrakritiRecord.is_synthetic, func.count()).group_by(PrakritiRecord.dataset, PrakritiRecord.is_synthetic)
        ).all()
    return [{"dataset": d, "is_synthetic": syn, "n": n} for d, syn, n in rows]


def load_frame(dataset: str) -> pd.DataFrame:
    with session_scope() as s:
        recs = s.scalars(select(PrakritiRecord).where(PrakritiRecord.dataset == dataset)).all()
        if not recs:
            raise ValueError(f"No records for dataset '{dataset}'")
        df = pd.DataFrame([r.features for r in recs])
        df["dosha_label"] = [r.dosha_label for r in recs]
        df.attrs["is_synthetic"] = any(r.is_synthetic for r in recs)
    return df


def cramers_v(table: pd.DataFrame) -> tuple[float, float, float]:
    chi2, p, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    r, k = table.shape
    v = np.sqrt((chi2 / n) / max(1, min(r - 1, k - 1)))
    return float(chi2), float(p), float(v)


def analyse(dataset: str = "demo_synthetic") -> dict:
    df = load_frame(dataset)
    y_raw = df.pop("dosha_label")
    X = df.fillna("missing").astype(str)
    n_tests = X.shape[1]

    associations = []
    for col in X.columns:
        table = pd.crosstab(X[col], y_raw)
        if table.shape[0] < 2:
            continue
        chi2, p, v = cramers_v(table)
        associations.append({
            "feature": col, "chi2": round(chi2, 2), "p_value": p, "p_bonferroni": min(1.0, p * n_tests),
            "cramers_v": round(v, 3), "strength": "strong" if v >= 0.5 else "moderate" if v >= 0.3 else "weak" if v >= 0.1 else "negligible",
            "crosstab": {str(k): {str(c): int(x) for c, x in row.items()} for k, row in table.iterrows()},
        })
    associations.sort(key=lambda a: -a["cramers_v"])

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    Xe = enc.fit_transform(X)
    names = enc.get_feature_names_out(X.columns)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    min_class = int(np.bincount(y).min())
    cv = StratifiedKFold(n_splits=max(2, min(5, min_class)), shuffle=True, random_state=0)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=0),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, eval_metric="mlogloss", verbosity=0)
    except Exception:
        pass

    results = []
    for name, model in models.items():
        acc = cross_val_score(model, Xe, y, cv=cv, scoring="accuracy")
        f1 = cross_val_score(model, Xe, y, cv=cv, scoring="f1_macro")
        results.append({"model": name, "accuracy_mean": round(float(acc.mean()), 3), "accuracy_std": round(float(acc.std()), 3),
                        "f1_macro_mean": round(float(f1.mean()), 3)})

    rf = models["Random Forest"].fit(Xe, y)
    agg: dict[str, float] = {}
    for n_, imp in zip(names, rf.feature_importances_):
        base = next(c for c in X.columns if n_.startswith(c + "_"))
        agg[base] = agg.get(base, 0.0) + float(imp)
    importance = sorted(({"feature": k, "importance": round(v, 4)} for k, v in agg.items()), key=lambda r: -r["importance"])

    return {
        "dataset": dataset,
        "is_synthetic": bool(df.attrs.get("is_synthetic")),
        "n": int(len(y)),
        "class_counts": {str(k): int(v) for k, v in y_raw.value_counts().items()},
        "associations": associations,
        "models": results,
        "majority_baseline": round(float(np.bincount(y).max() / len(y)), 3),
        "feature_importance": importance,
        "interpretation_note": "Associations and feature importances are correlational/predictive only; no causal claims are made.",
    }
