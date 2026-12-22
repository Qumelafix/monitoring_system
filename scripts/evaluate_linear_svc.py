#!/usr/bin/env python3
"""Additional stage 2, step 47: TF-IDF + LinearSVC grouped comparison.

Run from repository root:
    python scripts/evaluate_linear_svc.py --check
    python scripts/evaluate_linear_svc.py --run

Read-only inputs: train.csv, val.csv, saved val predictions,
original baseline model, and preceding hyperparameter study JSON.
Output files ONLY (created in this step):
    docs/linear_svc_comparison_report.md
    docs/linear_svc_comparison_results.json
    docs/linear_svc_trials.csv
    data/processed/linear_svc_val_predictions.csv

Never reads test, changes train/val or replaces a production model.
Research is RETROSPECTIVE after original final test had been reviewed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import joblib
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
except ImportError as exc:
    raise SystemExit("Требуются зависимости: pip install scikit-learn joblib") from exc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
TRAIN = DATA / "train.csv"
VAL = DATA / "val.csv"
BASE_MODEL = ROOT / "models" / "baseline_tfidf_lr.joblib"
PREV_STUDY = DOCS / "baseline_hyperparameters_results.json"
PREDS = {
    "Original baseline (fixed)": (DATA / "baseline_val_predictions.csv", "predicted_sentiment"),
    "Qwen zero-shot (fixed)": (DATA / "qwen_validation_zero_shot_predictions.csv", "prediction"),
    "Qwen few-shot (fixed)": (DATA / "qwen_validation_few_shot_predictions.csv", "prediction"),
}
REPORT = DOCS / "linear_svc_comparison_report.md"
RESULTS = DOCS / "linear_svc_comparison_results.json"
TRIALS = DOCS / "linear_svc_trials.csv"
SVC_PREDS = DATA / "linear_svc_val_predictions.csv"
LABELS = ("negative", "neutral", "positive")
SEED, K = 42, 4
# Same fixed search dimensions as the LR study. Twelve configurations.
GRID = list(itertools.product(((1, 1), (1, 2)), (1, 2), (0.1, 1.0, 10.0)))


def canonical_csv_sha256(path: Path) -> str:
    """Хеш заголовка и строк CSV без зависимости от BOM и переносов строк."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)
    content = [fields, [[row[field] for field in fields] for row in rows]]
    payload = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_context(model_path: Path) -> None:
    """Сверить текущие данные, модель и метаданные validation-предсказаний."""
    import sys
    sys.path.insert(0, str(ROOT))
    from app.ml.qwen_model import MODEL_REVISION

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    passport = read_json(DOCS / "dataset_passport.json")
    hashes = {
        "train": canonical_csv_sha256(TRAIN),
        "validation": canonical_csv_sha256(VAL),
    }
    if (hashes["train"] != passport["canonical_sha256"]["train.csv"]
            or hashes["validation"] != passport["canonical_sha256"]["val.csv"]):
        raise ValueError("Train или validation не совпадают с паспортом")

    baseline = read_json(DOCS / "baseline_val_metrics.json")
    if baseline["canonical_input_sha256"] != hashes:
        raise ValueError("Метрики baseline относятся к другим данным")
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if baseline["model_sha256"] != model_sha:
        raise ValueError("Baseline не совпадает с сохранёнными метриками")

    for mode in ("zero-shot", "few-shot"):
        slug = mode.replace("-", "_")
        result = read_json(DOCS / f"qwen_validation_{slug}_metrics.json")
        if (result["mode"] != mode or result["model_revision"] != MODEL_REVISION
                or result["canonical_input_sha256"] != hashes):
            raise ValueError(f"Метрики Qwen {mode} относятся к другой конфигурации")




def read_dataset(path: Path, split: str, size: int) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует {path.relative_to(ROOT)}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        needed = {"id", "group_id", "brand", "text", "sentiment", "split"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: отсутствуют поля {needed - set(reader.fieldnames or [])}")
        rows = list(reader)
    if len(rows) != size or len({r["id"] for r in rows}) != size:
        raise ValueError(f"{path.name}: ожидалось {size} строк с уникальными ID")
    for r in rows:
        if (r["split"] != split or r["sentiment"] not in LABELS or not r["text"].strip()
            or not r["group_id"].strip() or not r["brand"].strip()):
            raise ValueError(f"{path.name}: неверная/пустая запись {r['id']}")
    group_sizes = Counter(r["group_id"] for r in rows)
    if set(group_sizes.values()) != {5}:
        raise ValueError(f"{path.name}: каждый сценарий должен иметь 5 вариантов")
    return rows


def read_saved(path: Path, key: str, val_by_id: dict) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует {path.relative_to(ROOT)}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        need = {"id", "group_id", "brand", "text", "true_sentiment", key}
        if not need.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: отсутствуют поля {need - set(reader.fieldnames or [])}")
        rows = list(reader)
    if len(rows) != len(val_by_id) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path.name}: пропущенные или повторяющиеся ID")
    by_id = {r["id"]: r for r in rows}
    if set(by_id) != set(val_by_id):
        raise ValueError(f"{path.name}: ID не совпадают с val.csv")
    for ident, orig in val_by_id.items():
        r = by_id[ident]
        if (any(r[k] != orig[k] for k in ("text", "group_id", "brand"))
            or r["true_sentiment"] != orig["sentiment"] or r[key] not in LABELS):
            raise ValueError(f"{path.name}: несоответствие строки {ident}")
    return {ident: by_id[ident][key] for ident in val_by_id}


def metric(y_true, y_pred, groups):
    a, b = list(y_true), list(y_pred)
    return {
        "n": len(a), "groups": len(set(groups)), "errors": sum(x != y for x, y in zip(a, b)),
        "accuracy": float(accuracy_score(a, b)),
        "macro_precision": float(precision_score(a, b, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(a, b, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(a, b, labels=LABELS, average="macro", zero_division=0)),
    }


def pipeline(ngram_range, min_df, c):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=ngram_range, min_df=min_df,
            max_df=0.95, sublinear_tf=True, max_features=25000,
        )),
        ("classifier", LinearSVC(C=c, max_iter=20000, random_state=SEED)),
    ])


def validate():
    verify_context(BASE_MODEL)
    train, val = read_dataset(TRAIN, "train", 840), read_dataset(VAL, "val", 180)
    a_id, b_id = {r["id"] for r in train}, {r["id"] for r in val}
    a_groups, b_groups = {r["group_id"] for r in train}, {r["group_id"] for r in val}
    normalize = lambda x: re.sub(r"\s+", " ", x.casefold()).strip()
    if a_id & b_id or a_groups & b_groups:
        raise ValueError("Train и validation содержат пересекающиеся ID/group_id")
    if {normalize(r["text"]) for r in train} & {normalize(r["text"]) for r in val}:
        raise ValueError("Train и validation содержат совпадающие нормализованные тексты")
    val_by_id = {r["id"]: r for r in val}
    saved = {name: read_saved(path, col, val_by_id) for name, (path, col) in PREDS.items()}
    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"Нет исходной baseline: {BASE_MODEL}")
    baseline = joblib.load(BASE_MODEL)  # Model saved in trusted project.
    orig_preds = [saved["Original baseline (fixed)"][r["id"]] for r in val]
    if list(baseline.predict([r["text"] for r in val])) != orig_preds:
        raise ValueError("Сохранённая baseline не совпадает с CSV val-предсказаний")
    if not PREV_STUDY.is_file():
        raise FileNotFoundError("Нет docs/baseline_hyperparameters_results.json — сначала объедините шаг 46")
    prev = json.loads(PREV_STUDY.read_text(encoding="utf-8"))
    if prev.get("train_canonical_sha256") != canonical_csv_sha256(TRAIN) or prev.get("val_canonical_sha256") != canonical_csv_sha256(VAL):
        raise ValueError("Данные train/val изменились после шага 46: SHA256 не совпали")
    prev_metrics = prev.get("validation_comparison", {})
    if "Baseline CV-selected (exploratory)" not in prev_metrics:
        raise ValueError("Нет сохранённого сравнения CV-selected baseline из шага 46")
    for name, predictions in saved.items():
        actual = metric([r["sentiment"] for r in val],
                        [predictions[r["id"]] for r in val],
                        [r["group_id"] for r in val])
        expected = prev_metrics.get(name)
        if not expected or abs(actual["macro_f1"] - expected.get("macro_f1", -1)) > 1e-9:
            raise ValueError(f"Сравнительные метрики {name} не совпадают с шагом 46")
    if len(GRID) != 12:
        raise AssertionError("Сетка должна содержать 12 комбинаций")
    print("=== ШАГ 47: ПРОВЕРКА ЭКСПЕРИМЕНТА С LinearSVC ===")
    print(f"Train: {len(train)} сообщений / {len(a_groups)} групп")
    print(f"Validation: {len(val)} сообщений / {len(b_groups)} групп")
    print("Пересечений train/val по ID, group_id и нормализованному тексту: 0")
    print("Исходная baseline и сохранённые Qwen-предсказания: сверены")
    print("Результаты шага 46: найдены, хеши train/val совпадают")
    print("12 вариантов LinearSVC, 4 групповых CV-фолда только на train")
    print("Test не читается; существующие модели/предсказания не изменяются")
    return train, val, saved, prev


def run():
    train, val, saved, prev = validate()
    x = [r["text"] for r in train]
    y = [r["sentiment"] for r in train]
    groups = [r["group_id"] for r in train]
    x_val = [r["text"] for r in val]
    y_val = [r["sentiment"] for r in val]
    g_val = [r["group_id"] for r in val]
    cv = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    splits = list(cv.split(x, y, groups))
    for num, (tr, va) in enumerate(splits, 1):
        if ({groups[i] for i in tr} & {groups[i] for i in va}
            or {y[i] for i in va} != set(LABELS)):
            raise ValueError(f"Недопустимое групповое разбиение на фолде {num}")
    trials = []
    print("\n=== StratifiedGroupKFold, подбор на train ===")
    for idx, (ngrams, min_df, c) in enumerate(GRID, 1):
        fold_metrics = []
        started = time.perf_counter()
        for fold_id, (tr, va) in enumerate(splits, 1):
            model = pipeline(ngrams, min_df, c)
            model.fit([x[i] for i in tr], [y[i] for i in tr])
            predicted = model.predict([x[i] for i in va])
            entry = metric([y[i] for i in va], predicted, [groups[i] for i in va])
            entry["fold"] = fold_id
            fold_metrics.append(entry)
        scores = [r["macro_f1"] for r in fold_metrics]
        trial = {
            "trial_id": f"svc_w{ngrams[1]}_min{min_df}_C{c:g}",
            "configuration": {"ngram_range": list(ngrams), "min_df": min_df,
                              "C": c, "max_df": 0.95, "sublinear_tf": True,
                              "max_features": 25000, "max_iter": 20000},
            "fold_metrics": fold_metrics,
            "mean_macro_f1": statistics.mean(scores),
            "std_macro_f1": statistics.stdev(scores),
            "duration_seconds": time.perf_counter() - started,
        }
        trials.append(trial)
        print(f"[{idx:02d}/12] {trial['trial_id']}: CV Macro F1={trial['mean_macro_f1']:.4f} "
              f"±{trial['std_macro_f1']:.4f}")
    ranked = sorted(trials, key=lambda r: (-r["mean_macro_f1"], r["std_macro_f1"], r["trial_id"]))
    best = ranked[0]
    p = best["configuration"]
    svc = pipeline(tuple(p["ngram_range"]), p["min_df"], p["C"])
    svc.fit(x, y)
    pred_svc = list(svc.predict(x_val))
    comparisons = {name: metric(y_val, [pred[r["id"]] for r in val], g_val)
                   for name, pred in saved.items()}
    comparisons["LogReg CV-selected (step 46, exploratory)"] = (
        prev["validation_comparison"]["Baseline CV-selected (exploratory)"])
    comparisons["LinearSVC CV-selected (exploratory)"] = metric(y_val, pred_svc, g_val)
    result = {
        "study": "step47_linear_svc_grouped_cv_comparison",
        "executor": "ML-инженер",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_type": "retrospective_exploratory_after_final_test_was_seen",
        "test_used": False,
        "csv_hash_format": "canonical_json_utf8_v1",
        "train_rows": len(train), "train_groups": len(set(groups)),
        "val_rows": len(val), "val_groups": len(set(g_val)),
        "train_canonical_sha256": canonical_csv_sha256(TRAIN), "val_canonical_sha256": canonical_csv_sha256(VAL),
        "python_version": platform.python_version(), "sklearn_version": sklearn.__version__,
        "cv_method": "StratifiedGroupKFold", "cv_folds": K, "seed": SEED,
        "best_trial_id": best["trial_id"],
        "best_cv_mean_macro_f1": best["mean_macro_f1"],
        "all_trials": trials,
        "validation_comparison": comparisons,
        "previous_lr_cv_best_trial_id": prev.get("best_trial_id"),
        "previous_lr_cv_best_macro_f1": prev.get("best_cv_mean_macro_f1"),
        "no_existing_models_or_data_changed": True,
    }
    DOCS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    with TRIALS.open("w", encoding="utf-8", newline="") as fh:
        columns = ["rank", "trial_id", "ngram_range", "min_df", "C",
                   "cv_mean_macro_f1", "cv_std_macro_f1", "fold_1", "fold_2", "fold_3", "fold_4",
                   "elapsed_sec"]
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for rank, trial in enumerate(ranked, 1):
            pp = trial["configuration"]
            writer.writerow({
                "rank": rank, "trial_id": trial["trial_id"],
                "ngram_range": str(tuple(pp["ngram_range"])), "min_df": pp["min_df"], "C": pp["C"],
                "cv_mean_macro_f1": f"{trial['mean_macro_f1']:.6f}",
                "cv_std_macro_f1": f"{trial['std_macro_f1']:.6f}",
                **{f"fold_{i}": f"{m['macro_f1']:.6f}" for i, m in enumerate(trial["fold_metrics"], 1)},
                "elapsed_sec": f"{trial['duration_seconds']:.3f}",
            })
    with SVC_PREDS.open("w", encoding="utf-8", newline="") as fh:
        columns = ["id", "group_id", "brand", "text", "true_sentiment", "predicted_sentiment", "model"]
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row, prediction in zip(val, pred_svc):
            writer.writerow({"id": row["id"], "group_id": row["group_id"],
                             "brand": row["brand"], "text": row["text"],
                             "true_sentiment": row["sentiment"], "predicted_sentiment": prediction,
                             "model": "LinearSVC_CV_selected"})
    lines = [
        "# Дополнительный этап 2 — сравнение TF-IDF + LinearSVC с другими моделями", "",
        "**Исполнитель: ML-инженер.**", "",
        "## Протокол", "",
        "Для дополнительного независимого алгоритмического варианта выбран **LinearSVC** "
        "(линейный метод опорных векторов) с тем же представлением **TF-IDF**, что у baseline. "
        "Он сравнивается с Logistic Regression и языковой моделью Qwen.", "",
        "Подбор настроек SVC: 12 конфигураций (слова/биграммы, min_df=1/2, C=0.1/1/10) "
        "с 4-fold **StratifiedGroupKFold** на **train**. TF-IDF обучается внутри каждого фолда; "
        "все 5 вариантов одного сценария остаются в одном фолде. "
        "После отбора лучшая конфигурация обучена на всём train только в памяти "
        "и однократно оценена на validation.", "",
        f"Train: **{len(train)} сообщений / {len(set(groups))} групп**; "
        f"validation: **{len(val)} сообщений / {len(set(g_val))} групп**.", "",
        "**Это ретроспективное исследование, выполненное после просмотра исходных результатов test.** "
        "Test не открывается и не используется для подбора. Новая модель не заменяет "
        "рабочую baseline и не объявляется новым финальным победителем.", "",
        "## Групповая кросс-валидация LinearSVC на train", "",
        "| Место | Конфигурация | n-граммы | min_df | C | Средний Macro F1 | SD (4 фолда) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for idx, trial in enumerate(ranked, 1):
        pp = trial["configuration"]
        lines.append(f"| {idx} | `{trial['trial_id']}` | {pp['ngram_range'][0]}–{pp['ngram_range'][1]} | "
                     f"{pp['min_df']} | {pp['C']:g} | {trial['mean_macro_f1']:.4f} | "
                     f"{trial['std_macro_f1']:.4f} |")
    lines.extend([
        "", "## Сравнение на validation (описательная оценка)", "",
        "| Модель | Macro F1 | Accuracy | Macro Precision | Macro Recall | Ошибок |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    ordered_names = ["Original baseline (fixed)", "LogReg CV-selected (step 46, exploratory)",
                     "LinearSVC CV-selected (exploratory)", "Qwen zero-shot (fixed)", "Qwen few-shot (fixed)"]
    for name in ordered_names:
        m = comparisons[name]
        lines.append(f"| {name} | {m['macro_f1']:.4f} | {m['accuracy']:.4f} | "
                     f"{m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['errors']} |")
    lines += [
        "", f"Лучшая конфигурация SVC по CV: **`{best['trial_id']}`** "
        f"(Macro F1 = **{best['mean_macro_f1']:.4f}**, SD = {best['std_macro_f1']:.4f}). "
        f"Для справки, лучший результат Logistic Regression в предыдущем CV-эксперименте: "
        f"**{prev.get('best_cv_mean_macro_f1', float('nan')):.4f}**. "
        "Сравнение значений на validation ограничено малым числом независимых сценариев.", "",
        "## Интерпретация и ограничения", "",
        "1. **LinearSVC — ещё один классификатор**, а не отдельное представление текста: "
        "он использует тот же TF-IDF. Qwen относится к иной архитектуре (LLM).",
        "2. Синтетический набор не репрезентативен для реальных соцсетей; "
        "все сообщения прошли ручную проверку; для 579 исходные метки были видны проверяющему.",
        "3. В validation 36 независимых исходных сценариев, а не 180 полностью независимых примеров.",
        "4. Сравнение проведено ретроспективно после знакомства с исходным test; "
        "результаты нельзя выдавать за новую независимую финальную оценку.",
        "5. Различия в CV и validation могут зависеть от состава групп; "
        "стандартное отклонение по фолдам не является доверительным интервалом.",
        "6. Разработанные в этом исследовании модели в приложение не внедряются: "
        "сохранённые модели, существующие предсказания и итоговые test-метрики не изменены.", "",
        "## Воспроизводимость", "",
        "- Скрипт: `scripts/evaluate_linear_svc.py`.",
        "- Журнал CV: `docs/linear_svc_trials.csv`.",
        "- Метрики и канонические SHA256 train/val: `docs/linear_svc_comparison_results.json`.",
        "- Предсказания LinearSVC на validation: `data/processed/linear_svc_val_predictions.csv`.",
        "- Исходные зафиксированные прогнозы: `data/processed/baseline_val_predictions.csv`, "
        "`qwen_validation_zero_shot_predictions.csv`, `qwen_validation_few_shot_predictions.csv`.", "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n=== ШАГ 47: РЕЗУЛЬТАТЫ СРАВНЕНИЯ ===")
    print(f"Победитель CV LinearSVC: {best['trial_id']} | mean Macro F1={best['mean_macro_f1']:.4f}")
    for name in ordered_names:
        m = comparisons[name]
        print(f"Validation | {name}: Macro F1={m['macro_f1']:.4f}; ошибок={m['errors']}")
    print(f"Отчёт: {REPORT.relative_to(ROOT)}")
    print(f"Эксперименты: {TRIALS.relative_to(ROOT)}")
    print(f"Метрики: {RESULTS.relative_to(ROOT)}")
    print(f"Предсказания SVC: {SVC_PREDS.relative_to(ROOT)}")
    print("Исходный test, модели и существующие прогнозы НЕ изменены")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Проверить файлы, соответствие и hashes")
    group.add_argument("--run", action="store_true", help="Провести групповой CV, сравнить и создать отчёт")
    args = parser.parse_args()
    validate() if args.check else run()


if __name__ == "__main__":
    main()
