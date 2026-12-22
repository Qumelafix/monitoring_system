#!/usr/bin/env python3
"""Additional stage 2: reproducible, group-aware baseline hyperparameter study.

Run from repository root:
    python scripts/run_baseline_hyperparameter_study.py --check
    python scripts/run_baseline_hyperparameter_study.py --run

Inputs (read-only):
    data/processed/train.csv, data/processed/val.csv
    models/baseline_tfidf_lr.joblib
    data/processed/baseline_val_predictions.csv
    data/processed/qwen_validation_zero_shot_predictions.csv
    data/processed/qwen_validation_few_shot_predictions.csv

Outputs:
    docs/baseline_hyperparameters_report.md
    docs/baseline_hyperparameters_results.json
    docs/baseline_hyperparameters_trials.csv

Only TRAIN is used for selecting hyperparameters via grouped cross-validation.
VAL is used once for an exploratory comparison of the selected configuration.
TEST is never read. No existing models, predictions, or datasets are overwritten.

IMPORTANT: This is a retrospective study performed AFTER the original test
results were viewed. It must NOT be presented as a new, independently tested
final model or as an unbiased prospective model-selection protocol.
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
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import joblib
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
except ImportError as exc:
    raise SystemExit("Нет зависимости. В активированной .venv установите: pip install scikit-learn joblib") from exc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
TRAIN = DATA / "train.csv"
VAL = DATA / "val.csv"
MODEL = ROOT / "models" / "baseline_tfidf_lr.joblib"
SAVED = {
    "Original baseline (fixed)": (DATA / "baseline_val_predictions.csv", "predicted_sentiment"),
    "Qwen zero-shot (fixed)": (DATA / "qwen_validation_zero_shot_predictions.csv", "prediction"),
    "Qwen few-shot (fixed)": (DATA / "qwen_validation_few_shot_predictions.csv", "prediction"),
}
REPORT = DOCS / "baseline_hyperparameters_report.md"
JSON_OUT = DOCS / "baseline_hyperparameters_results.json"
CSV_OUT = DOCS / "baseline_hyperparameters_trials.csv"
LABELS = ("negative", "neutral", "positive")
SEED = 42
FOLDS = 4
# Предзаданный диапазон: два способа построить словарь, два min_df и три C.
# Исходная baseline (1,2), min_df=2, C=1.0 входит в решётку.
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




def read_data(path: Path, split: str, rows_expected: int):
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"id", "text", "sentiment", "group_id", "brand", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Недостаточно столбцов в {path.name}: {required - set(reader.fieldnames or [])}")
        rows = list(reader)
    if len(rows) != rows_expected:
        raise ValueError(f"Ожидалось {rows_expected} записей в {path.name}, получено {len(rows)}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Повтор ID в {path.name}")
    if any(r["split"] != split or not r["text"].strip() or not r["group_id"].strip()
           or r["sentiment"] not in LABELS or not r["brand"].strip() for r in rows):
        raise ValueError(f"Некорректные данные в {path.name}")
    sizes = Counter(r["group_id"] for r in rows)
    if any(size != 5 for size in sizes.values()):
        raise ValueError(f"Не все группы в {path.name} состоят из 5 вариантов")
    return rows


def read_predictions(path: Path, pred_key: str, val_by_id: dict):
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"id", "group_id", "brand", "text", "true_sentiment", pred_key}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Недостаточно столбцов: {path.name}")
        rows = list(reader)
    if len(rows) != len(val_by_id) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Несовпадение числа строк/ID в {path.name}")
    result = {r["id"]: r for r in rows}
    if set(result) != set(val_by_id):
        raise ValueError(f"Не совпали ID с val.csv в {path.name}")
    for ident, row in result.items():
        orig = val_by_id[ident]
        for key in ("text", "brand", "group_id"):
            if row[key] != orig[key]:
                raise ValueError(f"Несовпадение {key} для {ident} в {path.name}")
        if row["true_sentiment"] != orig["sentiment"] or row[pred_key] not in LABELS:
            raise ValueError(f"Некорректная метка для {ident} в {path.name}")
    return {ident: result[ident][pred_key] for ident in val_by_id}


def metrics(truth, predicted, n_groups: int):
    truth, predicted = list(truth), list(predicted)
    return {
        "n": len(truth),
        "groups": n_groups,
        "errors": sum(a != b for a, b in zip(truth, predicted)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_precision": float(precision_score(truth, predicted, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(truth, predicted, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(truth, predicted, labels=LABELS, average="macro", zero_division=0)),
    }


def make_pipeline(ngram_range, min_df, c):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=ngram_range, min_df=min_df,
            max_df=0.95, sublinear_tf=True, max_features=25000,
        )),
        ("classifier", LogisticRegression(
            C=c, max_iter=1000, solver="lbfgs", random_state=SEED,
        )),
    ])


def check_inputs():
    verify_context(MODEL)
    train = read_data(TRAIN, "train", 840)
    val = read_data(VAL, "val", 180)
    ids_train = {r["id"] for r in train}
    ids_val = {r["id"] for r in val}
    groups_train = {r["group_id"] for r in train}
    groups_val = {r["group_id"] for r in val}
    normalize = lambda s: re.sub(r"\s+", " ", s.casefold()).strip()
    if ids_train & ids_val or groups_train & groups_val:
        raise ValueError("Обнаружено пересечение ID или group_id между train и validation")
    if {normalize(r["text"]) for r in train} & {normalize(r["text"]) for r in val}:
        raise ValueError("Обнаружено точное совпадение нормализованных текстов между train и validation")
    val_by_id = {r["id"]: r for r in val}
    saved_preds = {name: read_predictions(path, col, val_by_id)
                   for name, (path, col) in SAVED.items()}
    if not MODEL.is_file():
        raise FileNotFoundError(f"Отсутствует {MODEL.relative_to(ROOT)}")
    fixed_model = joblib.load(MODEL)  # Доверенная модель собственного репозитория.
    actual = list(fixed_model.predict([r["text"] for r in val]))
    expected = [saved_preds["Original baseline (fixed)"][r["id"]] for r in val]
    if actual != expected:
        mismatches = sum(a != b for a, b in zip(actual, expected))
        raise ValueError(f"Сохранённая baseline не воспроизводит {mismatches} предсказаний validation")
    if len(GRID) != 12:
        raise AssertionError("Некорректная зафиксированная сетка гиперпараметров")
    print("=== ПРОВЕРКА СРАВНИТЕЛЬНОГО ЭКСПЕРИМЕНТА ===")
    print(f"Train: {len(train)} сообщений / {len(groups_train)} групп")
    print(f"Validation: {len(val)} сообщений / {len(groups_val)} групп")
    print("Пересечений train/val по ID, группам и нормализованному тексту: 0")
    print("Сохранённая baseline: предсказания validation воспроизведены 180/180")
    print("Сравнение: исходная baseline + Qwen zero-shot + Qwen few-shot + CV-вариант baseline")
    print("Поиск: 12 комбинаций, 4 групповых CV-разбиения только на train")
    print("Финальный test не читается; существующие модели и предсказания не перезаписываются")
    return train, val, saved_preds


def run():
    train, val, saved_preds = check_inputs()
    x = [r["text"] for r in train]
    y = [r["sentiment"] for r in train]
    groups = [r["group_id"] for r in train]
    x_val = [r["text"] for r in val]
    y_val = [r["sentiment"] for r in val]
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = list(cv.split(x, y, groups))
    # Независимость групп и наличие классов в каждом фолде.
    for fold_idx, (idx_train, idx_valid) in enumerate(splits, 1):
        group_a = {groups[i] for i in idx_train}
        group_b = {groups[i] for i in idx_valid}
        if group_a & group_b or set(y[i] for i in idx_valid) != set(LABELS):
            raise ValueError(f"Неправильный групповой CV split #{fold_idx}")
    group_count = len(set(groups))
    result_trials = []
    print("\n=== ГРУППОВАЯ КРОСС-ВАЛИДАЦИЯ НА TRAIN ===")
    for seq, (ngram_range, min_df, c) in enumerate(GRID, 1):
        config = {"ngram_range": list(ngram_range), "min_df": min_df, "C": c,
                  "tfidf_max_df": 0.95, "tfidf_max_features": 25000, "sublinear_tf": True}
        fold_scores = []
        start = time.perf_counter()
        for fold_idx, (idx_train, idx_valid) in enumerate(splits, 1):
            pipeline = make_pipeline(ngram_range, min_df, c)
            pipeline.fit([x[i] for i in idx_train], [y[i] for i in idx_train])
            predicted = pipeline.predict([x[i] for i in idx_valid])
            score = metrics([y[i] for i in idx_valid], predicted,
                            len({groups[i] for i in idx_valid}))
            score["fold"] = fold_idx
            fold_scores.append(score)
        vals = [s["macro_f1"] for s in fold_scores]
        trial = {
            "trial_id": f"w{ngram_range[1]}_min{min_df}_C{c:g}",
            "configuration": config,
            "fold_scores": fold_scores,
            "mean_macro_f1": statistics.mean(vals),
            "std_macro_f1": statistics.stdev(vals),
            "duration_seconds": time.perf_counter() - start,
            "is_original_baseline_config": ngram_range == (1, 2) and min_df == 2 and c == 1.0,
        }
        result_trials.append(trial)
        print(f"[{seq:02d}/12] {trial['trial_id']}: CV Macro F1={trial['mean_macro_f1']:.4f} "
              f"±{trial['std_macro_f1']:.4f}")
    ranking = sorted(result_trials, key=lambda t: (-t["mean_macro_f1"], t["std_macro_f1"], t["trial_id"]))
    winner = ranking[0]
    cfg = winner["configuration"]
    selected = make_pipeline(tuple(cfg["ngram_range"]), cfg["min_df"], cfg["C"])
    selected.fit(x, y)
    new_preds = list(selected.predict(x_val))
    val_count_groups = len({r["group_id"] for r in val})
    validation_comparison = {name: metrics(y_val,
        [preds[r["id"]] for r in val], val_count_groups)
        for name, preds in saved_preds.items()}
    validation_comparison["Baseline CV-selected (exploratory)"] = metrics(
        y_val, new_preds, val_count_groups)
    orig_cv = next(t for t in result_trials if t["is_original_baseline_config"])
    payload = {
        "title": "Дополнительный этап 2: подбор гиперпараметров baseline",
        "executor": "ML-инженер",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_type": "retrospective_exploratory_after_original_test_was_viewed",
        "model_unchanged_in_repository": True,
        "test_used": False,
        "csv_hash_format": "canonical_json_utf8_v1",
        "selection_source": "StratifiedGroupKFold on train only",
        "validation_source": "val.csv for one-time descriptive comparison",
        "random_seed": SEED,
        "cv_folds": FOLDS,
        "cv_train_groups": group_count,
        "train_rows": len(train),
        "val_rows": len(val),
        "train_canonical_sha256": canonical_csv_sha256(TRAIN),
        "val_canonical_sha256": canonical_csv_sha256(VAL),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "best_trial_id": winner["trial_id"],
        "original_baseline_cv_mean_macro_f1": orig_cv["mean_macro_f1"],
        "best_cv_mean_macro_f1": winner["mean_macro_f1"],
        "all_trials": result_trials,
        "validation_comparison": validation_comparison,
        "notes": [
            "12 вариантов (word 1/1-2 grams × min_df 1/2 × C 0.1/1/10), остальные параметры фиксированы.",
            "Во всех folds TF-IDF обучается исключительно на соответствующей тренировочной части; группы не пересекаются.",
            "Значения mean±std основаны на четырёх CV-folds, а не на независимых испытаниях на реальных соцсетях.",
            "Новые гиперпараметры выбраны только по group-aware CV на train.",
            "Validation использована только для описательного сравнения после выбора по CV.",
            "Это ретроспективный эксперимент после просмотра оригинальных test-результатов; новой независимой test-оценки нет.",
            "Текущая baseline и Qwen, входные CSV и зафиксированные метрики не изменены.",
        ],
    }
    DOCS.mkdir(parents=True, exist_ok=True)
    with JSON_OUT.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as file:
        fields = ["rank", "trial_id", "ngram_range", "min_df", "C", "baseline_original",
                  "cv_mean_macro_f1", "cv_std_macro_f1", "fold_1", "fold_2", "fold_3", "fold_4", "elapsed_sec"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rank, trial in enumerate(ranking, 1):
            p = trial["configuration"]
            writer.writerow({
                "rank": rank, "trial_id": trial["trial_id"],
                "ngram_range": str(p["ngram_range"]), "min_df": p["min_df"], "C": p["C"],
                "baseline_original": int(trial["is_original_baseline_config"]),
                "cv_mean_macro_f1": f"{trial['mean_macro_f1']:.6f}",
                "cv_std_macro_f1": f"{trial['std_macro_f1']:.6f}",
                **{f"fold_{i}": f"{s['macro_f1']:.6f}" for i, s in enumerate(trial["fold_scores"], 1)},
                "elapsed_sec": f"{trial['duration_seconds']:.3f}",
            })
    lines = [
        "# Дополнительный этап 2 — подбор гиперпараметров и сравнительный эксперимент", "",
        "**Исполнитель: ML-инженер.**", "",
        "## Цель и протокол", "",
        "Эксперимент сравнивает 12 конфигураций TF-IDF + Logistic Regression. "
        "Параметры подбираются на `train.csv` по **4-fold StratifiedGroupKFold** "
        "с группировкой по `group_id`. Текстовые признаки TF-IDF обучаются отдельно "
        "в каждом тренировочном фолде, чтобы исключить утечку данных.", "",
        "Настраиваются: диапазон словесных n-грамм `(1,1)`/`(1,2)`, `min_df` = `1`/`2`, "
        "регуляризация `C` = `0.1`/`1.0`/`10.0`. "
        "Зафиксированы `max_df=0.95`, `sublinear_tf=True`, `max_features=25000`, "
        "`solver=lbfgs`, `max_iter=1000`, `random_state=42`. "
        "Исходная baseline включена в сетку как контрольный вариант.", "",
        f"Обучающих сообщений: **{len(train)}**, независимых групп: **{group_count}**; "
        f"validation: **{len(val)}** сообщений, **{val_count_groups}** групп. "
        "Подбор конфигурации не использовал validation и test.", "",
        "**Важно:** эксперимент выполнен ретроспективно, когда оригинальные результаты test "
        "уже были известны. Он показывает процедуру подбора и свойства вариантов, "
        "но **не является новой независимой финальной оценкой**. Сохранённая baseline "
        "в системе не заменяется.", "",
        "## Результаты групповой кросс-валидации на train", "",
        "| Место | Вариант | n-граммы | min_df | C | Macro F1 среднее | SD по 4 фолдам | Статус |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for i, trial in enumerate(ranking, 1):
        p = trial["configuration"]
        status = ", ".join(s for flag, s in ((i == 1, "лучший CV"),
                         (trial["is_original_baseline_config"], "исходная baseline")) if flag) or "—"
        lines.append(f"| {i} | `{trial['trial_id']}` | {p['ngram_range'][0]}–{p['ngram_range'][1]} | "
                     f"{p['min_df']} | {p['C']:g} | {trial['mean_macro_f1']:.4f} | "
                     f"{trial['std_macro_f1']:.4f} | {status} |")
    lines += [
        "", "## Однократное описательное сравнение на validation", "",
        "Конфигурация CV-победителя после отбора переобучена на **всём train** только в памяти "
        "и оценена на **той же validation**, где ранее сравнивались исходная baseline, "
        "Qwen zero-shot и Qwen few-shot. Предыдущие прогнозы этих трёх моделей "
        "прочитаны из неизменённых CSV.", "",
        "| Вариант | Macro F1 | Accuracy | Macro Precision | Macro Recall | Ошибок |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, entry in validation_comparison.items():
        lines.append(f"| {name} | {entry['macro_f1']:.4f} | {entry['accuracy']:.4f} | "
                     f"{entry['macro_precision']:.4f} | {entry['macro_recall']:.4f} | {entry['errors']} |")
    diff = validation_comparison["Baseline CV-selected (exploratory)"]["macro_f1"] - validation_comparison["Original baseline (fixed)"]["macro_f1"]
    lines += [
        "", f"Победитель CV: **`{winner['trial_id']}`** "
        f"(средняя Macro F1 = **{winner['mean_macro_f1']:.4f}**, SD = {winner['std_macro_f1']:.4f}). "
        f"Исходная конфигурация на CV: **{orig_cv['mean_macro_f1']:.4f}**. "
        f"Разница по Macro F1 на validation между CV-победителем и исходной baseline: **{diff:+.4f}**.", "",
        "## Ограничения и требования к воспроизводимости", "",
        "1. Данные синтетические и не репрезентативны для реальных соцсетей.",
        "2. Во всех вычислениях учитывается группировка пяти вариантов одного сценария; "
        "это предотвращает пересечение сценариев между CV-folds.",
        "3. 168 тренировочных групп и только 36 отдельных сценариев на validation "
        "ограничивают устойчивость сравнений; SD не является доверительным интервалом.",
        "4. Параметры обученной для эксперимента модели не сохранялись; "
        "исходный `models/baseline_tfidf_lr.joblib` не изменён.",
        "5. Нельзя заявлять о новом тестовом улучшении: оригинальный test был ранее просмотрен, "
        "а этот эксперимент к нему не обращался и не пересчитывал финальные метрики.",
        "6. Все сообщения прошли ручную проверку; для 579 исходные метки были видны проверяющему.",
        "7. При близких результатах конфигураций различия могут объясняться составом CV-folds; "
        "ранжирование описательное и не доказывает универсального превосходства.", "",
        "## Артефакты", "",
        "- Скрипт: `scripts/run_baseline_hyperparameter_study.py`.",
        "- Полный список конфигураций, баллы всех фолдов, времена: `docs/baseline_hyperparameters_trials.csv`.",
        "- Структурированные метрики, сведения об окружении, канонические SHA256 train/val: "
        "`docs/baseline_hyperparameters_results.json`.",
        "- Зафиксированные предсказания: `data/processed/baseline_val_predictions.csv`, "
        "`qwen_validation_zero_shot_predictions.csv`, `qwen_validation_few_shot_predictions.csv`.", "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n=== РЕЗУЛЬТАТЫ ДОПОЛНИТЕЛЬНОГО ЭТАПА 2 ===")
    print(f"Лучший вариант CV: {winner['trial_id']}, mean Macro F1={winner['mean_macro_f1']:.4f}")
    for name, result in validation_comparison.items():
        print(f"Validation | {name}: F1={result['macro_f1']:.4f}, ошибок={result['errors']}")
    print(f"Отчёт: {REPORT.relative_to(ROOT)}")
    print(f"Таблица экспериментов: {CSV_OUT.relative_to(ROOT)}")
    print(f"Детальные результаты: {JSON_OUT.relative_to(ROOT)}")
    print("Существующие файлы моделей/предсказаний и финальные test-метрики не изменены.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Проверить входные данные и фиксированные прогнозы")
    action.add_argument("--run", action="store_true", help="Провести подбор параметров и сформировать отчёт")
    args = parser.parse_args()
    if args.check:
        check_inputs()
    else:
        run()


if __name__ == "__main__":
    main()
