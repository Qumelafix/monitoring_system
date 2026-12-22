#!/usr/bin/env python3
"""Interpret the frozen TF-IDF + Logistic Regression baseline (no training).

Usage from repository root (with the project's .venv active):
    python scripts/analyze_baseline_interpretability.py --check
    python scripts/analyze_baseline_interpretability.py --run

Reads:
    models/baseline_tfidf_lr.joblib
    data/processed/val.csv
    data/processed/baseline_val_predictions.csv

Writes only with --run:
    docs/baseline_interpretability_report.md
    docs/baseline_interpretability_stats.json

The pipeline, source data, saved predictions and final test metrics remain unchanged.
Do not load untrusted joblib/pickle files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import joblib
    import numpy as np
    import sklearn
except ImportError as exc:
    raise SystemExit(
        f"Не найдена зависимость: {exc}. Активируйте .venv и установите scikit-learn, numpy, joblib."
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/baseline_tfidf_lr.joblib"
VAL = ROOT / "data/processed/val.csv"
PRED = ROOT / "data/processed/baseline_val_predictions.csv"
REPORT = ROOT / "docs/baseline_interpretability_report.md"
STATS = ROOT / "docs/baseline_interpretability_stats.json"
LABELS = ("negative", "neutral", "positive")
TOP_GLOBAL = 12
TOP_LOCAL = 5
MAX_CASES = 10


def load_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Не найден файл: {path.relative_to(ROOT)}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В {path.name} отсутствуют колонки: {sorted(missing)}")
        rows = list(reader)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Повторяющиеся id в {path.name}")
    return rows


def sanitize(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").replace("\r", " ").strip()


def number(value: float) -> float:
    return round(float(value), 6)


def inspect():
    val = load_csv(VAL, {"id", "group_id", "brand", "text", "sentiment", "split"})

    # Проверяем, что модель и validation соответствуют сохранённым метрикам.
    fields = list(val[0])
    content = [fields, [[row[field] for field in fields] for row in val]]
    payload = json.dumps(
        content, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    validation_hash = hashlib.sha256(payload).hexdigest()

    passport = json.loads(
        (ROOT / "docs/dataset_passport.json").read_text(encoding="utf-8")
    )
    baseline_metrics = json.loads(
        (ROOT / "docs/baseline_val_metrics.json").read_text(encoding="utf-8")
    )

    if validation_hash != passport["canonical_sha256"]["val.csv"]:
        raise ValueError("Validation не совпадает с паспортом датасета.")

    if validation_hash != baseline_metrics["canonical_input_sha256"]["validation"]:
        raise ValueError("Метрики baseline относятся к другой validation.")

    model_hash = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if model_hash != baseline_metrics["model_sha256"]:
        raise ValueError("Модель baseline не совпадает с сохранёнными метриками.")
    pred = load_csv(
        PRED, {"id", "group_id", "brand", "text", "true_sentiment", "predicted_sentiment"}
    )
    if len(val) != 180 or len(pred) != 180:
        raise ValueError(f"Ожидалось 180 строк в val и прогнозах, сейчас {len(val)} / {len(pred)}")
    indexed = {r["id"]: r for r in val}
    if set(indexed) != {r["id"] for r in pred}:
        raise ValueError("Списки id val и baseline_val_predictions не совпадают")
    for r in pred:
        source = indexed[r["id"]]
        for a, b in (
            ("text", "text"), ("brand", "brand"),
            ("group_id", "group_id"), ("true_sentiment", "sentiment")
        ):
            if r[a] != source[b]:
                raise ValueError(f"Несоответствие {r['id']}: {a} != {b}")
        if source["split"] != "val":
            raise ValueError(f"Неверный split у {r['id']}")
        if r["true_sentiment"] not in LABELS or r["predicted_sentiment"] not in LABELS:
            raise ValueError(f"Неизвестная метка в строке {r['id']}")

    if not MODEL.is_file():
        raise ValueError(f"Не найден файл модели: {MODEL.relative_to(ROOT)}")
    model = joblib.load(MODEL)  # Must be a trusted artifact from your own project.
    try:
        tfidf = model.named_steps["tfidf"]
        clf = model.named_steps["classifier"]
        features = tfidf.get_feature_names_out()
        weights = np.asarray(clf.coef_, dtype=float)
        bias = np.asarray(clf.intercept_, dtype=float)
        classes = [str(c) for c in clf.classes_]
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Сохранённая модель не соответствует Pipeline(tfidf, classifier)") from exc
    if sorted(classes) != sorted(LABELS):
        raise ValueError(f"Ожидались классы {LABELS}; получены {classes}")
    if weights.shape != (3, len(features)) or bias.shape != (3,):
        raise ValueError(f"Неожиданная форма коэффициентов: {weights.shape}, {bias.shape}")
    X = tfidf.transform([r["text"] for r in pred])
    scores = np.asarray(clf.decision_function(X), dtype=float)
    if scores.shape != (len(pred), 3):
        raise ValueError(f"Неожиданная форма decision_function: {scores.shape}")
    calculated = [classes[int(i)] for i in np.argmax(scores, axis=1)]
    mismatches = [r["id"] for r, expected in zip(pred, calculated) if r["predicted_sentiment"] != expected]
    if mismatches:
        raise ValueError(
            "Сохранённая модель не воспроизводит baseline_val_predictions.csv! "
            f"Несовпадения ({len(mismatches)}): {mismatches[:10]}. "
            "Ничего не перезаписывайте: проверьте версии модели/предсказаний."
        )
    return pred, model, tfidf, clf, X, scores, features, weights, bias, classes


def choose_errors(pred: list[dict[str, str]], max_cases: int) -> list[int]:
    errors = [i for i, r in enumerate(pred) if r["true_sentiment"] != r["predicted_sentiment"]]
    buckets: dict[str, list[int]] = {k: [] for k in LABELS}
    for i in errors:
        buckets[pred[i]["true_sentiment"]].append(i)
    # Все сообщения проверены; порядок внутри класса определяется по ID.
    for label in LABELS:
        buckets[label].sort(key=lambda i: pred[i]["id"])
    used_groups: set[str] = set()
    selection: list[int] = []
    # Round robin among truth labels and favor distinct scenarios.
    while len(selection) < max_cases:
        progressed = False
        for label in LABELS:
            available = next((i for i in buckets[label] if pred[i]["group_id"] not in used_groups), None)
            if available is None:
                continue
            selection.append(available)
            used_groups.add(pred[available]["group_id"])
            buckets[label].remove(available)
            progressed = True
            if len(selection) == max_cases:
                break
        if not progressed:
            break
    return selection


def top_features(features, weights, classes):
    result = {}
    for class_idx, label in enumerate(classes):
        w = weights[class_idx]
        largest = np.argsort(w)[::-1][:TOP_GLOBAL]
        smallest = np.argsort(w)[:TOP_GLOBAL]
        result[label] = {
            "positive": [{"ngram": str(features[j]), "coefficient": number(w[j])} for j in largest],
            "negative": [{"ngram": str(features[j]), "coefficient": number(w[j])} for j in smallest],
        }
    return result


def case_explanation(i, pred, X, scores, features, weights, bias, classes):
    row = pred[i]
    predicted, truth = row["predicted_sentiment"], row["true_sentiment"]
    p, t = classes.index(predicted), classes.index(truth)
    feature_ids = X.getrow(i).indices
    tfidf_vals = X.getrow(i).data
    contrasts = tfidf_vals * (weights[p, feature_ids] - weights[t, feature_ids])
    favor_pred_idx = np.argsort(contrasts)[::-1]
    favor_truth_idx = np.argsort(contrasts)

    def selected(order, check_sign: int):
        out = []
        for j in order:
            delta = float(contrasts[j])
            if (check_sign == 1 and delta <= 1e-12) or (check_sign == -1 and delta >= -1e-12):
                continue
            out.append({
                "ngram": str(features[feature_ids[j]]),
                "tfidf": number(tfidf_vals[j]),
                "margin_contribution": number(delta),
            })
            if len(out) == TOP_LOCAL:
                break
        return out

    score_margin = float(scores[i, p] - scores[i, t])
    bias_diff = float(bias[p] - bias[t])
    contribution_sum = float(np.sum(contrasts))
    if not math.isclose(score_margin, bias_diff + contribution_sum, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"Ошибка декомпозиции score margin для {row['id']}")
    return {
        "id": row["id"], "group_id": row["group_id"],
        "brand": row["brand"], "review_method": row.get("review_method", ""),
        "text": row["text"], "truth": truth, "predicted": predicted,
        "predicted_vs_true_margin": number(score_margin),
        "intercept_margin": number(bias_diff),
        "sum_feature_margin": number(contribution_sum),
        "active_ngrams": int(len(feature_ids)),
        "favor_predicted": selected(favor_pred_idx, 1),
        "favor_truth": selected(favor_truth_idx, -1),
    }


def create_report(data, classes, n_features, version):
    rows = [
        "# Дополнительный этап 1 — интерпретация решений baseline",
        "",
        "**Исполнитель: ML-инженер.** Метод: точная декомпозиция линейной модели TF-IDF + Logistic Regression.",
        "",
        "## Постановка исследования",
        "",
        "- Анализируется **ранее обученная и сохранённая** baseline, без переобучения и изменения гиперпараметров.",
        "- Источник локальных объяснений — **валидационная выборка**, а не финальная test.",
        "- Сохранённые предсказания перепроверены: модель воспроизводит все 180 предсказаний val без несовпадений.",
        f"- Размер словаря TF-IDF: **{n_features}** признаков; использованы слова и биграммы.",
        "- Представлены глобальные коэффициенты по каждому классу и локальные объяснения **10 ошибок из разных исходных сценариев** (или меньше, если уникальных сценариев с ошибками недостаточно).",
        f"- Версия scikit-learn, используемая при объяснении: `{version}`.",
        "",
        "## Как устроено объяснение",
        "",
        "Для класса `c` модель вычисляет линейный балл `score(c) = intercept(c) + Σ TF-IDF(j) × coef(c,j)` и выбирает класс с максимальным баллом.",
        "Положительный коэффициент признака усиливает балл **конкретного класса относительно его отсутствия**, но сам по себе не доказывает положительной эмоциональной окраски слова.",
        "Для ошибочного примера вычисляется точная разность `score(predicted) − score(true)`: положительный вклад признака склоняет решение к ошибочному классу, отрицательный — к истинному.",
        "Сумма вкладов признаков и разности свободных членов равна разности баллов. Числа округлены только при отображении.",
        "",
        "## Глобальные коэффициенты модели",
        "",
    ]
    for label in classes:
        rows += [f"### Класс `{label}`", "", "**Признаки с наибольшими положительными коэффициентами:**", "",
                 "| Слово/биграмма | Коэффициент |", "|---|---:|"]
        rows += [f"| {sanitize(entry['ngram'])} | {entry['coefficient']:+.4f} |"
                 for entry in data["global_features"][label]["positive"]]
        rows += ["", "**Признаки с наиболее отрицательными коэффициентами для этого класса:**", "",
                 "| Слово/биграмма | Коэффициент |", "|---|---:|"]
        rows += [f"| {sanitize(entry['ngram'])} | {entry['coefficient']:+.4f} |"
                 for entry in data["global_features"][label]["negative"]]
        rows.append("")

    rows += [
        "## Локальная интерпретация ошибок на validation",
        "",
        f"Всего ошибок: **{data['validation']['errors']}** из 180; затронуто сценариев: **{data['validation']['error_groups']}**. Ниже разобраны **{len(data['cases'])}** ошибок из разных сценариев.",
        "",
    ]
    for idx, case in enumerate(data["cases"], 1):
        rows += [
            f"### {idx}. `{case['id']}` — {sanitize(case['brand'])}", "",
            f"- Эталон: `{case['truth']}`; предсказание: `{case['predicted']}`; исторический метод первичной проверки: `{case['review_method']}`.",
            f"- Текст: {sanitize(case['text'])}",
            f"- Разница баллов ошибочного и истинного классов: **{case['predicted_vs_true_margin']:+.4f}**; вклад свободных членов: {case['intercept_margin']:+.4f}; суммарный вклад n-грамм: {case['sum_feature_margin']:+.4f}.",
            "",
            "| Признаки в тексте, склоняющие к ошибочному ответу | Вклад в разницу баллов |",
            "|---|---:|",
        ]
        if case["favor_predicted"]:
            rows += [f"| {sanitize(e['ngram'])} | {e['margin_contribution']:+.4f} |" for e in case["favor_predicted"]]
        else:
            rows.append("| Нет положительных вкладов среди активных n-грамм | — |")
        rows += ["", "| Признаки в тексте, поддерживающие истинную метку | Вклад в разницу баллов |",
                 "|---|---:|"]
        if case["favor_truth"]:
            rows += [f"| {sanitize(e['ngram'])} | {e['margin_contribution']:+.4f} |" for e in case["favor_truth"]]
        else:
            rows.append("| Нет отрицательных вкладов среди активных n-грамм | — |")
        rows.append("")

    rows += [
        "## Выводы и ограничения",
        "",
        "1. Коэффициенты и вклады TF-IDF позволяют **в точности разложить линейный балл** baseline, но не являются причинным объяснением реакции человека на текст.",
        "2. Слова и биграммы могут быть связаны с конкретной темой, продуктом или брендом, а не с тональностью. Не следует считать их самостоятельными правилами классификации.",
        "3. TF-IDF + Logistic Regression не моделирует надёжно дискурс, иронию и итоговую оценку при противопоставлении; локальные вклады позволяют проверить отдельные гипотезы, но не доказывают причину каждой ошибки.",
        "4. Анализ ограничен синтетическими сообщениями. Пять вариантов одного исходного сценария зависимы, поэтому выбираются ошибки из разных `group_id`.",
        "5. Все сообщения прошли ручную проверку; при последующем подтверждении 579 сообщений исходные метки были видны. Спорные примеры нельзя выборочно перемечать на основании объяснений модели.",
        "6. В этом анализе test не читается; его ошибки уже изучались ранее. Объяснения validation служат диагностикой сохранённого классификатора. Метки, промпты и модель этим анализом не изменяются.",
        "",
        "## Артефакты воспроизводимости",
        "",
        "- Скрипт: `scripts/analyze_baseline_interpretability.py`.",
        "- Машиночитаемая статистика: `docs/baseline_interpretability_stats.json`.",
        "- Исходная модель: `models/baseline_tfidf_lr.joblib`.",
        "- Валидационные предсказания: `data/processed/baseline_val_predictions.csv`.",
        "",
    ]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description="Объяснить зафиксированную baseline без переобучения")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check", action="store_true", help="Проверить входные файлы и воспроизводимость")
    choice.add_argument("--run", action="store_true", help="Сформировать отчёт и статистику")
    args = parser.parse_args()
    pred, model, tfidf, clf, X, scores, features, weights, bias, classes = inspect()
    errors = [r for r in pred if r["true_sentiment"] != r["predicted_sentiment"]]
    error_groups = len({r["group_id"] for r in errors})
    print("=== ИНТЕРПРЕТАЦИЯ BASELINE — ПРОВЕРКА ===")
    print(f"Валидация: {len(pred)} сообщений, {len({r['group_id'] for r in pred})} сценариев")
    print(f"Ошибок: {len(errors)}; сценариев с ошибками: {error_groups}")
    print(f"Признаков TF-IDF: {len(features)}; классы: {', '.join(classes)}")
    print("Воспроизводимость сохранённых предсказаний: 180/180 совпадений")
    print("Модель не переобучалась; test не загружался.")
    if args.check:
        print("Проверка завершена, файлы не изменены.")
        return

    indexes = choose_errors(pred, MAX_CASES)
    data = {
        "experiment": "frozen_baseline_tfidf_logreg_interpretability",
        "role": "ML-инженер",
        "input_model": str(MODEL.relative_to(ROOT)),
        "input_model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "input_predictions": str(PRED.relative_to(ROOT)),
        "sample": "validation_only",
        "methods": ["global_class_coefficients", "local_exact_class_score_difference"],
        "features": int(len(features)),
        "classes": classes,
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__},
        "validation": {"n": len(pred), "groups": len({r["group_id"] for r in pred}),
                       "errors": len(errors), "error_groups": error_groups,
                       "reproduced_predictions": len(pred)},
        "global_features": top_features(features, weights, classes),
        "cases": [case_explanation(i, pred, X, scores, features, weights, bias, classes) for i in indexes],
        "no_retraining": True,
        "test_not_read": True,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    STATS.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(create_report(data, classes, len(features), sklearn.__version__), encoding="utf-8")
    STATS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Разобрано разных сценариев: {len(indexes)}")
    print(f"Отчёт: {REPORT.relative_to(ROOT)}")
    print(f"Статистика: {STATS.relative_to(ROOT)}")
    print("Модели, метки, train/val/test и предсказания НЕ изменены.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Ошибка: {exc}") from exc
