"""Audit synthetic Russian brand sentiment dataset and prepare a human-review queue.

Input: data/raw/synthetic_brand_reviews_draft_v2.csv
Outputs: docs/dataset_audit_report.json, data/processed/dataset_review_queue.csv

Run from the root of monitoring_system:
  python3 scripts/audit_draft_1200.py

This does NOT change the dataset or its human review statuses. Warnings are
heuristics only: they never automatically rewrite a sentiment label.
"""

import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError as exc:
    raise SystemExit("Нужен scikit-learn. Установите: python3 -m pip install scikit-learn") from exc

SOURCE = Path("data/raw/synthetic_brand_reviews_draft_v2.csv")
REPORT = Path("docs/dataset_audit_report.json")
QUEUE = Path("data/processed/dataset_review_queue.csv")
BRANDS = ("Apple", "Samsung", "Xiaomi", "Huawei")
LABELS = ("positive", "neutral", "negative")
REQUIRED = {
    "id", "created_at", "source", "brand", "text", "sentiment",
    "group_id", "scenario_type", "variant_index", "review_status",
    "generation_model",
}
NEUTRAL_HINTS = re.compile(
    r"(?i)\b(?:ура|здорово|отлично|круто|прекрасно|классно|спасибо|"
    r"неплох\w*|приятно|удобно|очень полезн\w*|восторг\w*|"
    r"разочарован\w*|ужасн\w*|бесит|отвратительн\w*|супер)\b"
)


def norm(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\w]+", " ", value, flags=re.UNICODE).strip()


def has_brand(text, brand):
    return re.search(r"(?<!\w)" + re.escape(brand) + r"(?!\w)", text, re.I) is not None


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Не хватает столбцов: {sorted(missing)}")
        return list(reader)


def validate_structure(rows):
    errors = []
    groups = defaultdict(list)
    ids, texts = set(), set()
    counts = Counter()
    for row in rows:
        rid = row["id"]
        brand, label = row["brand"], row["sentiment"]
        group, variant, status = row["group_id"], row["variant_index"], row["review_status"]
        if not rid or rid in ids:
            errors.append(f"Повторный/пустой ID: {rid}")
        ids.add(rid)
        key = norm(row["text"])
        if not key or key in texts:
            errors.append(f"Пустой/повторный нормализованный текст: {rid}")
        texts.add(key)
        if brand not in BRANDS or label not in LABELS:
            errors.append(f"Недопустимый бренд/класс: {rid}")
        if variant not in {"0", "1", "2", "3", "4"}:
            errors.append(f"Неверный variant_index: {rid}")
        if status not in {"approved", "pending", "needs_revision"}:
            errors.append(f"Неверный review_status: {rid}")
        groups[group].append(row)
        counts[brand, label] += 1
    if len(rows) != 1200:
        errors.append(f"Должно быть 1200 строк, есть {len(rows)}")
    if len(groups) != 240:
        errors.append(f"Должно быть 240 групп, есть {len(groups)}")
    for group, group_rows in groups.items():
        by_variant = {r["variant_index"] for r in group_rows}
        if len(group_rows) != 5 or by_variant != {"0", "1", "2", "3", "4"}:
            errors.append(f"Неполная группа {group}: {len(group_rows)}")
        if len({(r["brand"], r["sentiment"]) for r in group_rows}) != 1:
            errors.append(f"Разные бренд/класс в группе {group}")
        originals = [r for r in group_rows if r["variant_index"] == "0"]
        if len(originals) == 1 and originals[0]["review_status"] != "approved":
            errors.append(f"Исходный текст не одобрен: {group}")
    for b in BRANDS:
        for s in LABELS:
            if counts[b, s] != 100:
                errors.append(f"Должно быть 100 записей {b}/{s}, есть {counts[b,s]}")
    return errors, groups, counts


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Не найден файл: {SOURCE}")
    if QUEUE.exists() or REPORT.exists():
        raise FileExistsError(
            "Отчёт/очередь проверки уже существуют. Не перезаписываем результаты: "
            "сначала проверьте их и сохраните отдельно, если нужна новая проверка."
        )

    rows = read_rows(SOURCE)
    errors, groups, counts = validate_structure(rows)
    if errors:
        print("ОШИБКИ СТРУКТУРЫ:")
        for item in errors[:20]:
            print(" -", item)
        raise ValueError(f"Исправьте структурные ошибки (всего {len(errors)}). Файлы не изменены.")

    # Character n-gram similarity is a *review hint*, not a semantic judgement.
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(
        [r["text"] for r in rows]
    )
    id_to_index = {row["id"]: i for i, row in enumerate(rows)}
    originals = {
        group: next(row for row in group_rows if row["variant_index"] == "0")
        for group, group_rows in groups.items()
    }

    pending = []
    warnings_count = Counter()
    original_brand_missing = []
    for row in rows:
        rid = row["id"]
        group = row["group_id"]
        orig = originals[group]
        if row["variant_index"] == "0":
            if not has_brand(row["text"], row["brand"]):
                original_brand_missing.append(rid)  # Product name may imply brand.
            continue
        warning_types = []
        if not has_brand(row["text"], row["brand"]):
            warning_types.append("нет_названия_бренда")
        if "**" in row["text"] or "```" in row["text"]:
            warning_types.append("markdown_в_тексте")
        if row["sentiment"] == "neutral" and NEUTRAL_HINTS.search(row["text"]):
            warning_types.append("возможная_оценка_в_neutral")
        if "?" in orig["text"] and "?" not in row["text"]:
            warning_types.append("вопрос_изменен_на_утверждение")
        for other in BRANDS:
            if other != row["brand"] and has_brand(row["text"], other) and not has_brand(orig["text"], other):
                warning_types.append("добавлен_другой_бренд")
                break
        i, j = id_to_index[rid], id_to_index[orig["id"]]
        sim = float(matrix[i].multiply(matrix[j]).sum())
        # Very low lexical overlap: only a heuristic for possible scenario drift.
        if sim < 0.07:
            warning_types.append("мало_общих_слов_с_оригиналом")
        for warning in warning_types:
            warnings_count[warning] += 1
        pending.append({
            "id": rid,
            "group_id": group,
            "brand": row["brand"],
            "sentiment": row["sentiment"],
            "scenario_type": row["scenario_type"],
            "original_text": orig["text"],
            "generated_text": row["text"],
            "warnings": "; ".join(warning_types),
            "lexical_similarity": f"{sim:.3f}",
            "priority": "high" if warning_types else "normal",
            "decision": "",  # approved / needs_revision (human only)
            "corrected_text": "",
            "corrected_sentiment": "",
            "review_comment": "",
        })

    pending.sort(key=lambda r: (r["priority"] != "high", r["group_id"], r["id"]))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "source": str(SOURCE),
        "records": len(rows),
        "groups": len(groups),
        "unique_normalized_texts": len({norm(r["text"]) for r in rows}),
        "status_distribution": dict(Counter(r["review_status"] for r in rows)),
        "brand_distribution": dict(Counter(r["brand"] for r in rows)),
        "sentiment_distribution": dict(Counter(r["sentiment"] for r in rows)),
        "brand_sentiment_counts": {f"{b}/{s}": counts[b,s] for b in BRANDS for s in LABELS},
        "originals_without_explicit_brand": original_brand_missing,
        "warning_counts": dict(warnings_count),
        "pending_generated_variants": len(pending),
        "priority_high": sum(r["priority"] == "high" for r in pending),
        "priority_normal": sum(r["priority"] == "normal" for r in pending),
        "notes": [
            "Предупреждения являются эвристикой, а не доказательством неверной метки.",
            "Низкое лексическое сходство не равнозначно различию смысла.",
            "Нельзя использовать черновик как финальные train/val/test до проверки разметки.",
        ],
    }
    with QUEUE.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pending[0]))
        writer.writeheader()
        writer.writerows(pending)
    with REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== АУДИТ ЧЕРНОВИКА 1200 ===")
    print("Записей:", len(rows))
    print("Групп:", len(groups))
    print("Уникальных текстов:", report["unique_normalized_texts"])
    print("Статусы:", report["status_distribution"])
    print("Исходные тексты без буквального названия бренда:", len(original_brand_missing))
    print("Предупреждения (возможны пересечения):")
    for name, count in sorted(warnings_count.items()):
        print(f"  {name}: {count}")
    print("Приоритетная проверка:", report["priority_high"])
    print("Обычная проверка:", report["priority_normal"])
    print("Отчёт:", REPORT)
    print("Очередь для проверки:", QUEUE)
    print("ИСХОДНЫЙ CSV НЕ ИЗМЕНЁН. НИКАКИХ МЕТОК АВТОМАТИЧЕСКИ НЕ ИСПРАВЛЕНО.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print("ОШИБКА:", exc)
        sys.exit(1)
