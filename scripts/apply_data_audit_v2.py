#!/usr/bin/env python3
"""Create audited dataset v2 from immutable v1, without retraining models.

Engineer: data engineer. From repository root after creating a feature branch:
    python scripts/apply_data_audit_v2.py

Input: data/processed/{brand_sentiment,train,val,test}_final.csv
Output: data/processed/{brand_sentiment,train,val,test}_v2.csv
        docs/data_audit_v2_review_log.csv
        docs/data_audit_v2_report.md
        docs/dataset_passport_v2.json

The reviewer confirmed the original labels of all 579 originally auto-screened
records on 2026-12-22, with the original labels visible. Only two text edits
were agreed. Historical review_method fields remain unchanged; audit log adds
review provenance instead of overwriting history.
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
LABELS = {"positive", "neutral", "negative"}
SPLITS = {"train": 840, "val": 180, "test": 180}
REVIEW_SPLITS = {"train": 409, "val": 88, "test": 82}
AUDIT_DATE = "2026-12-22"
EDIT = {
    "S081_V4": {
        "split": "train",
        "old": "С каждым обновлением Apple все больше напоминает бюрократию. Удалить, удалить, удалить... Спасибо за",
        "new": "С каждым обновлением Apple всё больше напоминает бюрократию. Удалить, удалить, удалить... Спасибо за такую «заботу»!",
        "reason": "Оборванное предложение",
    },
    "S083_V2": {
        "split": "val",
        "old": "Я в полном вордере от сервиса Apple. Дважды привезли, дважды сказали, что все нормально. Кнопка по-прежнему не работает. Это просто кошмар!",
        "new": "Я в полном шоке от сервиса Apple. Дважды привозил устройство, дважды мне говорили, что всё нормально. Кнопка по-прежнему не работает. Это просто кошмар!",
        "reason": "Ошибка генерации и неестественная формулировка",
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    require(path.is_file(), f"Нет исходного файла: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    require(fields, f"Нет заголовка в {path}")
    return fields, rows


def save_csv(path, fields, rows):
    require(not path.exists(), f"Выходной файл уже существует: {path}; сначала проверьте его или удалите только v2-выходы")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_dataset(rows):
    require(len(rows) == 1200, f"Ожидалось 1200 строк, есть {len(rows)}")
    ids = [r["id"] for r in rows]
    require(len(set(ids)) == 1200, "Обнаружены повторяющиеся id")
    require(Counter(r["split"] for r in rows) == Counter(SPLITS), "Нарушено распределение train/val/test")
    require(Counter(r["sentiment"] for r in rows) == Counter(negative=400, neutral=390, positive=410), "Изменено распределение меток")
    require(all(r["text"].strip() and r["brand"].strip() and r["source"].strip() for r in rows), "Обнаружены пустые поля")
    require(all(r["sentiment"] in LABELS for r in rows), "Неизвестная метка")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
    require(len(groups) == 240, "Число сценариев отличается от 240")
    require(all(len(group_rows) == 5 for group_rows in groups.values()), "Не все сценарии содержат 5 записей")
    require(all(len({r["split"] for r in group_rows}) == 1 for group_rows in groups.values()), "Группы пересекаются между выборками")
    norm = [" ".join(r["text"].casefold().split()) for r in rows]
    require(len(set(norm)) == len(norm), "Найдены идентичные тексты после нормализации")
    return groups


def main():
    paths = {"all": PROCESSED / "brand_sentiment_final.csv"}
    paths.update({key: PROCESSED / f"{key}_final.csv" for key in SPLITS})
    out = {"all": PROCESSED / "brand_sentiment_v2.csv"}
    out.update({key: PROCESSED / f"{key}_v2.csv" for key in SPLITS})
    other_out = [DOCS / "data_audit_v2_review_log.csv", DOCS / "dataset_passport_v2.json", DOCS / "data_audit_v2_report.md"]
    require(all(not p.exists() for p in list(out.values()) + other_out), "Обнаружены уже существующие выходные файлы v2. Остановлено без изменений.")

    fields, original = read_csv(paths["all"])
    for key in ("id", "text", "split", "sentiment", "review_method", "group_id", "brand"):
        require(key in fields, f"Нет обязательной колонки {key}")
    verify_dataset(original)

    original_by_id = {r["id"]: r for r in original}
    original_split_rows = {}
    original_split_fields = {}
    for split, expected in SPLITS.items():
        cols, split_rows = read_csv(paths[split])
        require(len(split_rows) == expected, f"Исходный {split}_final.csv имеет неправильный размер")
        require(all(r["id"] in original_by_id and original_by_id[r["id"]]["split"] == split for r in split_rows), f"В {split}_final.csv неверные ID/разделение")
        require(set(r["id"] for r in split_rows) == {r["id"] for r in original if r["split"] == split}, f"В {split}_final.csv не совпадает множество ID")
        require(all(r["text"] == original_by_id[r["id"]]["text"] and r["sentiment"] == original_by_id[r["id"]]["sentiment"] for r in split_rows), f"В {split}_final.csv есть расхождения с brand_sentiment_final.csv")
        original_split_rows[split] = split_rows
        original_split_fields[split] = cols

    auto = [r for r in original if r["review_method"] == "automatic_screening_only"]
    require(len(auto) == 579, f"Ожидалось 579 записей, найдено {len(auto)}")
    require(Counter(r["split"] for r in auto) == Counter(REVIEW_SPLITS), "Число проверенных по выборкам не совпадает")
    require(set(EDIT).issubset({r["id"] for r in auto}), "Изменяемые тексты должны входить в 579 проверенных")
    for id_, edit in EDIT.items():
        row = original_by_id[id_]
        require(row["text"] == edit["old"], f"Текст {id_} отличается от согласованного источника — необходимо остановиться и согласовать")
        require(row["sentiment"] == "negative", f"Исходная метка {id_} не negative")
        require(row["split"] == edit["split"], f"Неожиданный split для {id_}")

    revised = [dict(r, text=EDIT[r["id"]]["new"]) if r["id"] in EDIT else dict(r) for r in original]
    verify_dataset(revised)
    changed_ids = {a["id"] for a, b in zip(original, revised) if a["text"] != b["text"]}
    require(changed_ids == set(EDIT), f"Ожидали 2 исправления текста; получили {changed_ids}")
    require(all(all(a[k] == b[k] for k in fields if k != "text") for a, b in zip(original, revised)), "Изменены поля кроме текста")

    split_outputs = {}
    for split in SPLITS:
        old = original_split_rows[split]
        updated = [dict(r, text=EDIT[r["id"]]["new"]) if r["id"] in EDIT else dict(r) for r in old]
        require(all(updated_i["text"] == next(r["text"] for r in revised if r["id"] == updated_i["id"]) for updated_i in updated), f"Неверные изменения в {split}")
        split_outputs[split] = updated

    log = []
    for r in auto:
        edit = EDIT.get(r["id"])
        log.append({
            "id": r["id"], "split": r["split"], "brand": r["brand"],
            "original_sentiment": r["sentiment"], "confirmed_sentiment": r["sentiment"],
            "label_changed": "0", "text_changed": "1" if edit else "0",
            "text_edit_reason": edit["reason"] if edit else "",
            "review_date": AUDIT_DATE,
            "review_type": "manual_confirmation_original_label_visible",
            "reviewed_by_role": "ML engineer",
            "historical_review_method": r["review_method"],
        })
    log.sort(key=lambda r: r["id"])
    LOG_COLS = ["id", "split", "brand", "original_sentiment", "confirmed_sentiment", "label_changed", "text_changed", "text_edit_reason", "review_date", "review_type", "reviewed_by_role", "historical_review_method"]

    # No output is written until all validations above pass.
    DOCS.mkdir(exist_ok=True)
    save_csv(out["all"], fields, revised)
    for split in SPLITS:
        save_csv(out[split], original_split_fields[split], split_outputs[split])
    log_path = DOCS / "data_audit_v2_review_log.csv"
    save_csv(log_path, LOG_COLS, log)

    hashes_v1 = {key: sha256(path) for key, path in paths.items()}
    hashes_v2 = {key: sha256(path) for key, path in out.items()}
    passport = {
        "version": "v2",
        "base_version": "v1",
        "audit_date": AUDIT_DATE,
        "manual_review_type": "confirmation with original sentiment visible (not blind annotation)",
        "source_dataset": "synthetic Russian-language social network posts; not collected from real users",
        "records": len(revised), "scenarios": 240, "records_per_scenario": 5,
        "split_counts": dict(Counter(r["split"] for r in revised)),
        "sentiment_counts": dict(Counter(r["sentiment"] for r in revised)),
        "prior_human_review_count": 621, "newly_manually_confirmed_count": 579,
        "newly_confirmed_split_counts": REVIEW_SPLITS,
        "newly_changed_labels": 0, "newly_changed_texts": len(EDIT),
        "changed_text_ids": sorted(EDIT),
        "historical_review_method_preserved": True,
        "audit_log": "docs/data_audit_v2_review_log.csv",
        "v1_sha256": hashes_v1, "v2_sha256": hashes_v2,
        "note": "Previously published ML results belong to v1; v2 has not been used for retraining or re-evaluation.",
    }
    passport_path = DOCS / "dataset_passport_v2.json"
    passport_path.write_text(json.dumps(passport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    changes_table = "\n".join(f"| `{id_}` | {item['split']} | {item['reason']} |" for id_, item in sorted(EDIT.items()))
    report = f"""# Аудит синтетического датасета v2 — {AUDIT_DATE}

Ответственные: ручное подтверждение меток — ML-инженер; подготовка v2 и целостность — инженер данных.

## Результат

- Исходный набор v1 сохранён без изменений: 1200 строк, 240 сценариев.
- 579 ранее проверенных только автоматически записей подтверждены человеком с **видимыми исходными метками** (не слепая разметка и не межэкспертная проверка).
- Train: 409 подтверждено; validation: 88; test: 82.
- Изменено меток: **0**. Изменено текстов: **2**.
- Историческое значение `review_method=automatic_screening_only` оставлено без изменения в датасете; новый факт проверки зафиксирован в `docs/data_audit_v2_review_log.csv`.

| ID | Выборка | Исправление |
|---|---|---|
{changes_table}

## Целостность

- v2: train=840, val=180, test=180; positive=410, neutral=390, negative=400.
- 240 групп по 5 записей; пересечения групп между выборками отсутствуют.
- Нет повторяющихся ID, пустых текстов и точных текстовых дублей после нормализации.
- Единственные изменённые текстовые поля: `{', '.join(sorted(EDIT))}`.
- Ни одна исходная метка и прочие поля не изменены.
- SHA-256 исходных и новых файлов сохранены в `docs/dataset_passport_v2.json`.

## Методологическое ограничение

Ранее опубликованные результаты baseline и Qwen относятся к v1. Два исправления текста v2 не означают улучшения качества модели без отдельного эксперимента. Для честной оценки новых гиперпараметров и промптов нужен новый независимый набор, поскольку первоначальный test уже использовался при анализе ошибок.
"""
    (DOCS / "data_audit_v2_report.md").write_text(report, encoding="utf-8")

    print("\n=== DATASET v2: ГОТОВО ===")
    print("Проверено вручную: 579 (train=409, val=88, test=82)")
    print("Исправленных меток: 0")
    print("Исправленных текстов: 2 — S081_V4, S083_V2")
    print("V1 не изменён. Созданы:")
    for p in list(out.values()) + other_out:
        print(" -", p.relative_to(ROOT))
    print("Следующий шаг: git status --short; затем проверка, коммит, PR")


if __name__ == "__main__":
    main()
