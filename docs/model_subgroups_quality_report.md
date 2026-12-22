# Дополнительный этап 1: качество моделей по подгруппам

**Исполнитель: ML-инженер.** Анализ только ранее зафиксированных предсказаний; 
при подготовке этого отчёта модели не запускались; baseline была переобучена на train после предыдущего анализа test.

Для validation сравниваются baseline, Qwen zero-shot и Qwen few-shot; 
для test — baseline и Qwen few-shot из повторной оценки. Test уже использовался ранее; значения вычислены по сохранённым CSV.

## Методика

Группы: бренд, длина (`≤80`, `81–120`, `>120` символов), имитируемый источник публикации, исторический метод первичной проверки метки. Для каждого среза приведены размер, число исходных сценариев, количество ошибок и Macro F1 / Accuracy / Macro Precision.

**Важно:** Macro F1 для подгруппы усредняется только по классам, которые представлены *истинными* метками в этой подгруппе. При отсутствии классов такое значение нельзя напрямую сопоставлять с общей Macro F1 по трём классам; число присутствующих классов показано в таблицах.

## VAL — общая оценка

| Модель | n | Групп | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 180 | 36 | 28 | 0.8459 | 0.8444 | 0.8492 |
| Qwen zero-shot | 180 | 36 | 25 | 0.8584 | 0.8611 | 0.8836 |
| Qwen few-shot | 180 | 36 | 15 | 0.9165 | 0.9167 | 0.9176 |

### Бренд

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple | baseline | 45 | 9 | negative:15/neutral:14/positive:16 | 3 | 6 | 0.8668 | 0.8667 | 0.8929 |
| Apple | Qwen zero-shot | 45 | 9 | negative:15/neutral:14/positive:16 | 3 | 7 | 0.8355 | 0.8444 | 0.8677 |
| Apple | Qwen few-shot | 45 | 9 | negative:15/neutral:14/positive:16 | 3 | 6 | 0.8618 | 0.8667 | 0.8648 |
| Samsung | baseline | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 7 | 0.8444 | 0.8444 | 0.8444 |
| Samsung | Qwen zero-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 2 | 0.9562 | 0.9556 | 0.9608 |
| Samsung | Qwen few-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 5 | 0.8888 | 0.8889 | 0.8901 |
| Xiaomi | baseline | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 7 | 0.8433 | 0.8444 | 0.8567 |
| Xiaomi | Qwen zero-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 7 | 0.8301 | 0.8444 | 0.8775 |
| Xiaomi | Qwen few-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 1 | 0.9778 | 0.9778 | 0.9792 |
| Huawei | baseline | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 8 | 0.8226 | 0.8222 | 0.8305 |
| Huawei | Qwen zero-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 9 | 0.7983 | 0.8000 | 0.8359 |
| Huawei | Qwen few-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 3 | 0.9314 | 0.9333 | 0.9400 |

### Длина сообщения

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short_<=80 | baseline | 20 | 14 | negative:2/neutral:14/positive:4 | 3 | 3 | 0.7337 | 0.8500 | 0.8000 |
| short_<=80 | Qwen zero-shot | 20 | 14 | negative:2/neutral:14/positive:4 | 3 | 5 | 0.7180 | 0.7500 | 0.6889 |
| short_<=80 | Qwen few-shot | 20 | 14 | negative:2/neutral:14/positive:4 | 3 | 2 | 0.8632 | 0.9000 | 0.8333 |
| medium_81-120 | baseline | 119 | 36 | negative:36/neutral:37/positive:46 | 3 | 21 | 0.8273 | 0.8235 | 0.8299 |
| medium_81-120 | Qwen zero-shot | 119 | 36 | negative:36/neutral:37/positive:46 | 3 | 15 | 0.8749 | 0.8740 | 0.9023 |
| medium_81-120 | Qwen few-shot | 119 | 36 | negative:36/neutral:37/positive:46 | 3 | 13 | 0.8908 | 0.8908 | 0.8979 |
| long_>120 | baseline | 41 | 22 | negative:22/neutral:8/positive:11 | 3 | 4 | 0.9021 | 0.9024 | 0.9111 |
| long_>120 | Qwen zero-shot | 41 | 22 | negative:22/neutral:8/positive:11 | 3 | 5 | 0.8194 | 0.8780 | 0.8958 |
| long_>120 | Qwen few-shot | 41 | 22 | negative:22/neutral:8/positive:11 | 3 | 0 | 1.0000 | 1.0000 | 1.0000 |

### Синтетический источник

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pikabu | baseline | 32 | 22 | negative:9/neutral:10/positive:13 | 3 | 7 | 0.7891 | 0.7812 | 0.7955 |
| Pikabu | Qwen zero-shot | 32 | 22 | negative:9/neutral:10/positive:13 | 3 | 6 | 0.8065 | 0.8125 | 0.8598 |
| Pikabu | Qwen few-shot | 32 | 22 | negative:9/neutral:10/positive:13 | 3 | 2 | 0.9347 | 0.9375 | 0.9429 |
| Telegram | baseline | 50 | 28 | negative:18/neutral:15/positive:17 | 3 | 8 | 0.8440 | 0.8400 | 0.8451 |
| Telegram | Qwen zero-shot | 50 | 28 | negative:18/neutral:15/positive:17 | 3 | 4 | 0.9136 | 0.9200 | 0.9365 |
| Telegram | Qwen few-shot | 50 | 28 | negative:18/neutral:15/positive:17 | 3 | 5 | 0.8984 | 0.9000 | 0.9024 |
| VK | baseline | 36 | 26 | negative:14/neutral:11/positive:11 | 3 | 8 | 0.7649 | 0.7778 | 0.8056 |
| VK | Qwen zero-shot | 36 | 26 | negative:14/neutral:11/positive:11 | 3 | 2 | 0.9429 | 0.9444 | 0.9419 |
| VK | Qwen few-shot | 36 | 26 | negative:14/neutral:11/positive:11 | 3 | 2 | 0.9429 | 0.9444 | 0.9419 |
| X | baseline | 36 | 23 | negative:14/neutral:12/positive:10 | 3 | 3 | 0.9156 | 0.9167 | 0.9206 |
| X | Qwen zero-shot | 36 | 23 | negative:14/neutral:12/positive:10 | 3 | 9 | 0.7124 | 0.7500 | 0.8183 |
| X | Qwen few-shot | 36 | 23 | negative:14/neutral:12/positive:10 | 3 | 5 | 0.8540 | 0.8611 | 0.8810 |
| YouTube | baseline | 26 | 19 | negative:5/neutral:11/positive:10 | 3 | 2 | 0.9000 | 0.9231 | 0.9000 |
| YouTube | Qwen zero-shot | 26 | 19 | negative:5/neutral:11/positive:10 | 3 | 4 | 0.8372 | 0.8462 | 0.8564 |
| YouTube | Qwen few-shot | 26 | 19 | negative:5/neutral:11/positive:10 | 3 | 1 | 0.9471 | 0.9615 | 0.9697 |

### Исторический метод первичной проверки

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| human_reviewed_seed | baseline | 36 | 36 | negative:12/neutral:12/positive:12 | 3 | 10 | 0.7097 | 0.7222 | 0.7333 |
| human_reviewed_seed | Qwen zero-shot | 36 | 36 | negative:12/neutral:12/positive:12 | 3 | 8 | 0.7761 | 0.7778 | 0.8104 |
| human_reviewed_seed | Qwen few-shot | 36 | 36 | negative:12/neutral:12/positive:12 | 3 | 4 | 0.8885 | 0.8889 | 0.8968 |
| human_reviewed_variant | baseline | 56 | 27 | negative:21/neutral:23/positive:12 | 3 | 10 | 0.7923 | 0.8214 | 0.7906 |
| human_reviewed_variant | Qwen zero-shot | 56 | 27 | negative:21/neutral:23/positive:12 | 3 | 9 | 0.8345 | 0.8393 | 0.8411 |
| human_reviewed_variant | Qwen few-shot | 56 | 27 | negative:21/neutral:23/positive:12 | 3 | 4 | 0.9262 | 0.9286 | 0.9338 |
| automatic_screening_only | baseline | 88 | 31 | negative:27/neutral:24/positive:37 | 3 | 8 | 0.9113 | 0.9091 | 0.9185 |
| automatic_screening_only | Qwen zero-shot | 88 | 31 | negative:27/neutral:24/positive:37 | 3 | 8 | 0.8985 | 0.9091 | 0.9351 |
| automatic_screening_only | Qwen few-shot | 88 | 31 | negative:27/neutral:24/positive:37 | 3 | 7 | 0.9085 | 0.9205 | 0.9341 |

## TEST — общая оценка

| Модель | n | Групп | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 180 | 36 | 14 | 0.9229 | 0.9222 | 0.9229 |
| Qwen few-shot | 180 | 36 | 20 | 0.8896 | 0.8889 | 0.8930 |

### Бренд

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple | baseline | 45 | 9 | negative:15/neutral:14/positive:16 | 3 | 6 | 0.8714 | 0.8667 | 0.8783 |
| Apple | Qwen few-shot | 45 | 9 | negative:15/neutral:14/positive:16 | 3 | 7 | 0.8459 | 0.8444 | 0.8527 |
| Samsung | baseline | 45 | 9 | negative:15/neutral:14/positive:16 | 3 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Samsung | Qwen few-shot | 45 | 9 | negative:15/neutral:14/positive:16 | 3 | 1 | 0.9778 | 0.9778 | 0.9778 |
| Xiaomi | baseline | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 6 | 0.8649 | 0.8667 | 0.8685 |
| Xiaomi | Qwen few-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 7 | 0.8450 | 0.8444 | 0.8607 |
| Huawei | baseline | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 2 | 0.9555 | 0.9556 | 0.9569 |
| Huawei | Qwen few-shot | 45 | 9 | negative:15/neutral:15/positive:15 | 3 | 5 | 0.8904 | 0.8889 | 0.9003 |

### Длина сообщения

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short_<=80 | baseline | 22 | 18 | negative:5/neutral:12/positive:5 | 3 | 1 | 0.9327 | 0.9545 | 0.9444 |
| short_<=80 | Qwen few-shot | 22 | 18 | negative:5/neutral:12/positive:5 | 3 | 2 | 0.9003 | 0.9091 | 0.9524 |
| medium_81-120 | baseline | 122 | 36 | negative:44/neutral:38/positive:40 | 3 | 10 | 0.9192 | 0.9180 | 0.9186 |
| medium_81-120 | Qwen few-shot | 122 | 36 | negative:44/neutral:38/positive:40 | 3 | 17 | 0.8589 | 0.8607 | 0.8634 |
| long_>120 | baseline | 36 | 17 | negative:11/neutral:8/positive:17 | 3 | 3 | 0.9197 | 0.9167 | 0.9279 |
| long_>120 | Qwen few-shot | 36 | 17 | negative:11/neutral:8/positive:17 | 3 | 1 | 0.9683 | 0.9722 | 0.9815 |

### Синтетический источник

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pikabu | baseline | 30 | 22 | negative:9/neutral:12/positive:9 | 3 | 1 | 0.9628 | 0.9667 | 0.9667 |
| Pikabu | Qwen few-shot | 30 | 22 | negative:9/neutral:12/positive:9 | 3 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Telegram | baseline | 42 | 27 | negative:15/neutral:13/positive:14 | 3 | 8 | 0.8111 | 0.8095 | 0.8095 |
| Telegram | Qwen few-shot | 42 | 27 | negative:15/neutral:13/positive:14 | 3 | 8 | 0.8038 | 0.8095 | 0.8056 |
| VK | baseline | 31 | 20 | negative:8/neutral:13/positive:10 | 3 | 1 | 0.9708 | 0.9677 | 0.9697 |
| VK | Qwen few-shot | 31 | 20 | negative:8/neutral:13/positive:10 | 3 | 5 | 0.8383 | 0.8387 | 0.8476 |
| X | baseline | 36 | 27 | negative:11/neutral:12/positive:13 | 3 | 2 | 0.9441 | 0.9444 | 0.9441 |
| X | Qwen few-shot | 36 | 27 | negative:11/neutral:12/positive:13 | 3 | 3 | 0.9195 | 0.9167 | 0.9333 |
| YouTube | baseline | 41 | 29 | negative:17/neutral:8/positive:16 | 3 | 2 | 0.9596 | 0.9512 | 0.9596 |
| YouTube | Qwen few-shot | 41 | 29 | negative:17/neutral:8/positive:16 | 3 | 4 | 0.9004 | 0.9024 | 0.8941 |

### Исторический метод первичной проверки

| Подгруппа | Модель | n | Групп | N/Neu/P | Классов | Ошибок | Macro F1 | Accuracy | Macro Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| human_reviewed_seed | baseline | 36 | 36 | negative:12/neutral:12/positive:12 | 3 | 3 | 0.9154 | 0.9167 | 0.9163 |
| human_reviewed_seed | Qwen few-shot | 36 | 36 | negative:12/neutral:12/positive:12 | 3 | 9 | 0.7462 | 0.7500 | 0.8190 |
| human_reviewed_variant | baseline | 62 | 32 | negative:21/neutral:23/positive:18 | 3 | 3 | 0.9482 | 0.9516 | 0.9501 |
| human_reviewed_variant | Qwen few-shot | 62 | 32 | negative:21/neutral:23/positive:18 | 3 | 6 | 0.9001 | 0.9032 | 0.9114 |
| automatic_screening_only | baseline | 82 | 34 | negative:27/neutral:23/positive:32 | 3 | 8 | 0.9048 | 0.9024 | 0.9074 |
| automatic_screening_only | Qwen few-shot | 82 | 34 | negative:27/neutral:23/positive:32 | 3 | 5 | 0.9361 | 0.9390 | 0.9476 |

## Как интерпретировать эти результаты

- Одна запись не равна независимому случаю: пять вариантов одного сценария связаны, а размеры отдельных подгрупп могут быть существенно меньше 180.
- Подгруппы имеют разный баланс классов, поэтому их абсолютные показатели не являются чистым эффектом бренда, длины или источника.
- Источники публикаций синтетические; нельзя переносить различия между платформами на реальные социальные сети.
- Поле `review_method` отражает первоначальную проверку. Все сообщения прошли ручную проверку; для 579 исходные метки были видны. Модели нельзя переоценивать из-за возможного шума разметки.
- Test уже использовался ранее, текущая оценка повторная. Анализ подгрупп — только описательный; не используйте его для изменения моделей, порогов и Few-shot примеров.
