# Финальное сравнение моделей — test

Однократная финальная оценка на `test_final.csv`: 180 сообщений, 36 групп.
Baseline загружена из зафиксированного `.joblib` без переобучения; Qwen Few-shot
использует шесть примеров из `train_final.csv`, выбранных до открытия теста.

| Метрика | Baseline | Qwen Few-shot |
|---|---:|---:|
| Accuracy | 0.9222 | 0.8889 |
| Macro Precision | 0.9229 | 0.8930 |
| Macro Recall | 0.9229 | 0.8899 |
| Macro F1 | 0.9229 | 0.8896 |
| Ошибок | 14 | 20 |

## Матрица ошибок: Baseline

| Истина / Ответ | negative | neutral | positive |
|---|---:|---:|---:|
| negative | 54 | 2 | 4 |
| neutral | 0 | 56 | 2 |
| positive | 6 | 0 | 56 |

## Матрица ошибок: Qwen Few-shot

| Истина / Ответ | negative | neutral | positive |
|---|---:|---:|---:|
| negative | 54 | 3 | 3 |
| neutral | 1 | 54 | 3 |
| positive | 1 | 9 | 52 |

## Парное сравнение

- Few-shot исправила 9 ошибок baseline; допустила 15 новых; общих ошибок: 5.

## Ошибки Qwen Few-shot

| ID | Бренд | Истина | Qwen | Baseline | Проверка | Текст |
|---|---|---|---|---|---|---|
| S036_V0 | Huawei | negative | neutral | negative | human_reviewed_seed | Ну спасибо Huawei: после обновления уведомления приходят с задержкой в час. |
| S037_V0 | Apple | positive | neutral | negative | human_reviewed_seed | У подруги Samsung экран ярче, но мой Apple iPhone снимает видео заметно лучше. Очень довольна. |
| S037_V1 | Apple | positive | neutral | positive | human_reviewed_variant | У подруги Samsung экран ярче, зато мой Apple iPhone снимает видео заметно лучше. Очень довольна! |
| S043_V4 | Apple | negative | positive | negative | human_reviewed_variant | Обожаю, когда новый кабель Apple перестаёт заряжать телефон прямо перед поездкой. Просто восторг! 🙄 |
| S056_V0 | Xiaomi | positive | neutral | positive | human_reviewed_seed | Камера Xiaomi не флагманская, зато батарея живёт два дня. Для меня это важнее. |
| S056_V3 | Xiaomi | positive | neutral | positive | human_reviewed_variant | Камера Xiaomi не флагманская, зато телефон работает без подзарядки два дня. Для меня это важнее. |
| S056_V4 | Xiaomi | positive | negative | negative | automatic_screening_only | Не понимаю, кому нужна топовая камера, когда Xiaomi так хорошо справляется с задачами. Батарея – это вообще огонь 🔥 |
| S065_V0 | Huawei | positive | neutral | positive | human_reviewed_seed | У Huawei не всё идеально с приложениями, зато планшет для учёбы оказался очень удобным. |
| S065_V1 | Huawei | positive | neutral | positive | human_reviewed_variant | Планшет Huawei для учёбы — отличный помощник! С приложениями не всё гладко, зато пользоваться удобно. |
| S086_V0 | Samsung | positive | neutral | positive | human_reviewed_seed | Снимал концерт на Samsung и на старый Xiaomi. У Samsung звук на записи получился заметно чище. |
| S103_V2 | Xiaomi | neutral | positive | neutral | automatic_screening_only | Xiaomi расширил палитру цветов для своего смартфона. Теперь выбрать можно по душе! 🎨 |
| S130_V0 | Apple | negative | positive | negative | human_reviewed_seed | Обожаю такие сюрпризы от Apple: после обновления уведомления стали приходить без звука. Спасибо, конечно. |
| S130_V1 | Apple | negative | positive | positive | human_reviewed_variant | После обновления Apple снова удивляет: уведомления теперь приходят без звука. Спасибо, очень удобно 🙃 |
| S178_V1 | Apple | neutral | negative | neutral | automatic_screening_only | Не могу найти информацию о семейном доступе в настройках Apple. Кто-нибудь сталкивался? |
| S180_V2 | Apple | neutral | positive | positive | automatic_screening_only | Инструкция от Apple по экспорту фото из облака – это то, что нужно! Теперь стало проще организовать свои воспоминания. |
| S207_V0 | Xiaomi | positive | neutral | positive | human_reviewed_seed | Браслет Xiaomi не мешает спать и аккуратно записывает тренировки. Ношу каждый день без раздражения. |
| S220_V0 | Xiaomi | negative | neutral | negative | human_reviewed_seed | Звук у телевизора Xiaomi неплохой, но меню открывается так медленно, что иногда проще выключить его. |
| S220_V2 | Xiaomi | negative | neutral | negative | human_reviewed_variant | У телевизора Xiaomi неплохой звук, но меню открывается настолько медленно, что иногда проще просто выключить телевизор. |
| S226_V0 | Huawei | positive | neutral | positive | human_reviewed_seed | У часов Huawei мало циферблатов на мой вкус, зато заряд держится долго и датчики работают стабильно. |
| S233_V1 | Huawei | neutral | positive | positive | automatic_screening_only | Наконец-то! Huawei с большим объёмом памяти – это то, что нужно для моих фото и видео. Теперь можно спокойно загружать всё, что захочется! |

## Ограничения

- Набор полностью синтетический, реальные соцсети не исследовались.
- Часть эталонных меток имеет только автоматическую проверку.
- Пять вариантов одного сценария коррелируют: 180 сообщений соответствуют 36 группам.
- Промпты, примеры Few-shot и гиперпараметры нельзя изменять после просмотра test.
