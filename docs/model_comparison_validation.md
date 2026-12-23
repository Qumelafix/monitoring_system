# Сравнение моделей на валидационной выборке

Общий набор: `val.csv`, 180 сообщений. Сравнение выполнено по ID и проверено на совпадение текста, группы и эталонной метки.
В тестовую выборку скрипт не обращался.

| Метрика | Baseline | Qwen Zero-shot | Qwen Few-shot |
|---|---:|---:|---:|
| Accuracy | 0.8444 | 0.8611 | 0.9167 |
| Macro Precision | 0.8492 | 0.8836 | 0.9176 |
| Macro Recall | 0.8454 | 0.8594 | 0.9163 |
| Macro F1 | 0.8459 | 0.8584 | 0.9165 |
| Ошибки | 28 | 25 | 15 |

## Парное сравнение ответов

- **baseline → zero-shot:** исправлено 19, появилось новых ошибок 16, общих ошибок 9.
- **baseline → few-shot:** исправлено 18, появилось новых ошибок 5, общих ошибок 10.
- **zero-shot → few-shot:** исправлено 15, появилось новых ошибок 5, общих ошибок 10.

## Ошибки Few-shot

| ID | Бренд | Эталон | Few-shot | Zero-shot | Baseline | Исторический метод проверки | Сообщение |
|---|---|---|---|---|---|---|---|
| S059_V2 | Xiaomi | neutral | negative | negative | neutral | automatic_screening_only | Xiaomi, а в новых моделях уже не предлагают зарядку в комплекте? |
| S078_V2 | Apple | neutral | positive | positive | neutral | automatic_screening_only | В настройках iPhone можно отслеживать здоровье аккумулятора. Apple заботится о пользователях. |
| S078_V4 | Apple | positive | neutral | positive | neutral | human_reviewed_variant | На iPhone от Apple в настройках есть пункт с состоянием аккумулятора. Можно проверить в любой момент. |
| S088_V0 | Samsung | positive | neutral | positive | negative | human_reviewed_seed | Пульт телевизора Samsung непривычный, зато сам телевизор показывает потрясающую картинку. |
| S118_V0 | Huawei | negative | positive | positive | positive | human_reviewed_seed | Прекрасная синхронизация Huawei: заметки с телефона появились на планшете только на следующий день. |
| S118_V1 | Huawei | negative | positive | positive | positive | human_reviewed_variant | Huawei, спасибо за такую скорость синхронизации. Задержка в 24 часа – это, конечно, прогресс 😉 |
| S118_V3 | Huawei | negative | neutral | neutral | positive | human_reviewed_variant | Huawei, а что, синхронизация работает только с задержкой? Забавно, что заметки появились только на следующий день. |
| S128_V1 | Apple | neutral | positive | positive | neutral | automatic_screening_only | Интересно, а когда для старых iPhone появится поддержка? 🤔 Хочется и дальше пользоваться любимой Apple. |
| S128_V2 | Apple | neutral | positive | positive | neutral | automatic_screening_only | Список обновлений для iPhone – это всегда хорошая новость! Надеюсь, скоро и мой старенький тоже обновится. #Apple |
| S128_V3 | Apple | neutral | negative | neutral | negative | automatic_screening_only | Понятно, что не все модели получают обновления. Apple, не пора ли задуматься о более длительной поддержке? |
| S171_V0 | Apple | positive | neutral | neutral | negative | human_reviewed_seed | Заряжать Apple Watch каждый день не люблю, зато напоминания о встречах спасают меня постоянно. Часы оставлю. |
| S195_V3 | Samsung | neutral | positive | positive | positive | automatic_screening_only | Инструкция по переносу контактов от Samsung - это то, что нужно! Теперь не нужно тратить время на ручную синхронизацию. |
| S197_V3 | Samsung | neutral | negative | neutral | neutral | automatic_screening_only | Помогите! Где в меню Samsung можно найти номер модели телевизора? Очень нужно. |
| S200_V0 | Samsung | negative | positive | positive | positive | human_reviewed_seed | Прекрасно, Samsung: телевизор сам отключается ровно на самой интересной сцене. Очень «удобно». |
| S200_V3 | Samsung | negative | neutral | negative | positive | human_reviewed_variant | Ну спасибо, Samsung: телевизор вырубился на самом интересном месте фильма. Сижу и жду, когда включится. Очень «удобно». |

## Ограничения

- Все сообщения прошли ручную проверку. При последующем подтверждении 579 сообщений исходные метки были видны.
- Разные варианты одного исходного сценария не являются независимыми наблюдениями.
- Несовпадение предсказания с меткой не всегда означает ошибку модели: спорные метки требуют независимой экспертной проверки.
- Validation не является независимой тестовой оценкой. Тестовая выборка уже использовалась и её ошибки изучались.
