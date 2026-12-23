# Улучшение модели оценки стоимости квартиры

Модель оценивает цену объявления по характеристикам квартиры, здания и местоположению. Цель второго спринта — снизить среднюю абсолютную ошибку (MAE) относительно модели первого спринта и сохранить воспроизводимую историю экспериментов.

- Источник данных — очищенная Airflow таблица `flats_buildings_clean` в учебной PostgreSQL.
- Baseline и разбиение — DVC-пайплайн первого спринта, коммит `021f00e`.
- Эксперимент MLflow — `apartment-price-sprint-2`, ID `1` в учебном Tracking Server.
- Модель в Model Registry — `apartment-price-regressor`.
- S3-бакет — `mle-20261222-a1e726495b4d`, каталог `sprint-2/mlflow`.

## Запуск на учебной ВМ

Склонируйте репозиторий проекта и подготовьте окружение Python 3.10.

```bash
git clone https://github.com/KIRERO28/mle-project-sprint-2-v001.git
cd mle-project-sprint-2-v001
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Укажите в `.env` PostgreSQL URI для метаданных MLflow, имя бакета и путь к профилю S3 либо задайте `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в окружении. Для временных ключей также задайте `AWS_SESSION_TOKEN`. Используйте отдельную базу или схему для таблиц MLflow. Текущий запуск использует отдельную PostgreSQL на учебной ВМ, доступную через localhost. Артефакты пишутся напрямую в Yandex Object Storage.

`SPRINT1_PROJECT` указывает на каталог с подготовленными файлами [первого спринта](https://github.com/KIRERO28/mle-project-sprint-1-v001). Проверьте наличие `part2_dvc/models/model.joblib` и `part2_dvc/data/train.csv`, `part2_dvc/data/test.csv`. Обученный артефакт доступен из учебного S3. Датасет выгружается из личной базы и разбивается по `building_id` по инструкциям DVC из первого спринта. Сверка на учебной ВМ подтвердила, что выгрузка PostgreSQL совпадает с объединёнными выборками первого спринта после сортировки по `flat_id`.

Запустите сервер в отдельном терминале.

```bash
source .venv/bin/activate
source .env
bash mlflow_server/start_mlflow.sh
```

Далее зарегистрируйте baseline и исполните блокнот.

```bash
source .venv/bin/activate
source .env
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python mlflow_server/register_baseline.py
mkdir -p results
jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=1800 \
  --output=notebook2.executed --output-dir=results model_improvement/notebook2.ipynb
python model_improvement/log_notebook.py results/notebook2.executed.ipynb
```

Для просмотра MLflow с ПК откройте SSH-туннель к порту, заданному в `MLFLOW_PORT`. На учебной ВМ используется порт `5001`. При том же локальном порте интерфейс будет доступен на `http://127.0.0.1:5001`.

## Этапы проекта

1. **MLflow и baseline.** Скрипт запуска поднимает Tracking Server с Model Registry. Скрипт регистрации проверяет, что MAE исходной модели совпадает с DVC-отчётом, и сохраняет модель с сигнатурой. [Скрипт запуска](mlflow_server/start_mlflow.sh) · [Скрипт регистрации](mlflow_server/register_baseline.py) · [Отчёт и запуск `01-baseline`](mlflow_server/BASELINE.md)
2. **EDA.** Исследованы 112 592 обучающих квартиры. Медиана цены — 11,90 млн ₽, 99-й перцентиль — 154,79 млн ₽. Корреляция Спирмена между ценой и площадью — 0,77. Карта медианной цены за м² показывает неоднородность цен по территории. Выводы, графики и блокнот доступны из запуска `02-eda`.
3. **Генерация признаков.** Пайплайн строит доли площадей, относительный этаж и расстояние до центра, добавляет полиномиальные взаимодействия и квантили географии и года постройки. Вариант с `autofeat` сравнивается на том же групповом фолде. Запуск `03-feature-generation`.
4. **Отбор признаков.** Прямой и обратный отбор через `mlxtend` сравниваются по MAE на групповых фолдах. Важность отобранных колонок оценивается перестановкой на валидации. Запуск `04-feature-selection`.
5. **Подбор гиперпараметров.** Optuna TPE и `RandomizedSearchCV` используют одинаковые фолды и бюджет. Переборы и метрики сохраняются в `05-optuna-tpe` и `05-random-search`, итоговое сравнение — в `05-final`.

Запуски нового эксперимента доступны через SSH-туннель. [01-baseline](http://127.0.0.1:5001/#/experiments/1/runs/52c2e14c06b3438d9eca18f2db24233a) · [02-eda](http://127.0.0.1:5001/#/experiments/1/runs/487c49232e5d45ee8d05d7cffd4025d9) · [03-feature-generation](http://127.0.0.1:5001/#/experiments/1/runs/e6e28a9cde344e069ce7f703aea5ce8a) · [04-feature-selection](http://127.0.0.1:5001/#/experiments/1/runs/43715db2c4174b8d9aaf55c5af2c6d8b) · [05-optuna-tpe](http://127.0.0.1:5001/#/experiments/1/runs/c0ab780b82184060bf05b5cdd8521f32) · [05-random-search](http://127.0.0.1:5001/#/experiments/1/runs/8484e682ca884d90b749d342dfb776bb) · [05-final](http://127.0.0.1:5001/#/experiments/1/runs/9ec4620e5aa54da99e577a05086a2be7)

Результаты и графики доступны в [блокноте](model_improvement/notebook2.ipynb). Качество всех версий проверяется на 28 603 квартирах из домов, которых модель не видела при обучении.

| Версия Registry | Этап | MAE на тесте, ₽ | RMSE на тесте, ₽ | R² |
|---|---|---:|---:|---:|
| 1 | Baseline | 3 971 056 | 14 990 542 | 0,801 |
| 2 | Генерация | 3 961 168 | 15 153 108 | 0,797 |
| 3 | Отбор | 3 986 133 | 15 199 603 | 0,796 |
| 4 | Настройка | 3 915 509 | 14 806 727 | 0,806 |

Обратный отбор показал меньшую MAE на кросс-валидации. MAE на CV составила 4,154 млн ₽ для Optuna и 4,144 млн ₽ для случайного поиска. Для финальной модели выбран RandomizedSearchCV. Финальная MAE ниже исходной на **1,40%** (55,5 тыс. ₽). Предсказание тысячи строк заняло 34,69 мс у финальной версии и 12,24 мс у baseline.
