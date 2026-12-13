"""Данные и единый протокол проверки для двух учебных экспериментов."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "train_2.csv"
RESULTS = ROOT / "results"
DEV = pd.period_range("2024-06", "2024-11", freq="M").astype(str).tolist()
CHECK = ["2024-12", "2025-01", "2025-02"]
MARCH = "2025-03"

COLUMNS = {
    "new_id": "new_id", "Год": "year", "Месяц": "month", "РТО": "actual",
    "Среднее количество промо товаров в чеке": "promo",
    "Среднее количество товаров в чеке": "items",
    "Среднее количество отмен": "cancels", "Количество касс": "registers",
    "Регион": "region", "Торговая площадь, категориальный": "size",
    "Дата открытия, категориальный": "age",
}
HISTORY = ["log_daily", "growth", "recent_trend", "season_store", "season_deviation", "calendar_month"]
STORE = ["size", "age", "region", "registers"]
CHECKS = ["promo_last", "items_last", "cancels_last", "promo_change", "items_change", "cancels_change"]
GROUPS = {"history": HISTORY, "store": HISTORY + STORE, "full": HISTORY + STORE + CHECKS}
CATEGORIES = ["calendar_month", "size", "age", "region"]
BASELINES = ["previous", "calendar", "seasonal"]


def load_history():
    raw = pd.read_csv(DATA, usecols=list(COLUMNS)).rename(columns=COLUMNS)
    raw["date"] = pd.PeriodIndex.from_fields(year=raw.pop("year"), month=raw.pop("month"), freq="M")
    raw = raw.sort_values(["new_id", "date"]).reset_index(drop=True)
    dates = pd.period_range("2023-01", "2025-02", freq="M")
    if (raw.duplicated(["new_id", "date"]).any() or raw.new_id.nunique() != 18657
            or set(raw.date) != set(dates) or len(raw) != 18657 * len(dates)):
        raise ValueError("Ожидалась полная панель финала за 26 месяцев")
    if raw.isna().any().any() or not (raw.actual > 0).all():
        raise ValueError("Пропуск в используемых полях или неположительный РТО")
    return raw


def make_panel(history):
    """Добавить прогнозный месяц. Каждая строка использует только более ранние наблюдения."""
    future = history.loc[history.date == history.date.max(), ["new_id", "date"]].copy()
    future["date"] += 1
    data = pd.concat([history, future], ignore_index=True).sort_values(["new_id", "date"])
    shops = data.groupby("new_id", sort=False)
    days = data.date.dt.days_in_month
    data["daily"] = data.actual / days
    last_daily = shops.daily.shift(1)
    prior_daily = shops.daily.shift(2)
    third_daily = shops.daily.shift(3)
    seasonal_ratio = shops.daily.shift(12) / shops.daily.shift(13)
    network_ratio = seasonal_ratio.groupby(data.date).transform("median")

    panel = data[["new_id", "date", "actual"]].copy()
    panel["previous"] = shops.actual.shift(1)
    panel["calendar"] = last_daily * days
    panel["seasonal"] = panel.calendar * (0.3 * seasonal_ratio + 0.7 * network_ratio)
    panel["log_daily"] = np.log(last_daily)
    panel["growth"] = np.log(last_daily / prior_daily)
    panel["recent_trend"] = np.log(3 * last_daily / (last_daily + prior_daily + third_daily))
    panel["season_store"] = np.log(seasonal_ratio)
    panel["season_deviation"] = np.log(seasonal_ratio / network_ratio)
    panel["calendar_month"] = data.date.dt.month.astype(str)
    for col in STORE:
        panel[col] = shops[col].shift(1)
    for col in ["promo", "items", "cancels"]:
        last = np.log1p(shops[col].shift(1))
        panel[col + "_last"] = last
        panel[col + "_change"] = last - np.log1p(shops[col].shift(2))
    panel["target"] = np.log(panel.actual / panel.seasonal)
    panel = panel.dropna(subset=["seasonal"]).copy()
    panel["date"] = panel.date.astype(str)
    return panel.sort_values(["date", "new_id"]).reset_index(drop=True)


def split(panel, month):
    return panel.loc[panel.date < month], panel.loc[panel.date == month]


def encode(train, evaluation, group="full"):
    """Fit только на прошлом. Неизвестные категории на новой дате дают нулевые индикаторы."""
    cols = GROUPS[group]
    numbers = [c for c in cols if c not in CATEGORIES]
    categories = [c for c in cols if c in CATEGORIES]
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), numbers),
        ("category", OneHotEncoder(handle_unknown="ignore"), categories),
    ], sparse_threshold=1, verbose_feature_names_out=False)
    x_train = encoder.fit_transform(train[cols]).astype("float32")
    x_eval = encoder.transform(evaluation[cols]).astype("float32")
    return x_train, x_eval, encoder.get_feature_names_out()


def turnover(rows, log_correction):
    prediction = rows.seasonal.to_numpy() * np.exp(np.asarray(log_correction, dtype=float))
    if not (np.isfinite(prediction) & (prediction > 0)).all():
        raise ValueError("Некорректный прогноз РТО")
    return prediction


def mape(actual, prediction):
    return 100 * np.mean(np.abs(np.asarray(prediction) / np.asarray(actual) - 1))


def errors_by_month(predictions, methods):
    rows = []
    for month, block in predictions.groupby("date", sort=True):
        for method in methods:
            ape = 100 * (block[method] / block.actual - 1).abs()
            rows.append((month, method, ape.mean(), 100 * (ape > 10).mean()))
    return pd.DataFrame(rows, columns=["date", "method", "mape", "over10_pct"])


def write_forecasts(parts, method):
    """Сохраняем ключи во всех файлах, чтобы сравнение не зависело от порядка строк."""
    predictions = pd.concat(parts, ignore_index=True)
    if predictions.duplicated(["new_id", "date"]).any():
        raise ValueError("Повтор прогноза для магазина и месяца")
    predictions.to_csv(RESULTS / f"{method}_predictions.csv.gz", index=False)


def forecast_rows(rows, prediction, name):
    return rows[["new_id", "date"]].assign(**{name: prediction})
