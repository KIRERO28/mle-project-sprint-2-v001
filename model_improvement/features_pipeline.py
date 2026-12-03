"""Преобразования sklearn, используемые при обучении и при предсказании."""

import numpy as np
import pandas as pd
from autofeat import AutoFeatRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, PolynomialFeatures


POLYNOMIAL = ["total_area", "rooms", "ceiling_height"]
DISCRETIZE = ["build_year", "latitude", "longitude"]
AUTOMATIC = ["total_area", "living_area", "kitchen_area", "rooms", "ceiling_height"]


def add_apartment_features(data):
    """Признаки объявления, вычисляемые без цены и других строк."""
    data = data.copy()
    area = data.total_area.where(data.total_area > 0)
    rooms = data.rooms.where(data.rooms > 0)
    floors = data.floors_total.where(data.floors_total > 0)
    data["living_share"] = data.living_area / area
    data["kitchen_share"] = data.kitchen_area / area
    data["area_per_room"] = area / rooms
    data["relative_floor"] = data.floor / floors
    data["first_floor"] = (data.floor == 1).astype(int)
    data["last_floor"] = (data.floor == data.floors_total).astype(int)
    # Расстояние до центра Москвы в локальном приближении, в километрах.
    latitude = (data.latitude - 55.7558) * 111.2
    longitude = (data.longitude - 37.6176) * 111.2 * np.cos(np.radians(55.7558))
    data["center_km"] = np.hypot(latitude, longitude)
    return data


class ApartmentFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_apartment_features(X)


class KeepColumns(TransformerMixin, BaseEstimator):
    def __init__(self, names):
        self.names = names

    def fit(self, X, y=None):
        if missing := set(self.names).difference(X.columns):
            raise ValueError(f"Unknown transformed columns: {sorted(missing)}")
        return self

    def transform(self, X):
        return X.loc[:, list(self.names)]


class AutoFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        self.medians_ = X.median()
        self.generator_ = AutoFeatRegressor(
            feateng_steps=1, transformations=("log", "sqrt", "^2"),
            max_gb=0.25, n_jobs=1, verbose=0,
        )
        # Отбор новых признаков проводится внутри обучающей части каждого фолда.
        generated = self.generator_.fit_transform(X.fillna(self.medians_), np.log1p(y))
        self.feature_names_out_ = np.asarray(generated.columns, dtype=object)
        return self

    def transform(self, X):
        return self.generator_.transform(X.fillna(self.medians_)).to_numpy()

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


def feature_steps(use_autofeat=False):
    transformers = [
        ("property_type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["building_type_int"]),
        (
            "polynomial",
            Pipeline([("fill", SimpleImputer(strategy="median")), ("poly", PolynomialFeatures(2, include_bias=False))]),
            POLYNOMIAL,
        ),
        (
            "bins",
            Pipeline([("fill", SimpleImputer(strategy="median")), (
                "discretize",
                KBinsDiscretizer(n_bins=12, encode="ordinal", strategy="quantile", subsample=None),
            )]),
            DISCRETIZE,
        ),
        # Отдельная ветка оставляет исходные координаты и год доступными для деревьев.
        ("continuous_geo", "passthrough", DISCRETIZE),
    ]
    if use_autofeat:
        transformers.append(("automatic", AutoFeatures(), AUTOMATIC))
    transform = ColumnTransformer(transformers, remainder="passthrough").set_output(transform="pandas")
    return [("apartment_features", ApartmentFeatures()), ("transform", transform)]


def make_model(params, *, use_autofeat=False, selected=None):
    steps = feature_steps(use_autofeat)
    if selected is not None:
        steps.append(("selection", KeepColumns(names=selected)))
    params = {"early_stopping": False, **params}
    regressor = HistGradientBoostingRegressor(**params)
    steps.append(("regressor", TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1,
    )))
    return Pipeline(steps)
