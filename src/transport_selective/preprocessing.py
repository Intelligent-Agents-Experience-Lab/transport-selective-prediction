from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def feature_types(config: dict[str, Any], feature_panel: list[str]) -> tuple[list[str], list[str]]:
    continuous = [
        feature for feature in config["data"]["predictors"]["continuous"]
        if feature in feature_panel
    ]
    categorical = [
        feature for feature in config["data"]["predictors"]["categorical"]
        if feature in feature_panel
    ]
    return continuous, categorical


def build_preprocessor(
    config: dict[str, Any], feature_panel: list[str], *, dense: bool = False
) -> ColumnTransformer:
    continuous, categorical = feature_types(config, feature_panel)
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent", add_indicator=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    return ColumnTransformer(
        [
            ("continuous", numeric_pipeline, continuous),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_logistic_model(
    config: dict[str, Any], feature_panel: list[str], x_train, y_train, seed: int
) -> GridSearchCV:
    model_config = config["analysis"]["logistic_regression"]
    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(config, feature_panel)),
            (
                "model",
                LogisticRegression(
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=int(model_config["max_iter"]),
                    random_state=seed,
                ),
            ),
        ]
    )
    cross_validation = StratifiedKFold(
        n_splits=int(model_config["cv_folds"]), shuffle=True, random_state=seed
    )
    search = GridSearchCV(
        pipeline,
        {"model__C": list(model_config["c_grid"])},
        scoring=model_config["scoring"],
        cv=cross_validation,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    return search.fit(x_train[feature_panel], y_train)


def build_secondary_model(
    config: dict[str, Any], feature_panel: list[str], model_name: str, seed: int
) -> Pipeline:
    if model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        dense = False
    elif model_name == "gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            random_state=seed,
        )
        dense = True
    else:
        raise ValueError(f"Unsupported secondary model: {model_name}")
    return Pipeline(
        [
            ("preprocess", build_preprocessor(config, feature_panel, dense=dense)),
            ("model", estimator),
        ]
    )

