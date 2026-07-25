"""Загрузка snapshot-артефактов и воспроизводимый soft-voting инференс."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


class SnapshotPredictor:
    """Ансамбль Decision Tree, Random Forest и CatBoost для инференса."""

    passthrough_columns = ("ID", "Customer_ID", "Month")

    def __init__(
        self,
        tree: Any,
        random_forest: Any,
        catboost: CatBoostClassifier,
        metadata: dict[str, Any],
    ) -> None:
        self.tree = tree
        self.random_forest = random_forest
        self.catboost = catboost
        self.metadata = metadata

        self.model_version = str(metadata["model_version"])
        self.class_order = list(metadata["class_order"])
        self.feature_columns = list(metadata["feature_columns"])
        self.categorical_features = list(metadata["categorical_features"])
        self.voting_members = list(metadata["voting_members"])
        self.voting_weights = np.asarray(metadata["voting_weights"], dtype=float)

        self._validate_metadata()

    @classmethod
    def load(cls, artifact_dir: str | Path) -> SnapshotPredictor:
        """Загрузить ансамбль и metadata из директории snapshot."""
        artifact_dir = Path(artifact_dir)
        metadata_path = artifact_dir / "metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError(f"Не найден metadata-файл: {metadata_path}")

        with metadata_path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)

        artifacts = metadata["artifacts"]
        tree_path = artifact_dir / artifacts["decision_tree"]
        random_forest_path = artifact_dir / artifacts["random_forest"]
        catboost_path = artifact_dir / artifacts["catboost"]

        missing_artifacts = [
            path for path in (tree_path, random_forest_path, catboost_path)
            if not path.is_file()
        ]
        if missing_artifacts:
            missing = ", ".join(str(path) for path in missing_artifacts)
            raise FileNotFoundError(f"Не найдены артефакты модели: {missing}")

        tree = joblib.load(tree_path)
        random_forest = joblib.load(random_forest_path)

        catboost = CatBoostClassifier()
        catboost.load_model(catboost_path)

        return cls(tree, random_forest, catboost, metadata)

    def predict_proba(self, data: pd.DataFrame) -> pd.DataFrame:
        """Вернуть усреднённые вероятности в зафиксированном порядке классов."""
        features = self._prepare_features(data)
        catboost_features = features.copy()
        catboost_features[self.categorical_features] = (
            catboost_features[self.categorical_features].astype(str)
        )

        models = {
            "decision_tree": self.tree,
            "random_forest": self.random_forest,
            "catboost": self.catboost,
        }
        model_inputs = {
            "decision_tree": features,
            "random_forest": features,
            "catboost": catboost_features,
        }

        probability_matrices = []
        for member in self.voting_members:
            model = models[member]
            model_probabilities = pd.DataFrame(
                model.predict_proba(model_inputs[member]),
                columns=model.classes_,
                index=data.index,
            )
            probability_matrices.append(
                model_probabilities[self.class_order].to_numpy()
            )

        averaged_probabilities = np.average(
            np.stack(probability_matrices),
            axis=0,
            weights=self.voting_weights,
        )

        return pd.DataFrame(
            averaged_probabilities,
            columns=self.class_order,
            index=data.index,
        )

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Вернуть идентификаторы, вероятности, класс и версию модели."""
        probabilities = self.predict_proba(data)
        available_passthrough = [
            column for column in self.passthrough_columns
            if column in data.columns
        ]
        result = data[available_passthrough].copy()

        for class_name in self.class_order:
            result[f"{class_name}_probability"] = probabilities[class_name]

        result["predicted_class"] = probabilities.idxmax(axis=1)
        result["max_probability"] = probabilities.max(axis=1)
        result["model_version"] = self.model_version

        return result

    def _prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Входные данные должны быть pandas DataFrame.")
        if data.empty:
            raise ValueError("Входной DataFrame не должен быть пустым.")

        duplicate_columns = data.columns[data.columns.duplicated()].tolist()
        if duplicate_columns:
            raise ValueError(f"Обнаружены повторяющиеся столбцы: {duplicate_columns}")

        missing_columns = [
            column for column in self.feature_columns
            if column not in data.columns
        ]
        if missing_columns:
            raise ValueError(f"Отсутствуют обязательные признаки: {missing_columns}")

        return data[self.feature_columns].copy()

    def _validate_metadata(self) -> None:
        supported_members = {"decision_tree", "random_forest", "catboost"}
        unknown_members = set(self.voting_members) - supported_members
        if unknown_members:
            raise ValueError(
                f"В metadata указаны неизвестные модели: {sorted(unknown_members)}"
            )
        if len(self.voting_members) != len(self.voting_weights):
            raise ValueError("Количество voting-моделей и весов не совпадает.")
        if np.any(self.voting_weights < 0) or self.voting_weights.sum() <= 0:
            raise ValueError(
                "Voting-веса должны быть неотрицательными и иметь сумму > 0."
            )

        missing_categorical = (
            set(self.categorical_features) - set(self.feature_columns)
        )
        if missing_categorical:
            raise ValueError(
                "Категориальные признаки отсутствуют в полном списке признаков: "
                f"{sorted(missing_categorical)}"
            )
