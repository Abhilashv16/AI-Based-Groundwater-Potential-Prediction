
import numpy as np
import pandas as pd
import shap


class GroundwaterSHAP:

    def __init__(
        self,
        model,
        background_data,
        feature_names=None
    ):

        self.model = model

        self.background_data = pd.DataFrame(
            background_data
        ).copy()

        self.feature_names = (
            list(feature_names)
            if feature_names is not None
            else list(self.background_data.columns)
        )

        self.background_data = self.background_data[
            self.feature_names
        ]

        self.explainer = shap.TreeExplainer(
            self.model,
            data=self.background_data,
            feature_perturbation="interventional",
            model_output="raw"
        )

    def _get_shap_values(self, X):

        X = pd.DataFrame(X).copy()
        X = X[self.feature_names]

        explanation = self.explainer(X)

        values = np.asarray(explanation.values)

        if values.ndim not in (2, 3):
            raise ValueError(
                f"Unexpected SHAP dimensions: {values.shape}"
            )

        return values

    def global_importance(
        self,
        X,
        class_index=None
    ):

        values = self._get_shap_values(X)

        if values.ndim == 3:

            if class_index is not None:

                values = values[:, :, class_index]

            else:

                # Average absolute importance across all classes.
                importance = np.mean(
                    np.abs(values),
                    axis=(0, 2)
                )

        if values.ndim == 2:

            importance = np.mean(
                np.abs(values),
                axis=0
            )

        elif values.ndim == 3:

            importance = np.mean(
                np.abs(values),
                axis=0
            )

        result = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": importance
        })

        return (
            result
            .sort_values(
                "Importance",
                ascending=False
            )
            .reset_index(drop=True)
        )

    def local_explanation(
        self,
        X,
        class_index=None
    ):

        X = pd.DataFrame(X).copy()
        X = X[self.feature_names]

        values = self._get_shap_values(X)

        if values.shape[0] != 1:
            raise ValueError(
                "Local explanation requires exactly one prediction."
            )

        if values.ndim == 3:

            if class_index is None:
                raise ValueError(
                    "Class index is required for multiclass SHAP."
                )

            shap_values = values[0, :, class_index]

        else:

            shap_values = values[0, :]

        result = pd.DataFrame({
            "Feature": self.feature_names,
            "Feature Value": X.iloc[0].values,
            "SHAP Value": shap_values
        })

        result["Impact"] = np.where(
            result["SHAP Value"] >= 0,
            "Positive",
            "Negative"
        )

        result["Absolute Impact"] = np.abs(
            result["SHAP Value"]
        )

        return (
            result
            .sort_values(
                "Absolute Impact",
                ascending=False
            )
            .reset_index(drop=True)
        )
