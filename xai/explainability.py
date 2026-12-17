import numpy as np
import pandas as pd


class GroundwaterSHAP:
    """
    SHAP explainability for the trained LightGBM groundwater
    classification model.

    Uses LightGBM's native TreeSHAP (pred_contrib=True), which
    supports pandas categorical features without any encoding.
    """

    def __init__(self, model, background_data, feature_names=None):

        self.model = model
        self.background_data = pd.DataFrame(background_data).copy()

        self.feature_names = (
            list(feature_names)
            if feature_names is not None
            else list(self.background_data.columns)
        )

        self.background_data = self.background_data[self.feature_names]

        self.booster = getattr(model, "booster_", None)

        if self.booster is None:
            raise ValueError(
                "A trained LightGBM model with a booster is required."
            )

        # Fail early (so the app can show a clear message)
        self._get_shap_values(self.background_data.head(1))

    def _get_shap_values(self, X):
        """
        Returns SHAP values with shape (samples, features, classes).
        """

        X = pd.DataFrame(X).copy()
        X = X[self.feature_names]

        contrib = np.asarray(
            self.booster.predict(X, pred_contrib=True)
        )

        n_samples = X.shape[0]
        n_features = len(self.feature_names)
        n_classes = len(self.model.classes_)

        if n_classes > 2:
            # Layout: [class0 feats..., class0 bias, class1 feats..., ...]
            expected = n_classes * (n_features + 1)

            if contrib.shape != (n_samples, expected):
                raise ValueError(
                    f"Unexpected SHAP output shape: {contrib.shape}"
                )

            contrib = contrib.reshape(
                n_samples, n_classes, n_features + 1
            )

            # Drop bias term, move to (samples, features, classes)
            return contrib[:, :, :n_features].transpose(0, 2, 1)

        # Binary / regression: (samples, features + 1)
        if contrib.shape != (n_samples, n_features + 1):
            raise ValueError(
                f"Unexpected SHAP output shape: {contrib.shape}"
            )

        return contrib[:, :n_features]

    def global_importance(self, X, class_index=None):

        shap_values = self._get_shap_values(X)

        if shap_values.ndim == 3:
            if class_index is not None:
                values = shap_values[:, :, class_index]
                importance = np.mean(np.abs(values), axis=0)
            else:
                # Mean |SHAP| over samples, then averaged over classes
                importance = np.mean(
                    np.mean(np.abs(shap_values), axis=0), axis=-1
                )
        else:
            importance = np.mean(np.abs(shap_values), axis=0)

        result = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": importance
        })

        return result.sort_values(
            by="Importance",
            ascending=False
        ).reset_index(drop=True)

    def local_explanation(self, X, class_index=None):

        X = pd.DataFrame(X).copy()
        X = X[self.feature_names]

        shap_values = self._get_shap_values(X)

        if shap_values.ndim == 3:

            if class_index is None:
                raise ValueError(
                    "Provide class_index for multiclass explanation."
                )

            values = shap_values[0, :, class_index]

        else:
            values = shap_values[0, :]

        # Convert to strings so the column has a single type
        # (numbers and category names are mixed otherwise,
        # which breaks st.dataframe).
        feature_values = []

        for value in X.iloc[0].tolist():
            if isinstance(value, (int, float, np.integer, np.floating)):
                feature_values.append(
                    "NaN" if pd.isna(value) else f"{float(value):.4f}"
                )
            else:
                feature_values.append(str(value))

        result = pd.DataFrame({
            "Feature": self.feature_names,
            "Feature Value": feature_values,
            "SHAP Value": values
        })

        result["Impact"] = np.where(
            result["SHAP Value"] >= 0,
            "Positive",
            "Negative"
        )

        result["Absolute Impact"] = np.abs(result["SHAP Value"])

        return result.sort_values(
            by="Absolute Impact",
            ascending=False
        ).reset_index(drop=True)

    def get_class_count(self, X):

        values = self._get_shap_values(X)

        if values.ndim == 3:
            return values.shape[2]

        return 1