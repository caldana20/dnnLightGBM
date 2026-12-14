"""Portable ONNX inference. This module only needs NumPy and ONNX Runtime."""

import json

import numpy as np

FORMAT = "dnnlightgbm.ranker.v1"


def _feature_matrix(frame):
    invalid = [name for name, dtype in frame.dtypes.items() if dtype.kind not in "biuf"]
    if invalid:
        raise ValueError(f"expected numeric feature columns, check {invalid}")
    return np.array(frame.to_numpy(dtype=np.float32, na_value=np.nan), order="C", copy=True)


class OnnxRanker:
    """Reusable CPU inference session for an exported float32 document scorer."""

    def __init__(self, session):
        metadata = session.get_modelmeta().custom_metadata_map
        if metadata.get("format") != FORMAT:
            raise ValueError("unsupported ranker format or version")
        names = json.loads(metadata.get("feature_names", "null"))
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(x, str) and x for x in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("invalid feature names in ONNX model")
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].name != "features"
            or inputs[0].type != "tensor(float)"
            or len(inputs[0].shape) != 2
            or isinstance(inputs[0].shape[0], int)
            or inputs[0].shape[1] != len(names)
            or len(outputs) != 1
            or outputs[0].name != "scores"
            or outputs[0].type != "tensor(float)"
            or len(outputs[0].shape) != 1
        ):
            raise ValueError("ONNX inputs or outputs do not match the ranking schema")
        self.feature_names = tuple(names)
        self._session = session

    @classmethod
    def load(cls, path):
        """Load a trusted model once at service startup."""
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError("Install onnxruntime to load ONNX rankers") from exc
        return cls(ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]))

    def predict(self, features, *, feature_names=None, batch_size=8192):
        """Return one score per row. Supply column names to check feature order."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if hasattr(features, "columns") and tuple(features.columns) != self.feature_names:
            raise ValueError("DataFrame columns must match trained feature names and order")
        if feature_names is not None and tuple(feature_names) != self.feature_names:
            raise ValueError("feature names and order must match training")
        if hasattr(features, "columns") and hasattr(features, "iloc"):
            features = _feature_matrix(features)
        x = np.asarray(features)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names) or x.dtype.kind not in "iuf":
            raise ValueError("expected a real numeric matrix matching the trained feature count")
        scores = np.empty(len(x), dtype=np.float32)
        for start in range(0, len(x), batch_size):
            rows = slice(start, start + batch_size)
            batch = np.ascontiguousarray(x[rows], dtype=np.float32)
            if not np.isfinite(batch).all():
                raise ValueError("features must be finite float32 values")
            (values,) = self._session.run(["scores"], {"features": batch})
            if values.shape != (len(batch),) or not np.isfinite(values).all():
                raise FloatingPointError("expected one finite score per document")
            scores[rows] = values
        return scores
