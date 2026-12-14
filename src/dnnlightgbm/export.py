"""Export the fitted PyTorch scorer as one self-contained ONNX file."""

import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .inference import FORMAT, OnnxRanker


def export_onnx(model, path):
    try:
        import onnx
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise ImportError("Install dnnlightgbm[onnx] for ONNX export") from exc

    path = Path(path)
    # Keep the caller's device, dtype and training state unchanged.
    scorer = copy.deepcopy(model).cpu().float().eval()
    if (
        not all(torch.isfinite(t).all() for t in scorer.state_dict().values())
        or (scorer.scale <= 0).any()
    ):
        raise ValueError("invalid model weights or normalization statistics")
    sample = torch.stack((scorer.mean, scorer.mean + scorer.scale, scorer.mean - scorer.scale))
    program = torch.onnx.export(
        scorer,
        (sample,),
        dynamo=True,
        input_names=["features"],
        output_names=["scores"],
        dynamic_shapes=({0: torch.export.Dim("documents")},),
        opset_version=18,
        external_data=False,
        verbose=False,
    )
    graph = program.model_proto
    # Drop exporter diagnostics such as local source paths.
    graph.graph.ClearField("metadata_props")
    for node in graph.graph.node:
        node.ClearField("metadata_props")
    onnx.helper.set_model_props(
        graph,
        {
            "format": FORMAT,
            "feature_names": json.dumps(scorer.feature_names),
            "best_epoch": str(scorer.best_epoch),
        },
    )
    onnx.checker.check_model(graph)
    # Verify a singleton and a batch before replacing any existing artifact.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "model.onnx"
        onnx.save_model(graph, staged)
        runtime = OnnxRanker.load(staged)
        for x in (sample[:1], sample):
            np.testing.assert_allclose(
                runtime.predict(x.numpy()), scorer.predict(x).numpy(), rtol=1e-5, atol=1e-5
            )
        staged.replace(path)
