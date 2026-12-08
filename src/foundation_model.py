"""Run Chronos on CPU and cache forecasts by model, horizon and input values."""
import hashlib
from pathlib import Path

import numpy as np


class Foundation:
    def __init__(self, model, batch_size, horizon, cache: Path):
        self.model = model
        self.batch_size = batch_size
        self.horizon = horizon
        self.cache = cache
        self.pipeline = None
        self.weights_sha256 = None
        local_weights = Path(model) / "model.safetensors"
        if local_weights.is_file():
            with local_weights.open("rb") as source:
                self.weights_sha256 = hashlib.file_digest(source, "sha256").hexdigest()

    def predict(self, context, use_cache=True):
        pm25 = np.ascontiguousarray(context[:, :, 0], dtype=np.float32)
        identity = self.weights_sha256 or self.model
        digest = hashlib.sha256(f"{identity}|{self.horizon}|{pm25.shape}".encode())
        digest.update(pm25.tobytes())
        path = self.cache / f"{digest.hexdigest()}.npy"
        if use_cache and path.is_file():
            return np.load(path, allow_pickle=False)

        import torch
        from chronos import BaseChronosPipeline

        if self.pipeline is None:
            torch.set_num_threads(1)
            self.pipeline = BaseChronosPipeline.from_pretrained(
                self.model, device_map="cpu", dtype=torch.float32,
            )
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(pm25), self.batch_size):
                inputs = torch.from_numpy(pm25[start:start + self.batch_size])
                quantiles, _ = self.pipeline.predict_quantiles(
                    inputs, prediction_length=self.horizon, quantile_levels=[0.5],
                )
                predictions.append(quantiles[..., 0].cpu().numpy())
        result = np.concatenate(predictions)
        if result.shape != (len(pm25), self.horizon) or not np.isfinite(result).all():
            raise ValueError("Unexpected Chronos forecast shape or non-finite forecast")
        if use_cache:
            self.cache.mkdir(parents=True, exist_ok=True)
            np.save(path, result, allow_pickle=False)
        return result
