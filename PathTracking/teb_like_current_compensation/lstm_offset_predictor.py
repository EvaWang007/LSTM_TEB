"""LSTM inference helper for current-induced offset prediction."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional runtime dependency
    torch = None
    nn = None
    F = None


def build_windows(x_data: np.ndarray, y_data: np.ndarray, window_size: int = 20):
    xs, ys = [], []
    for step in range(window_size - 1, x_data.shape[0]):
        xs.append(x_data[step - window_size + 1: step + 1])
        ys.append(y_data[step])
    return np.asarray(xs), np.asarray(ys)


if nn is not None:
    class PureLSTMRegressor(nn.Module):
        def __init__(self, input_dim: int = 5, hidden_dim: int = 128,
                     num_layers: int = 2, dropout: float = 0.2):
            super().__init__()
            lstm_dropout = dropout if num_layers > 1 else 0.0
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=lstm_dropout,
                batch_first=True,
            )
            self.fc1 = nn.Linear(hidden_dim, hidden_dim)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden_dim, 2)

        def forward(self, x_seq):
            h_value, _ = self.lstm(x_seq)
            h_last = h_value[:, -1, :]
            y_value = F.relu(self.fc1(h_last))
            y_value = self.drop(y_value)
            y_value = self.fc2(y_value)
            return y_value
else:  # pragma: no cover - only used when torch is unavailable
    class PureLSTMRegressor:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required to construct PureLSTMRegressor.")


def path_to_motion_features(path_xy: np.ndarray, dt: float) -> np.ndarray:
    path_xy = np.asarray(path_xy, dtype=float)
    if len(path_xy) == 0:
        return np.zeros((0, 5), dtype=float)

    features = np.zeros((len(path_xy), 5), dtype=float)
    features[:, 0:2] = path_xy

    velocities = np.zeros(len(path_xy), dtype=float)
    headings = np.zeros(len(path_xy), dtype=float)
    accels = np.zeros(len(path_xy), dtype=float)

    for index in range(1, len(path_xy)):
        dx_value = path_xy[index, 0] - path_xy[index - 1, 0]
        dy_value = path_xy[index, 1] - path_xy[index - 1, 1]
        velocities[index] = np.hypot(dx_value, dy_value) / max(dt, 1e-6)
        headings[index] = np.arctan2(dy_value, dx_value)

    if len(path_xy) > 1:
        velocities[0] = velocities[1]
        headings[0] = headings[1]

    for index in range(1, len(path_xy)):
        accels[index] = (velocities[index] - velocities[index - 1]) / max(dt, 1e-6)

    if len(path_xy) > 1:
        accels[0] = accels[1]

    features[:, 2] = velocities
    features[:, 3] = accels
    features[:, 4] = headings
    return features


class LSTMOffsetPredictor:
    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        self.enabled = False
        self.window_size = 20
        self.feature_order = ["x", "y", "v", "a", "theta"]
        self.device_name = device or "cpu"
        self.model = None
        self.device = None
        self.checkpoint_path = checkpoint_path

        if checkpoint_path is None:
            return
        if torch is None:
            raise ImportError("PyTorch is required to enable the LSTM predictor.")

        checkpoint = torch.load(Path(checkpoint_path), map_location=self.device_name)
        self.window_size = int(checkpoint.get("window_size", self.window_size))
        self.feature_order = checkpoint.get("feature_order", self.feature_order)
        hidden_dim = int(checkpoint.get("hidden_dim", 128))
        num_layers = int(checkpoint.get("num_layers", 2))
        dropout = float(checkpoint.get("dropout", 0.2))
        input_dim = int(checkpoint.get("input_dim", 5))

        self.device = torch.device(self.device_name)
        self.model = PureLSTMRegressor(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.enabled = True

    def predict_offsets(self, history_features: np.ndarray, nominal_traj_xy: np.ndarray,
                        dt: float) -> np.ndarray:
        nominal_traj_xy = np.asarray(nominal_traj_xy, dtype=float)
        if not self.enabled or len(nominal_traj_xy) == 0:
            return np.zeros_like(nominal_traj_xy)

        if len(history_features) < self.window_size:
            pad_count = self.window_size - len(history_features)
            pad_rows = np.repeat(history_features[:1], pad_count, axis=0)
            history_features = np.vstack((pad_rows, history_features))

        feature_window = deque(
            np.asarray(history_features[-self.window_size:], dtype=np.float32),
            maxlen=self.window_size,
        )
        nominal_features = path_to_motion_features(nominal_traj_xy, dt)

        predicted_positions = []
        for step in range(len(nominal_traj_xy)):
            input_tensor = torch.tensor(
                np.asarray(feature_window, dtype=np.float32)[None, :, :],
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                pred_xy = self.model(input_tensor).detach().cpu().numpy()[0]

            predicted_positions.append(pred_xy)

            next_feature = nominal_features[min(step, len(nominal_features) - 1)].copy()
            next_feature[0:2] = pred_xy
            feature_window.append(next_feature.astype(np.float32))

        predicted_positions = np.asarray(predicted_positions, dtype=float)
        return predicted_positions - nominal_traj_xy
