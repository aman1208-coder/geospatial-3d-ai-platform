"""Reproducible PyTorch LSTM pipeline forecasting road-segment speed (`speed_kph`) at +15m."""

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from routing.data.schema import LSTM_SEQUENCE_FEATURES


@dataclass(frozen=True)
class LSTMHyperparameters:
    input_size: int = len(LSTM_SEQUENCE_FEATURES)
    hidden_size: int = 32
    num_layers: int = 2
    dropout: float = 0.10
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 25
    patience: int = 5
    seed: int = 42
    cpu_threads: int = 2


class SegmentSpeedLSTMNet(nn.Module):
    """2-layer causal LSTM with residual delta head anchored on latest observed speed."""

    def __init__(
        self,
        *,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.delta_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x_scaled: torch.Tensor, last_raw_speed: torch.Tensor) -> torch.Tensor:
        seq_out, _ = self.lstm(x_scaled)
        last_hidden = seq_out[:, -1, :]
        delta = self.delta_head(last_hidden).squeeze(-1)
        return torch.clamp(last_raw_speed + delta, min=1.0, max=180.0)


class SegmentSpeedLSTMForecaster:
    """Seeded, thread-capped PyTorch LSTM trainer and inference wrapper."""

    def __init__(
        self,
        params: LSTMHyperparameters | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        self.params = params or LSTMHyperparameters()
        self.device = torch.device(
            device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        )
        self.model: SegmentSpeedLSTMNet | None = None
        self.best_epoch: int = 0
        self.best_val_loss: float = float("inf")

    def _seed_everything(self) -> None:
        torch.set_num_threads(self.params.cpu_threads)
        np.random.seed(self.params.seed)
        torch.manual_seed(self.params.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.params.seed)

    def fit(
        self,
        *,
        X_train_scaled: np.ndarray,
        last_speed_train: np.ndarray,
        y_train: np.ndarray,
        X_val_scaled: np.ndarray,
        last_speed_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "SegmentSpeedLSTMForecaster":
        self._seed_everything()
        net = SegmentSpeedLSTMNet(
            input_size=X_train_scaled.shape[-1],
            hidden_size=self.params.hidden_size,
            num_layers=self.params.num_layers,
            dropout=self.params.dropout,
        ).to(self.device)

        train_ds = TensorDataset(
            torch.from_numpy(X_train_scaled.astype(np.float32)),
            torch.from_numpy(last_speed_train.astype(np.float32)),
            torch.from_numpy(y_train.astype(np.float32)),
        )
        gen = torch.Generator()
        gen.manual_seed(self.params.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.params.batch_size,
            shuffle=True,
            generator=gen,
        )

        x_val_t = torch.from_numpy(X_val_scaled.astype(np.float32)).to(self.device)
        s_val_t = torch.from_numpy(last_speed_val.astype(np.float32)).to(self.device)
        y_val_t = torch.from_numpy(y_val.astype(np.float32)).to(self.device)

        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=self.params.learning_rate,
            weight_decay=self.params.weight_decay,
        )
        criterion = nn.MSELoss()

        best_state = copy.deepcopy(net.state_dict())
        best_val = float("inf")
        best_ep = 0
        no_improve = 0

        for epoch in range(1, self.params.max_epochs + 1):
            net.train()
            for bx, bs, by in train_loader:
                bx = bx.to(self.device)
                bs = bs.to(self.device)
                by = by.to(self.device)
                optimizer.zero_grad()
                preds = net(bx, bs)
                loss = criterion(preds, by)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
                optimizer.step()

            net.eval()
            with torch.no_grad():
                val_preds = net(x_val_t, s_val_t)
                val_loss = float(criterion(val_preds, y_val_t).item())

            if val_loss + 1e-5 < best_val:
                best_val = val_loss
                best_ep = epoch
                best_state = copy.deepcopy(net.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.params.patience:
                    break

        net.load_state_dict(best_state)
        net.eval()
        self.model = net
        self.best_epoch = best_ep
        self.best_val_loss = round(best_val, 6)
        return self

    def predict(self, X_scaled: np.ndarray, last_raw_speed: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SegmentSpeedLSTMForecaster has not been fitted or loaded.")
        torch.set_num_threads(self.params.cpu_threads)
        self.model.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(X_scaled.astype(np.float32)).to(self.device)
            s_t = torch.from_numpy(last_raw_speed.astype(np.float32)).to(self.device)
            out = self.model(x_t, s_t).cpu().numpy().astype(np.float32)
        return np.clip(out, 1.0, 180.0)

    def save(self, target_dir: Path) -> dict[str, Path]:
        if self.model is None:
            raise RuntimeError("Cannot save unfitted SegmentSpeedLSTMForecaster.")
        target_dir.mkdir(parents=True, exist_ok=True)
        weights_path = target_dir / "lstm_weights.pt"
        cfg_path = target_dir / "lstm_config.json"
        torch.save(self.model.state_dict(), weights_path)
        meta = {
            "hyperparameters": asdict(self.params),
            "best_epoch": self.best_epoch,
            "best_val_mse": self.best_val_loss,
        }
        cfg_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"weights": weights_path, "config": cfg_path}

    @classmethod
    def load(cls, target_dir: Path, *, device: str = "cpu") -> "SegmentSpeedLSTMForecaster":
        cfg_path = target_dir / "lstm_config.json"
        weights_path = target_dir / "lstm_weights.pt"
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        params = LSTMHyperparameters(**raw_cfg["hyperparameters"])
        inst = cls(params=params, device=device)
        net = SegmentSpeedLSTMNet(
            input_size=params.input_size,
            hidden_size=params.hidden_size,
            num_layers=params.num_layers,
            dropout=params.dropout,
        ).to(inst.device)
        state = torch.load(weights_path, map_location=inst.device, weights_only=True)
        net.load_state_dict(state)
        net.eval()
        inst.model = net
        inst.best_epoch = int(raw_cfg.get("best_epoch", 0))
        inst.best_val_loss = float(raw_cfg.get("best_val_mse", 0.0))
        return inst
