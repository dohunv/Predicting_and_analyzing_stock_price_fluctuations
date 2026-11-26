"""Mô hình chuỗi cho dự báo lợi suất một phiên của từng mã riêng biệt."""
from copy import deepcopy
import math

import torch
from torch import nn


class GateAddNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width, 2 * width), nn.GLU())
        self.norm = nn.LayerNorm(width)

    def forward(self, signal, residual):
        return self.norm(residual + self.gate(signal))


class ResidualNetwork(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(width, width), nn.ELU(),
                                       nn.Linear(width, width), nn.Dropout(0.1))
        self.combine = GateAddNorm(width)

    def forward(self, x):
        return self.combine(self.transform(x), x)


class VariableSelection(nn.Module):
    """Independent scalar embeddings; contextual weights over observed inputs."""
    def __init__(self, count, width):
        super().__init__()
        self.slope = nn.Parameter(torch.randn(count, width) / math.sqrt(width))
        self.bias = nn.Parameter(torch.zeros(count, width))
        self.weights = nn.Sequential(nn.Linear(count, width), ResidualNetwork(width),
                                     nn.Linear(width, count), nn.Softmax(dim=-1))

    def forward(self, x):
        embeddings = torch.tanh(x.unsqueeze(-1) * self.slope + self.bias)
        return (self.weights(x).unsqueeze(-1) * embeddings).sum(dim=-2)


class OneStepTFT(nn.Module):
    """Single-series point TFT with learned embeddings for each forecast step.

    No static ticker embedding is needed when fitting one model per ticker.
    Each decoder query attends to history and decoder states up to its own step.
    """
    def __init__(self, features, width=12, outputs=1, channels=1):
        super().__init__()
        self.select = VariableSelection(features, width)
        self.encoder = nn.LSTM(width, width, batch_first=True)
        self.horizon = nn.Parameter(torch.zeros(1, outputs, width))
        self.decoder = nn.LSTM(width, width, batch_first=True)
        self.local = GateAddNorm(width)
        self.enrich = ResidualNetwork(width)
        self.attend = nn.MultiheadAttention(width, num_heads=1, batch_first=True)
        self.post_attention = GateAddNorm(width)
        self.positionwise = ResidualNetwork(width)
        self.fusion = GateAddNorm(width)
        self.head = nn.Linear(width, channels)

    def forward(self, x):
        selected = self.select(x)
        encoded, state = self.encoder(selected)
        known = self.horizon.expand(x.size(0), -1, -1)
        decoded, _ = self.decoder(known, state)
        local = self.local(torch.cat([encoded, decoded], 1), torch.cat([selected, known], 1))
        memory = self.enrich(local)
        query = memory[:, selected.size(1):]
        mask = None
        if query.size(1) > 1:
            mask = torch.ones(query.size(1), memory.size(1), device=x.device,
                              dtype=torch.bool).triu(diagonal=selected.size(1) + 1)
        attended, _ = self.attend(query, memory, memory, attn_mask=mask, need_weights=False)
        fused = self.positionwise(self.post_attention(attended, query))
        return self.head(self.fusion(fused, local[:, selected.size(1):])).squeeze(-1).squeeze(-1)


class LSTMRegressor(nn.Module):
    def __init__(self, features, tuned=False, outputs=1):
        super().__init__()
        width = 64 if tuned else 32
        self.first = nn.LSTM(features, width, batch_first=True)
        self.second = nn.LSTM(width, width // 2, batch_first=True)
        self.dropout = nn.Dropout(0.2 if tuned else 0.1)
        self.head = nn.Linear(width // 2, outputs)

    def forward(self, x):
        seq, _ = self.first(x)
        seq, _ = self.second(self.dropout(seq))
        return self.head(self.dropout(seq[:, -1])).squeeze(-1)


def fit_predict(name, x, y, train_idx, eval_idx, lookback, tuned, epochs, *,
                validation_close=None, patience=None, history=None):
    """Each index is the last observed bar in its own backward-looking window."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    x = torch.as_tensor(x, device=device, dtype=torch.float32)
    windows = x.unfold(0, lookback, 1).transpose(1, 2)
    idx = torch.as_tensor(train_idx, device=device)
    target = torch.as_tensor(y[train_idx], device=device, dtype=torch.float32)
    center, scale = target.mean(), target.std(unbiased=False).clamp_min(1e-8)
    target = (target - center) / scale
    model = OneStepTFT(x.shape[1]) if name == "TFT" else LSTMRegressor(x.shape[1], tuned)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    forecast_idx = torch.as_tensor(eval_idx, device=device)
    def forecast():
        model.eval()
        with torch.inference_mode():
            batches = [model(windows[b - lookback + 1]) for b in forecast_idx.split(256)]
            return (torch.cat(batches) * scale + center).cpu().numpy()

    if epochs < 1:
        raise ValueError("epochs must be positive")
    if patience is not None:
        if patience < 1 or validation_close is None or history is None:
            raise ValueError("Early stopping requires patience, validation prices and a history list.")
        if train_idx[-1] >= eval_idx[0]:
            raise ValueError("Validation must follow training chronologically.")
        val_returns = y[eval_idx]
        best_rmse, best_epoch, best_state = math.inf, 0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(idx), device=device).split(128):
            optimizer.zero_grad()
            pred = model(windows[idx[batch] - lookback + 1])
            loss = nn.functional.mse_loss(pred, target[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if patience is not None:
            returns = forecast()
            # Same units and observations as the notebook's price RMSE.
            errors = validation_close * (returns - val_returns)
            val_rmse = float((errors ** 2).mean() ** 0.5)
            if not math.isfinite(val_rmse):
                raise FloatingPointError("Non-finite validation RMSE")
            history.append(dict(Epoch=epoch, Val_RMSE=val_rmse))
            if val_rmse < best_rmse:
                best_rmse, best_epoch = val_rmse, epoch
                best_state = deepcopy(model.state_dict())
            elif epoch - best_epoch >= patience:
                break

    if patience is not None:
        model.load_state_dict(best_state)
    return forecast()
