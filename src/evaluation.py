"""Shared evaluation for every deep model."""

import torch
import torch.nn as nn

from src.config import NUM_CLASSES
from src.metrics import compute_metrics


@torch.no_grad()
def predict(model, loader, device):
    """Return (predictions, targets, mean cross-entropy loss) over a loader."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    preds, targets = [], []
    total_loss, n = 0.0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x).float()

        total_loss += criterion(logits, y).item()
        n += y.size(0)
        preds.append(logits.argmax(1).cpu())
        targets.append(y.cpu())

    return torch.cat(preds).numpy(), torch.cat(targets).numpy(), total_loss / max(n, 1)


def evaluate(model, loader, device, num_classes=NUM_CLASSES):
    """Metrics from src.metrics.compute_metrics plus the mean loss."""
    y_pred, y_true, loss = predict(model, loader, device)
    metrics = compute_metrics(y_true, y_pred, num_classes)
    metrics["loss"] = float(loss)
    return metrics


@torch.no_grad()
def predict_images(model, images, device, batch_size=512, return_probs=False):
    """Predicted labels for a uint8 image tensor (N, C, H, W) with values 0-255.

    Used for the in-memory (clean and corrupted) test sets of the robustness
    benchmark. Returns a numpy array, plus softmax probabilities (N, classes)
    when return_probs=True.
    """
    model.eval()
    preds, probs = [], []
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].to(device, non_blocking=True).float().div_(255)
        logits = model(x).float()
        preds.append(logits.argmax(1).cpu())
        if return_probs:
            probs.append(logits.softmax(1).cpu())
    preds = torch.cat(preds).numpy()
    return (preds, torch.cat(probs).numpy()) if return_probs else preds


class TorchPredictor:
    """Callable wrapper: uint8 images -> predicted labels, for a trained model."""

    def __init__(self, model, device, batch_size=512):
        self.model, self.device, self.batch_size = model, device, batch_size

    def __call__(self, images):
        return predict_images(self.model, images, self.device, self.batch_size)
