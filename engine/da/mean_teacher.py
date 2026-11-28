"""Minimal mean-teacher helpers for inference packaging (no ETF/CSPA)."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

_NORM_MEAN = None
_NORM_STD = None


def set_normalize_stats(mean, std):
    global _NORM_MEAN, _NORM_STD
    _NORM_MEAN, _NORM_STD = mean, std


def get_normalize_stats():
    return _NORM_MEAN, _NORM_STD


def normalize(images: torch.Tensor) -> torch.Tensor:
    if _NORM_MEAN is None or _NORM_STD is None:
        return images
    mean = images.new_tensor(_NORM_MEAN).view(1, -1, 1, 1)
    std = images.new_tensor(_NORM_STD).view(1, -1, 1, 1)
    return (images - mean) / std


def lpld_kl_loss(*args, **kwargs):
    raise RuntimeError("LPLD training helpers are not included in this public release.")


def prepare_student_batch(*args, **kwargs):
    raise RuntimeError("Mean-teacher training helpers are not included in this public release.")


class CycleLoader:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Mean-teacher training helpers are not included in this public release.")
