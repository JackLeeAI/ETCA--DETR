"""Minimal DA config loader for the public inference release."""
from __future__ import annotations

from typing import Any, Dict, Optional


class DAConfig:
    """Parse optional `da:` yaml. Public release keeps training modules offline."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = dict(cfg or {})
        self.mean_teacher = bool(cfg.get("mean_teacher", False))
        self.style_align = bool(cfg.get("style_align", False))
        self.etf = bool(cfg.get("etf", cfg.get("etct", False)))
        self.etjc = bool(cfg.get("etjc", False))
        self.cspa = bool(cfg.get("cspa", False))
        self.burn_epochs = int(cfg.get("burn_epochs", 0))
        self.stage2_epochs = int(cfg.get("stage2_epochs", 0))
        self.norm_mean = cfg.get("norm_mean")
        self.norm_std = cfg.get("norm_std")
        # Attributes referenced by solver when disabled
        for name in (
            "self_anchoring", "prototype_align", "visual_proto", "sam_refine",
            "sap", "apr", "native_cue", "lpld_soft", "zoom_in", "sng", "eapa",
            "efbc", "tepls", "fglr", "region_mix", "consensus",
        ):
            setattr(self, name, bool(cfg.get(name, False)))
        self.pseudo_loss_weight = float(cfg.get("pseudo_loss_weight", 1.0))
        self.lr_epoch_offset = int(cfg.get("lr_epoch_offset", 0))
        self.expert_cache = None
        self.etjc_module = None
        self.sat_align_module = None
        self.align = None
        self.visual = None
        self.anchor = None

        enabled = [
            k for k in ("mean_teacher", "etf", "etjc", "cspa", "style_align")
            if getattr(self, k)
        ]
        if enabled:
            raise RuntimeError(
                "Training-time modules " + ", ".join(enabled) +
                " are not included in this public release. "
                "Use the inference configs under configs/inference/ with --test-only."
            )
