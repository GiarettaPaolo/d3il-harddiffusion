from __future__ import annotations

import json
import os
from pathlib import Path

import torch


class BaseWorkspace:
    include_keys = ()

    def __init__(self, cfg, output_dir=None):
        self.cfg = cfg
        self.output_dir = Path(output_dir or os.getcwd())
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def state_dict(self):
        payload = {}
        for key in self.include_keys:
            payload[key] = getattr(self, key)
        return payload

    def save_checkpoint(self, path: str):
        payload = self.state_dict()
        payload["model"] = self.model.state_dict()
        payload["optimizer"] = self.optimizer.state_dict()
        payload["normalizer"] = self.model.normalizer.state_dict()
        if getattr(self, "ema_model", None) is not None:
            payload["ema_model"] = self.ema_model.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path: str):
        payload = torch.load(path, map_location="cpu")
        for key in self.include_keys:
            if key in payload:
                setattr(self, key, payload[key])
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if "normalizer" in payload:
            self.model.normalizer.load_state_dict(payload["normalizer"])
        if getattr(self, "ema_model", None) is not None and "ema_model" in payload:
            self.ema_model.load_state_dict(payload["ema_model"])
            if "normalizer" in payload:
                self.ema_model.normalizer.load_state_dict(payload["normalizer"])
        return payload

    def append_log(self, data: dict):
        with open(self.output_dir / "logs.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(data) + "\n")
