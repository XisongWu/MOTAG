"""Frozen paper models. Use build_model() instead of the legacy Net defaults."""
import json
from pathlib import Path
from .model import Net
from .controls import Control

def profiles():
    return json.loads(Path(__file__).with_name("profiles.json").read_text(encoding="utf8"))

def build_model(profile="pan_cancer"):
    cfg = profiles()[profile]
    if cfg["control"]:
        return Control(cfg["control"], **cfg["kwargs"])
    model = Net(**cfg["kwargs"])
    if model.semantic_edge_gate is not None:
        model.semantic_edge_gate.memory_efficient = cfg["edge_checkpointing"]
    return model
