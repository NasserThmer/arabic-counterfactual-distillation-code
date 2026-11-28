"""Teacher (12 blocks) and student (6 blocks kept from the same pre-trained checkpoint)."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_tokenizer(cfg: dict):
    m = cfg["model"]
    return AutoTokenizer.from_pretrained(m["name"], revision=m.get("revision"))


def _encoder_layers(model) -> nn.ModuleList:
    base = getattr(model, model.base_model_prefix)
    return base.encoder.layer


def build_teacher(cfg: dict, seed: int):
    m = cfg["model"]
    torch.manual_seed(seed)  # classifier head initialisation
    model = AutoModelForSequenceClassification.from_pretrained(m["name"], revision=m.get("revision"), num_labels=2)
    if m.get("freeze_embeddings_teacher", False):
        freeze_embeddings(model)
    return model


def build_student(cfg: dict, seed: int):
    """Same checkpoint, keep blocks model.student_layers (zero-based), freeze embeddings.
    The student starts from the *pre-trained* weights, not from the task-trained teacher (plan 4.1).
    Seeding before construction gives every arm within a seed the same initial head."""
    m = cfg["model"]
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(m["name"], revision=m.get("revision"), num_labels=2)
    keep = list(m["student_layers"])
    layers = _encoder_layers(model)
    if max(keep) >= len(layers):
        raise ValueError(f"student_layers {keep} exceed the {len(layers)} teacher blocks")
    getattr(model, model.base_model_prefix).encoder.layer = nn.ModuleList([layers[i] for i in keep])
    model.config.num_hidden_layers = len(keep)
    if m.get("freeze_embeddings", True):
        freeze_embeddings(model)
    return model


def freeze_embeddings(model) -> None:
    for p in getattr(model, model.base_model_prefix).embeddings.parameters():
        p.requires_grad_(False)


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
