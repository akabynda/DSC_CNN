"""Run a trained reader on plain image files: no labels, and a plot it cannot read gives a row of NaN."""
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from common import ROOT, load_ink
from models import MODELS
from train import model_input


def blank_input(kind):
    """An all-zero input, used for a plot whose axes box was not found; its row is marked unreadable afterwards."""
    return model_input(kind, _blank_ink()) if kind == "e2e" else {
        "curve": torch.zeros(1, 256, 1024), "xstrip": torch.zeros(1, 88, 1024),
        "ystrip": torch.zeros(1, 512, 160), "title": torch.zeros(1, 56, 1024)}


def _blank_ink():
    return np.zeros((600, 900), dtype=np.float32)


class Images(Dataset):
    """Yields (inputs, readable flag)."""

    def __init__(self, paths, kind):
        self.paths = list(paths)
        self.kind = kind

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return model_input(self.kind, load_ink(self.paths[i])), True
        except ValueError:  # find_axes found no axes box
            return blank_input(self.kind), False

    @staticmethod
    def collate(batch):
        return default_collate(batch)


def load_run(name, device, file="best.pt"):
    state = torch.load(ROOT / "runs" / name / file, map_location=device, weights_only=True)
    model = MODELS[state["kind"]][0]().to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["kind"]
