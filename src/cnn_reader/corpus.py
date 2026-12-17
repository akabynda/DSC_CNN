"""Random batch access to dscgen shards. The network gets RGB and geometry only."""
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from .common import MAP_H, MAP_W
from .geometry import iter_plots

IMAGE_SHAPE = (4 * MAP_H, 4 * MAP_W, 3)
LOSS_KEYS = ("present", "ignored", "event_frac", "point_y", "boundaries", "boundary_valid",
             "log_area", "area_valid", "is_step", "visual_up", "curve")


def _verified(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Content mismatch at {path}")
    return path


class GeometrySet:
    """Keep compact geometry in memory. Load the compressed, resized RGB on demand."""

    def __init__(self, folder):
        self.folder = folder = Path(folder)
        raw = (folder / "manifest.json").read_bytes()
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        desc = json.loads(_verified(folder.parent / "dataset.json", manifest["dataset"]).read_bytes())
        if (manifest["format"] != 1 or desc["format"] != 1 or tuple(desc["shape"]) != IMAGE_SHAPE
                or manifest["split"] != folder.name):
            raise ValueError(f"Incompatible geometry dataset in {folder}")
        spec = desc["plan"]["splits"][folder.name]
        self.parts, self.samples, self._targets = [], [], []
        areas = []
        expected = spec["first_seed"]
        for i, part in enumerate(manifest["parts"]):
            path = folder / part["name"]
            meta = json.loads(_verified(path / "shard.json", part["sha256"]).read_bytes())
            if meta["first_seed"] != expected:
                raise ValueError(f"Non-consecutive shards at {path}")
            expected = meta["next_seed"]
            for name in ("targets.npz", "rgb.zip", "plots.jsonl", "labels.csv", "failed.jsonl"):
                _verified(path / name, meta["sha256"][name])
            with np.load(path / "targets.npz", allow_pickle=False) as data:
                seeds, offsets = data["seeds"].tolist(), data["offsets"].tolist()
                if (len(seeds) != meta["written"] or len(offsets) != len(seeds) + 1
                        or seeds != sorted(set(seeds)) or seeds[0] < meta["first_seed"] or seeds[-1] != expected - 1
                        or offsets[0] != 0 or offsets[-1] != meta["events"] or offsets != sorted(offsets)):
                    raise ValueError(f"Inconsistent targets in {path}")
                if "relabel" in desc and ("visibility_known" not in data or not data["visibility_known"].all()):
                    raise ValueError(f"Missing visibility flags in {path}")
                t = {k: data[k].astype(np.int64 if k == "curve" else np.float32, copy=False)
                     for k in LOSS_KEYS if k != "ignored" or k in data}
                if "endpoint_valid" in data:
                    endpoints = data["endpoint_valid"]
                    if (endpoints.shape != (offsets[-1], 2) or endpoints.dtype != bool
                            or not np.array_equal(endpoints.all(axis=1), t["boundary_valid"])
                            or np.any(endpoints & (t["present"][:, None] == 0))):
                        raise ValueError(f"Inconsistent usable endpoints in {path}")
                    t["endpoint_valid"] = endpoints
                elif "hidden" in data and "occluded" not in data:
                    raise ValueError(f"Missing endpoint masks in {path}")
                if "ignored" not in t:
                    if "hidden" in data or "relabel" in desc:
                        raise ValueError(f"Missing ignore mask in {path}")
                    t["ignored"] = np.zeros_like(t["present"])
                if any(len(v) != offsets[-1] for v in t.values()):
                    raise ValueError(f"Inconsistent event counts in {path}")
                areas.append(data["area_frac"][(t["present"] * t["area_valid"]) > 0])
            self._targets.append(t)
            self.parts.append(path)
            self.samples.extend((i, seed, a, b) for seed, a, b in zip(seeds, offsets[:-1], offsets[1:], strict=True))
        if len(self.samples) != manifest["count"] or len(self.samples) != spec["count"]:
            raise ValueError(f"Incomplete split {folder}")
        values = np.concatenate(areas)
        self.area_baseline = float(np.median(values)) if len(values) else None
        self._archives = {}

    def __len__(self):
        return len(self.samples)

    def close(self):
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()

    def plots(self):
        """Parse calibration and physical truth only for evaluation, in the same seed order."""
        plots = tuple(plot for part in self.parts
                      for plot in iter_plots(part, verify_originals=self.folder.name == "test"))
        if [p.seed for p in plots] != [s[1] for s in self.samples]:
            raise ValueError(f"Wrong plot order in {self.folder}")
        return plots

    def batch(self, indices):
        samples = [self.samples[i] for i in indices]
        width = max(1, max(b - a for _, _, a, b in samples))
        rgb = np.empty((len(indices), *IMAGE_SHAPE), dtype=np.uint8)
        padded = {k: np.zeros((len(samples), width, *v.shape[1:]), dtype=v.dtype)
                  for k, v in self._targets[0].items()}
        for row, (i, seed, a, b) in enumerate(samples):
            if i not in self._archives:
                self._archives[i] = zipfile.ZipFile(self.parts[i] / "rgb.zip")
            pixels = self._archives[i].read(str(seed))
            rgb[row] = np.frombuffer(pixels, dtype=np.uint8).reshape(IMAGE_SHAPE)
            for k, data in self._targets[i].items():
                padded[k][row, :b-a] = data[a:b]
        return torch.from_numpy(rgb), {k: torch.from_numpy(v) for k, v in padded.items()}
