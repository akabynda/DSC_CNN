"""Read DSC images with a direct checkpoint, printing one JSON object per image."""
import argparse
import json
from pathlib import Path

import torch

from .common import MAP_H, MAP_W, load_rgb
from .direct import DirectNet, Scale, predict, reading


def read_images(checkpoint, paths, device="cpu"):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net = DirectNet()
    net.load_state_dict(state["model"])
    net.to(device).eval()
    scale = Scale(**state["scale"])
    for path in paths:
        image = torch.from_numpy(load_rgb(path, MAP_H * 4, MAP_W * 4))
        with torch.inference_mode(), torch.autocast("cuda", enabled=device == "cuda"):
            output = net(image[None].to(device))
        events, = predict(output, scale, threshold=state["threshold"])
        yield dict(path=str(path), events=[reading(row) for row in events])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for result in read_images(args.checkpoint, args.images, args.device):
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
