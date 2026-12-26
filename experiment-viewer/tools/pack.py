"""Pack a verified synthetic validation export for the offline experiment viewer."""
import argparse
import base64
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SIZE = (640, 384)
VALIDATION = "e4615b451f79f13f97952650fd4e0ce690ab4969f618581bb18f9330dd343082"
# SHA-256 of the sorted seed-to-PNG digest map, independent of JSON formatting.
IMAGE_MAP = "4b4e923fea2175a018f51dcd69a4b00ad93b86a93e5e00a41410280b75453c21"
FIELDS = {
    "truth", "stage3", "stage4", "scale", "models", "groups", "learned", "ties",
    "combinedComparisons", "filterComparisons", "sources", "validation",
}
SOURCE_PREFIX = b"globalThis.POINTNET="
OUTPUT_PREFIX = b'globalThis.POINTNET_GZIP="'


def confined(root, name):
    path = root / name
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"Unexpected path {name}")
    return path


def image_map(source):
    raw = confined(source, "centers/results/images.json").read_bytes()
    hashes = json.loads(raw)
    canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    if len(hashes) != 1000 or hashlib.sha256(canonical).hexdigest() != IMAGE_MAP:
        raise ValueError("Unexpected validation figure manifest")
    return hashes


def invalid_number(value):
    raise ValueError(f"Nonfinite number {value}")


def viewer_data(data):
    """Keep validation evidence, not the study's workflow and local file manifests."""
    del data["sources"]
    for key in ("stage3", "stage4", "scale"):
        report = data[key]
        fields = ("split", "images", "fingerprint", "seed", "ranking", "table", "common", "effects")
        if key == "scale":
            fields += ("through",)
        data[key] = {field: report[field] for field in fields}
    for model in data["models"].values():
        model.pop("basis", None)
        model.pop("selected_rows", None)
        for fit in model["models"]:
            fit.pop("config", None)
            fit.pop("weights", None)
    return data


def payload(source, hashes):
    raw = confined(source, "review/validation.js").read_bytes().strip()
    if not raw.startswith(SOURCE_PREFIX) or not raw.endswith(b";"):
        raise ValueError("Expected one POINTNET assignment")
    body = raw[len(SOURCE_PREFIX):-1]
    # The export contains plain labels and numbers. Reject paths, escapes and markup.
    if re.search(rb"[\\/<>@]|\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b", body):
        raise ValueError("Review unexpected path, address or markup in validation data")
    data = json.loads(body, parse_constant=invalid_number)
    if set(data) != FIELDS or data["validation"] != VALIDATION:
        raise ValueError("Unexpected report schema or validation split")
    if [row["seed"] for row in data["truth"]] != sorted(map(int, hashes)):
        raise ValueError("Figure order or membership differs from the validation manifest")
    for name in ("stage3", "stage4", "scale"):
        report = data[name]
        if (report["split"], report["fingerprint"], report["images"]) != ("validation", VALIDATION, 1000):
            raise ValueError(f"Wrong validation sample in {name}")
        if report["next_stage_authorized"] is not False:
            raise ValueError(f"Unexpected study scope in {name}")
    if not data["models"] or not set(data["scale"]["inputs"]).issubset(data["models"]):
        raise ValueError("Missing model results")
    for name, model in data["models"].items():
        if len(model["frames"]) != 1000 or model["scores"]["plots"] != 1000:
            raise ValueError(f"Incomplete predictions for {name}")
    return json.dumps(viewer_data(data), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def write_atomic(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            out.write(blob)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def pixels(blob, fmt):
    with Image.open(BytesIO(blob), formats=[fmt]) as im:
        if im.mode != "RGB" or im.size != SIZE or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"Expected a single 640 x 384 RGB {fmt}")
        return im.tobytes()


def pack_figure(source, seed, expected):
    png = confined(source, f"centers/results/images/{seed}.png").read_bytes()
    if hashlib.sha256(png).hexdigest() != expected:
        raise ValueError(f"PNG digest mismatch for {seed}")
    rgb = pixels(png, "PNG")
    dest = confined(ROOT, f"figures/{seed}.webp")
    cached = dest.exists()
    if cached:
        webp = dest.read_bytes()
    else:
        stream = BytesIO()
        Image.frombytes("RGB", SIZE, rgb).save(stream, "WEBP", lossless=True, method=3, quality=75)
        webp = stream.getvalue()
    # Accept only a single lossless image chunk without source metadata.
    length = int.from_bytes(webp[16:20], "little")
    if webp[8:16] != b"WEBPVP8L" or len(webp) != 20 + length + length % 2:
        raise ValueError(f"Unexpected WebP format for {seed}")
    if pixels(webp, "WEBP") != rgb:
        raise ValueError(f"Decoded pixels differ for {seed}")
    if not cached:
        write_atomic(dest, webp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Root of the verified PointNet study")
    source = parser.parse_args().source.resolve(strict=True)
    hashes = image_map(source)
    body = payload(source, hashes)
    for i, seed in enumerate(sorted(hashes), 1):
        pack_figure(source, seed, hashes[seed])
        if i % 100 == 0:
            print(f"Verified {i} / {len(hashes)} figures", flush=True)

    # Round-trip the publication payload without changing coordinates or scores.
    encoded = base64.b64encode(gzip.compress(body, compresslevel=9, mtime=0))
    if gzip.decompress(base64.b64decode(encoded)) != body:
        raise ValueError("Validation data failed the round-trip check")
    dest = confined(ROOT, "data/validation.js")
    write_atomic(dest, OUTPUT_PREFIX + encoded + b'";\n')
    print(f"Validation JSON SHA-256 {hashlib.sha256(body).hexdigest()}")


if __name__ == "__main__":
    main()
