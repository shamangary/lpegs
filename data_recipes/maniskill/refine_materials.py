import argparse
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

parser = argparse.ArgumentParser(
    description="Recreate the LPEGS physical-room material overrides from the ManiSkill scene assets."
)
parser.add_argument("root", type=Path, help="ManiSkill data/scene_datasets directory")
parser.add_argument("output", type=Path)
args = parser.parse_args()
root, out = args.root, args.output
out.mkdir(parents=True, exist_ok=True)
stage = root / "ai2thor/ai2thor-hab/assets/stages/iTHOR/FloorPlan1_physics.glb"
b = stage.read_bytes()
n = struct.unpack_from("<I", b, 12)[0]
d = json.loads(b[20 : 20 + n])
bin0 = b[28 + n :]
v = d["bufferViews"][d["images"][d["textures"][2]["source"]]["bufferView"]]
wood = bin0[v.get("byteOffset", 0) : v.get("byteOffset", 0) + v["byteLength"]]
rng = np.random.default_rng(917)
noise = rng.normal(0, 1, (512, 512))
smooth = (
    np.asarray(
        Image.fromarray(np.uint8(np.clip(128 + noise * 30, 0, 255))).filter(
            ImageFilter.GaussianBlur(12)
        ),
        dtype=float,
    )
    - 128
)
plaster = np.uint8(np.clip(240 + noise * 2 + smooth * 1.5, 0, 255))
im = Image.fromarray(np.repeat(plaster[:, :, None], 3, axis=2))
stream = io.BytesIO()
im.save(stream, format="PNG")
plaster = stream.getvalue()
recipes = json.loads(Path(__file__).with_name("material-recipes.json").read_text())
manifest = {}
for relative, recipe in recipes.items():
    src = root / relative
    b = src.read_bytes()
    if hashlib.sha256(b).hexdigest() != recipe["source_sha256"]:
        raise ValueError(f"Original mesh differs: {src}")
    n = struct.unpack_from("<I", b, 12)[0]
    d = json.loads(b[20 : 20 + n])
    binary = bytearray(b[28 + n :])
    changed = []
    if "materials" in recipe:
        d["materials"] = recipe["materials"]
        changed = [m["name"] for m in d["materials"]]
    for mi, m in enumerate(d.get("materials", [])):
        name = m.get("name", "").lower()
        p = m.setdefault("pbrMetallicRoughness", {})
        if "baseColorTexture" in p:
            continue
        kind = (
            "wood"
            if "wood" in name
            else "plaster"
            if "drywall" in name or "plaster" in name
            else None
        )
        if kind is None:
            continue
        primitives = [
            v
            for mesh in d.get("meshes", [])
            for v in mesh["primitives"]
            if v.get("material") == mi
        ]
        if not primitives or not all(
            "TEXCOORD_0" in v["attributes"] for v in primitives
        ):
            continue
        data = wood if kind == "wood" else plaster
        binary.extend(b"\0" * ((-len(binary)) % 4))
        offset = len(binary)
        binary.extend(data)
        views = d.setdefault("bufferViews", [])
        view = len(views)
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(data)))
        images = d.setdefault("images", [])
        img = len(images)
        images.append(
            dict(
                bufferView=view,
                mimeType="image/jpeg" if kind == "wood" else "image/png",
            )
        )
        textures = d.setdefault("textures", [])
        tex = len(textures)
        textures.append(dict(source=img))
        p["baseColorTexture"] = {"index": tex, "texCoord": 0}
        p["roughnessFactor"] = 0.72 if kind == "plaster" else 0.48
        if kind == "plaster":
            p["baseColorFactor"] = [0.88, 0.85, 0.78, 1]
        changed.append(m.get("name"))
    if not changed:
        raise ValueError(f"No material changes for {src}")
    binary.extend(b"\0" * ((-len(binary)) % 4))
    d["buffers"][0]["byteLength"] = len(binary)
    js = json.dumps(d, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    dst = out / src.name
    dst.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(binary))
        + struct.pack("<I4s", len(js), b"JSON")
        + js
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )
    if hashlib.sha256(dst.read_bytes()).hexdigest() != recipe["output_sha256"]:
        raise ValueError(f"Converted mesh differs: {dst}")
    manifest[relative] = dict(
        output=str(dst.resolve()),
        materials=changed,
        source_sha256=hashlib.sha256(b).hexdigest(),
    )
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(
    "Refined",
    len(manifest),
    "assets",
    [(Path(k).name, v["materials"]) for k, v in manifest.items()],
)
