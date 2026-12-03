# Prepare the RoboLight paper pairs

From the repository root, generate the paper manifests and image checksums from the bundled [data recipes](../data_recipes/). This step and inventory mode use only the Python standard library.

```sh
python data_recipes/build_manifests.py metadata
python tools/prepare_robolight.py validation --metadata metadata --inventory
```

For reconstruction, use a separate Python 3.11 environment. The PNG hashes depend on the numerical libraries and encoder. The pinned packages reproduce the legacy CPU pipeline on Linux x86-64.

```sh
python3.11 -m venv .venv-robolight
.venv-robolight/bin/python -m pip install -r tools/robolight/requirements.txt
.venv-robolight/bin/python tools/prepare_robolight.py validation --metadata metadata --output prepared
.venv-robolight/bin/python tools/prepare_robolight.py train --metadata metadata --output prepared
```

| Split | Wrist PNGs copied from KTH | External-camera PNGs rendered from Bayer RAW | Verified pairs on completion |
| --- | ---: | ---: | ---: |
| Train | 18,211 | 37,401 | 40,000 |
| Validation | 3,209 | 7,549 | 8,000 |

The command fetches the selected wrist PNGs and Bayer NPY files from the [original KTH captures](https://cloudgripper.eecs.kth.se:8443/dataset/robolight/). To read a local copy, append `--upstream-root /path/to/robolight`, pointing to the directory containing the task folders. Online runs reuse donor files in `prepared/raw`. Use `--raw-cache /path/on/large/disk` to choose another location. Preparing a full split entails thousands of full-resolution CPU ISP runs. Reruns verify and reuse finished PNGs.

Each entry in the [split recipes](robolight/recipes/) maps an LPEGS PNG path to either `[raw_path]` or `[first_raw_path, second_raw_path, alpha]`. The paths and coefficients come from the accepted legacy RoboLight triplets. For mixtures the renderer combines the ordered Bayer planes with weights `alpha` and `1 - alpha` in float32 and rounds to uint16 before applying the authors' ISP. It rounds the uint16 ISP output divided by 257 to produce the 8-bit PNG. The vendored CPU implementation and configuration come from [RoboLight commit 1cf5c7f](https://github.com/ShutongJIN/RoboLight/tree/1cf5c7f4344539bd8547ccdd8ed6815643fc8bed/data_process).

Each output must match the published SHA-256 before it is installed. A completed run writes `prepared/robolight-<split>.verified.jsonl` with the original IDs, labels and pair order. Resolve its image paths relative to `prepared/`.

If you already have the processed image tree, pass `--cache-root /path/to/source` pointing to the directory containing `data/robolight_v2_cache/`. To restore from an original LPEGS split archive, run `python tools/restore_robolight_archives.py --help` and restore into the same output directory before preparing the split. Both workflows can use the Python standard library alone.

For maintainers with the original `vggt-lpips-dataset` checkout, [export_recipes.py](robolight/export_recipes.py) regenerates either recipe index from `splits/v2/manifests/robolight_<split>.json` and checks each recipe against the original cache key.
