# Beyond Correspondence: Cross-View Robot State Geometric Similarity from VGGT-Ω

[Tsun-Yi Yang](https://shamangary.github.io/) · [Ishan Khatri](https://ishan.khatri.io/) · [Michael Arthur Leopold Pearce](https://bayesianblog.com/about/) · [Jarrod Lewis Williams](https://uk.linkedin.com/in/jarrod-williams-6bb9761b8) · [Thomas J. Cashman](https://www.cantab.net/users/tom.cashman/)

**[Paper (arXiv)](https://arxiv.org/abs/2612.03699) | [Project Page](https://shamangary.github.io/lpegs/) | [Dataset (private preview)](https://huggingface.co/datasets/shamangary/lpegs) | [Model Weights](weights/) | [Ranking Example](#rank-the-example-gallery)**

LPEGS ranks images by cross-view robot state similarity. The release includes the robot-arms and warehouse simulations from the multi-agent demo, with synchronized and time-shifted states viewed from different cameras.

## Repository contents

| Included in this repo | Where to find it |
| --- | --- |
| Inference code and three trained LPEGS heads (additive, sigmoid, ReLU) | [Python package](lpegs/) · [weights](weights/) |
| Quick ranking example with one query, four candidate images, and reference scores | [Example files](example/) · [run on your own images](rank.py) |
| Full multi-agent demo with rendered images, camera metadata, and recorded rankings | [Eight simulation archives](example/simulations/) · [select a gallery](rank_simulation.py) |

The quick example is one gallery from the full demo. Across both scenes, 4 lighting settings × 6 query phases × 49 camera views give **2,352 galleries** in total. Each gallery has 4 candidates, for **9,408 scored pairs**. To recompute scores, download the frozen [VGGT-Ω backbone](https://huggingface.co/facebook/VGGT-Omega) and follow [Installation](#installation).

## Paper datasets

The [private Hugging Face dataset](https://huggingface.co/datasets/shamangary/lpegs) includes all four paper split manifests, example grids, and the complete ManiSkill-GC, CARLA/LAIA, Virtual KITTI 2, and DROID image sets. It hosts 4,002 of 4,060 RH20T frames and includes a recovery script for the other 58. The multi-agent simulation examples are in this repository.

**RoboLight reconstruction is unfinished.** The train and validation pair lists and checksums are available. Reproducing the exact processed frames from the original recordings is still pending. [Current preparation instructions](#robolight-reconstruction--unfinished)

**Source training and validation.** The paper uses **110,000 labeled training pairs** and **22,000 labeled validation pairs**. Each pair is one manifest row with two image paths. The unique-frame columns count each distinct path once within its split, even when several pairs reuse it. RoboLight counts include the external frames its manifests reference.

| Source | Train pairs | Unique train frames | Validation pairs | Unique validation frames |
| --- | ---: | ---: | ---: | ---: |
| ManiSkill-GC | 40,000 | 45,281 | 8,000 | 12,000 |
| CARLA / LAIA | 10,000 | 8,875 | 2,000 | 1,981 |
| Virtual KITTI 2 | 20,000 | 8,149 | 4,000 | 1,718 |
| RoboLight | 40,000 | 55,612 | 8,000 | 10,758 |
| **Total** | **110,000** | **117,917** | **22,000** | **26,457** |

Each row shows a query, a positive target, and a negative target from one source. The labels identify the dataset and whether the examples vary in appearance, viewpoint, or both.

**Training examples**

![Training triplets from ManiSkill-GC, CARLA, Virtual KITTI 2, and RoboLight](example/dataset/train.jpg)

**Validation examples**

![Held-out validation triplets from the same four sources](example/dataset/validation.jpg)

**Real-robot retrieval tests.** Each query is compared with 100 candidates. Images can appear in more than one pair.

| Test gallery | Episodes | Images | Queries | Query–candidate pairs |
| --- | ---: | ---: | ---: | ---: |
| DROID | 130 | 3,900 | 1,300 | 130,000 |
| RH20T | 140 | 4,060 | 1,260 | 126,000 |

Each test row shows a query from one camera, its synchronized match from a second camera, and a time-shifted frame from that second camera.

**DROID test examples**

![Cross-camera retrieval examples from three DROID labs](example/dataset/droid.jpg)

**RH20T test examples**

![Cross-camera retrieval examples from three RH20T configurations](example/dataset/rh20t.jpg)

### RoboLight reconstruction — unfinished

The [private LPEGS dataset](https://huggingface.co/datasets/shamangary/lpegs) stores the pair manifests and image checksums. The [RoboLight authors](https://github.com/ShutongJIN/RoboLight) host the original captures at KTH. The preparation script downloads only the original PNGs referenced by the selected split, preserves their LPEGS paths, and checks each file against the paper dataset's SHA-256.

```sh
hf download shamangary/lpegs --repo-type dataset --revision 7a2f605779a4d5776c6b0ad40e663bf1fe628d53 --include 'data/source-*.jsonl.gz' 'source-images/image-sha256.json.gz' --local-dir metadata
python tools/prepare_robolight.py validation --metadata metadata --inventory
python tools/prepare_robolight.py validation --metadata metadata --output prepared
```

Use an authorized Hugging Face login while the dataset is private. Replace `validation` with `train` for the training split. To use a local RoboLight download, add `--upstream-root /path/to/robolight`. Rerunning verifies and reuses previously downloaded files.

| Unique frames per split | KTH PNGs | Processed LPEGS frames |
| --- | ---: | ---: |
| Training | 18,211 | 37,401 |
| Validation | 3,209 | 7,549 |

Every paper pair needs at least one processed frame. The manifests identify processed frames by cache key and checksum. Rebuilding them from raw recordings still requires the source-frame mapping and mixture recipes. An upstream-only run therefore exits with status 2 and zero complete pairs. If you have the original processed image tree, add `--cache-root /path/to/source` (the directory containing `data/robolight_v2_cache/`). If you have an original LPEGS split archive instead, use `python tools/restore_robolight_archives.py --help` to restore it into the output directory first. The preparation script writes `robolight-<split>.verified.jsonl` with the original labels, IDs and paths for each pair whose two images passed verification.

## Rank the example gallery

![Warehouse and robot-arm query images beside four candidates ranked by LPEGS. The synchronized state ranks first in both scenes.](example/ranking-preview.jpg)

The left column shows the query. The other four columns show the scene from a second camera, ordered by LPEGS similarity. In the warehouse, the state 15 seconds later scores higher than the state 5 seconds later. The score measures how similar the configurations look across views, so the ranking can differ from time order.

**Try the pictured examples.** Clone the release and print the recorded scores with Python:

```sh
git clone https://github.com/shamangary/lpegs.git
cd lpegs
python rank_simulation.py --scene warehouse --lighting neutral --phase 0 --camera az2_el1 --reference
python rank_simulation.py --scene robot-arms --lighting night --phase 2 --camera az3_el1 --reference
```

**Run inference.** After [installing the backbone](#installation), remove `--reference` to compute fresh scores for the same frames:

```sh
python rank_simulation.py --scene robot-arms --lighting night --phase 2 --camera az3_el1
```

**Explore another gallery.** The eight [simulation archives](example/simulations/) cover both scenes under neutral, spotlight, warm, and night lighting. Choose phase 0–5 and a camera from the 12 azimuths (0–11) and four elevations (0–3), or use the overhead camera `az0_el4`. For the standalone four-image warehouse example (neutral lighting, phase 0, camera `az2_el1`), run:

```sh
python rank.py
```

Each candidate shares one paired backbone pass with the query. The ranking averages the sigmoid, additive, and ReLU head probabilities using the original unclipped 10k InfoNCE heads from the warehouse demo. Higher scores indicate more similar states. Reference scores from the recorded demo:

```text
0.627234  synchronized.jpg
0.481708  later15.jpg
0.399495  later10.jpg
0.392368  later5.jpg
```

For your own images, run `python rank.py --query my_query.jpg --gallery my_candidates/`. For a single pair, put one image in the gallery. The included learned heads live in `weights/`. Use `--weights DIR` to load a downloaded copy.

## Installation

Use Python 3.11 and PyTorch (the research environment used torch 2.8 and torchvision 0.23). Install the upstream backbone and its dependencies in your environment:

```sh
git clone https://github.com/facebookresearch/vggt-omega.git
git -C vggt-omega checkout 39a0cb8af88554f15ddcb5354cd52bde588fa014
python -m pip install -e ./vggt-omega
python -m pip install Pillow numpy huggingface_hub
export LPEGS_VGGT_SOURCE="$PWD/vggt-omega"
```

Request access to [VGGT-Ω on Hugging Face](https://huggingface.co/facebook/VGGT-Omega), then download its frozen backbone:

```sh
hf auth login
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --revision ba9db085d6b7349b738fa2e37d198bb4dd077954 --local-dir backbone
export LPEGS_VGGT_CHECKPOINT="$PWD/backbone/vggt_omega_1b_512.pt"
```
