# Beyond Correspondence: Cross-View Robot State Geometric Similarity from VGGT-Ω

[Tsun-Yi Yang](https://shamangary.github.io/) · [Ishan Khatri](https://ishan.khatri.io/) · [Michael Arthur Leopold Pearce](https://bayesianblog.com/about/) · [Jarrod Lewis Williams](https://uk.linkedin.com/in/jarrod-williams-6bb9761b8) · [Thomas J. Cashman](https://www.cantab.net/users/tom.cashman/)

**[Paper (arXiv)](https://arxiv.org/abs/2612.03699) | [Project Page](https://shamangary.github.io/lpegs/) | [Model Weights](weights/) | [Ranking Example](#rank-the-example-gallery)**

LPEGS ranks images by cross-view robot state similarity. The release includes the robot-arms and warehouse simulations from the multi-agent demo, with synchronized and time-shifted states viewed from different cameras.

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
