# Beyond Correspondence: Cross-View Robot State Geometric Similarity from VGGT-Ω

[Tsun-Yi Yang](https://shamangary.github.io/) · [Ishan Khatri](https://ishan.khatri.io/) · [Michael Arthur Leopold Pearce](https://bayesianblog.com/about/) · [Jarrod Lewis Williams](https://uk.linkedin.com/in/jarrod-williams-6bb9761b8) · [Thomas J. Cashman](https://www.cantab.net/users/tom.cashman/)

**[Paper (arXiv)](https://arxiv.org/abs/2612.03699) | [Project Page](https://shamangary.github.io/lpegs/) | [Model Weights](weights/) | [Ranking Example](#rank-the-example-gallery)**

Rank images by cross-view robot state similarity. The included example uses one query and four candidates from our rendered warehouse simulation. The candidates share a camera viewpoint and show either the synchronized state or a state 5, 10, or 15 seconds later.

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

## Rank the example gallery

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
