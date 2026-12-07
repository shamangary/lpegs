# Beyond Correspondence: Cross-View Robot State Geometric Similarity from VGGT-Ω

[Tsun-Yi Yang](https://shamangary.github.io/) · [Ishan Khatri](https://ishan.khatri.io/) · [Michael Arthur Leopold Pearce](https://bayesianblog.com/about/) · [Jarrod Lewis Williams](https://uk.linkedin.com/in/jarrod-williams-6bb9761b8) · [Thomas J. Cashman](https://www.cantab.net/users/tom.cashman/)

**[Paper (arXiv)](https://arxiv.org/abs/2612.03699) | [Project Page](https://shamangary.github.io/lpegs/) | [Dataset](https://huggingface.co/datasets/shamangary/lpegs) | [Model Weights](weights/) | [Ranking examples](#real-robot-ranking-examples)**

LPEGS ranks candidate images by how closely their robot state matches a query from another camera. It uses frozen VGGT-Ω with the [trained LPEGS heads](weights/).

## Quick start

These DROID images show the same robot state from two cameras. The query is on the left and the synchronized second view is on the right.

<img src="example/droid/query.png" alt="DROID query from the first camera" width="48%"> <img src="example/droid/gallery/synchronized.png" alt="Synchronized DROID frame from the second camera" width="48%">

From the repository root, score the pictured pair:

```sh
python infer.py example/droid/query.png example/droid/gallery/synchronized.png --head ensemble
```

```text
ensemble  0.467588
```

VGGT-Ω processes the pair once. Scores range from 0 to 1. Higher scores indicate more similar robot states. To score your own pair, replace the two image paths.

**From Python**, create the scorer once and reuse it for more pairs:

```python
from lpegs.inference import PairScorer

scorer = PairScorer(head="ensemble")
score = scorer("example/droid/query.png", "example/droid/gallery/synchronized.png")
print(score["ensemble"])
```

Both `infer.py --head` and `PairScorer(head=...)` accept the options below. The CLI prints one line per score with its name and value to six decimal places. Calling the Python scorer returns a dictionary mapping the same names to floats.

| Head option | Output names | What you get |
| --- | --- | --- |
| `ensemble` (default) | `ensemble` | One score, the arithmetic mean of the three head scores. |
| `all` | `sigmoid`, `additive`, `relu`, `ensemble` | Four scores, one per head followed by their mean. |
| `sigmoid` | `sigmoid` | Only the sigmoid head’s score. |
| `additive` | `additive` | Only the additive head’s score. |
| `relu` | `relu` | Only the ReLU head’s score. |

With a working VGGT-Ω environment, all you need is the backbone checkpoint at `backbone/vggt_omega_1b_512.pt`. The script loads the trained heads automatically. For a checkpoint elsewhere, set `LPEGS_VGGT_CHECKPOINT`. If you use an uninstalled VGGT-Ω checkout, set `LPEGS_VGGT_SOURCE` to its directory.

<details>
<summary>First-time backbone setup</summary>

Use Python 3.10+ and a PyTorch environment appropriate for your hardware (verified with torch 2.7 / torchvision 0.22 and torch 2.8 / torchvision 0.23). Run these commands from the LPEGS repository root. They use the pinned backbone source directly. The download requires approved access to [VGGT-Ω on Hugging Face](https://huggingface.co/facebook/VGGT-Omega).

```sh
git clone https://github.com/facebookresearch/vggt-omega.git vggt-omega
git -C vggt-omega checkout 39a0cb8af88554f15ddcb5354cd52bde588fa014
python -m pip install -r vggt-omega/requirements.txt huggingface_hub
export LPEGS_VGGT_SOURCE="$PWD/vggt-omega"
hf auth login
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --revision ba9db085d6b7349b738fa2e37d198bb4dd077954 --local-dir backbone
```

</details>

## Visualize token responses

Watch the gripper as it lifts and releases the towel. Each row is one camera. The left column shows the recording. In the right column, brighter regions show where the ReLU head gives spatial tokens more weight. The pair score at the top measures similarity between the two views.

![Two camera views of a towel grasp beside the corresponding ReLU spatial responses](example/droid-towel-responses.gif)

[Open the full-resolution video (MP4)](example/droid-towel-responses.mp4?raw=1) · [Project video](https://shamangary.github.io/lpegs/#tokens)

To compare all three heads on one bundled DROID pair:

```sh
python visualize.py example/droid/query.png example/droid/gallery/synchronized.png --output responses.png
```

![Two camera views beside the sigmoid, additive, and ReLU spatial response maps for the same pair](example/droid-responses.jpg)

Read across each camera row. Sigmoid and ReLU show the mean gate weight. Additive shows the size of the learned update relative to the input token. Each head has its own fixed color scale, shared across views and frames. VGGT-Ω produces one spatial token per 16 × 16 patch of the resized input. The display blends neighboring values so you can follow the response across the image.

To make the ReLU video with your own footage, pass two folders of synchronized frames with matching, zero-padded filenames (such as `0001.png` in both). Set `--fps` to the recording rate. Video export requires FFmpeg with H.264 encoding.

```sh
python visualize.py frames/camera_a frames/camera_b --head relu --fps 15 --output responses.mp4
```

Use `--head sigmoid` or `--head additive` for another head, or omit `--head` to show all three. Add `--high-contrast` for stronger color separation.

### ReLU token responses during pouring

[![Head and wrist views of three robot pours beside their LPEGS ReLU token responses](media/pour-three-cases-token-response.gif)](media/pour-three-cases-token-response.mp4?raw=1)

The close-up pairs the stream at the cup rim with the corresponding spatial tokens. All three episodes use the same color scale and a five-frame median to reduce flicker. [Full-resolution video (21 seconds)](media/pour-three-cases-token-response.mp4?raw=1) · [RoboCOIN recordings](https://huggingface.co/datasets/RoboCOIN/Agilex_Cobot_Magic_pour_water_bottle_cup_cup)

## Real-robot ranking examples

![DROID and RH20T queries alongside three candidates ordered by measured LPEGS score](example/real-robot-rankings.jpg)

Each row shows the query followed by candidates in descending ensemble score. For single-head ranking, add `--head sigmoid`, `--head additive`, or `--head relu` to the ranking command. These small galleries use three candidates from the first test query in each dataset. The full paper galleries have 100 candidates per query. In these examples the time-shifted frame ranks first for DROID, and the time-shifted frame ranks first for RH20T. Original recordings come from [DROID](https://droid-dataset.github.io/) and [RH20T](https://rh20t.github.io/).

Run either bundled gallery:

```sh
python rank.py --example droid
python rank.py --example rh20t
```

Rank your own gallery:

```sh
python rank.py --query query.jpg --gallery candidates/
```

[Browse the DROID images](example/droid/) · [Browse the RH20T images](example/rh20t/)

## Paper datasets

The [data recipes](data_recipes/) rebuild every paper manifest from this checkout and document how to select, render or decode the images for each dataset.

Training and validation count labeled image pairs. A frame reused in several pairs counts once in the unique-frame column for that split. RoboLight counts include externally referenced frames.

| Source | Train pairs | Unique train frames | Validation pairs | Unique validation frames |
| --- | ---: | ---: | ---: | ---: |
| ManiSkill-GC | 40,000 | 45,281 | 8,000 | 12,000 |
| CARLA / LAIA | 10,000 | 8,875 | 2,000 | 1,981 |
| Virtual KITTI 2 | 20,000 | 8,149 | 4,000 | 1,718 |
| RoboLight | 40,000 | 55,612 | 8,000 | 10,758 |
| **Total** | **110,000** | **117,917** | **22,000** | **26,457** |

| Test gallery | Episodes | Images | Queries | Query–candidate pairs |
| --- | ---: | ---: | ---: | ---: |
| DROID | 130 | 3,900 | 1,300 | 130,000 |
| RH20T | 140 | 4,060 | 1,260 | 126,000 |

[Hugging Face dataset and download instructions](https://huggingface.co/datasets/shamangary/lpegs). All split manifests are included. The dataset hosts the prepared ManiSkill-GC, CARLA / LAIA, Virtual KITTI 2 and DROID images. For RoboLight, use the [raw-frame and illumination-mixture preparation guide](tools/robolight.md). The RH20T test archive contains 4,002 of 4,060 frames. The [RH20T recovery script and instructions](data_recipes/README.md#prepare-test-images) restore the remaining 58 from authorized native videos.

<details>
<summary>See example grids for all four splits</summary>

**Training and validation** · Each row shows a query, a positive target, and a negative target.

![Training examples from the four source datasets](example/dataset/train.jpg)
![Validation examples from the four source datasets](example/dataset/validation.jpg)

**DROID and RH20T** · Each row shows a query, a synchronized target, and a time-shifted target.

![DROID test examples](example/dataset/droid.jpg)
![RH20T test examples](example/dataset/rh20t.jpg)

</details>

## Cosmos3-Nano rollout

[![Play the DROID recording and Cosmos3-Nano rollout side by side with their similarity curves](media/cosmos-score-progression.gif)](media/cosmos-score-progression.mp4?raw=1)

[Play the video (3.3 seconds)](media/cosmos-score-progression.mp4?raw=1). The left panel shows the DROID recording and the right panel shows the Cosmos3-Nano rollout conditioned on the first five frames. Both play all 50 frames at the source rate of 15 fps. The cursor follows the displayed frame.

## Multi-agent simulation demo

[Try the interactive robot-arm and warehouse demo](https://shamangary.github.io/lpegs/#poster-demo).

![Warehouse and robot-arm examples in ranked order](example/ranking-preview.jpg)

Run `python rank.py` for the warehouse example. To try the demo with standard Python alone, print its recorded scores with `python rank_simulation.py --reference`. The [eight simulation archives](example/simulations/) contain 2,352 four-candidate galleries across two scenes and four lighting conditions. Run `python rank_simulation.py --help` to select a scene, lighting condition, phase, or camera.

## BibTeX

```bibtex
@article{yang2026beyond,
  title={Beyond Correspondence: Cross-View Robot State Geometric Similarity from VGGT-${\Omega}$},
  author={Yang, Tsun-Yi and Khatri, Ishan and Pearce, Michael Arthur Leopold and Williams, Jarrod Lewis and Cashman, Thomas J.},
  journal={arXiv preprint arXiv:2612.03699},
  year={2026}
}
```
