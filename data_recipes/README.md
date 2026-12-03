# Paper data recipes

Rebuild the four paper manifests from this checkout with Python 3.11. This command works offline.

```sh
python data_recipes/build_manifests.py prepared
```

The output under `prepared/data/` contains 110,000 training pairs, 22,000 validation pairs, 1,300 DROID test queries and 1,260 RH20T test queries. The builder verifies the SHA-256 of each uncompressed JSONL file against the pinned dataset revision. It preserves every record, including source IDs, labels, triplet IDs, camera direction and the order of all 100 candidates per query. The command also installs the source image checksum index under `prepared/source-images/`. [Published dataset revision](https://huggingface.co/datasets/shamangary/lpegs/tree/7a2f605779a4d5776c6b0ad40e663bf1fe628d53)

| Paper source | Recipe in this checkout | Image inputs |
| --- | --- | --- |
| ManiSkill-GC train | Frozen PickCube states, camera/light conditions, scene settings, backgrounds and simulator replay | Original PickCube-v1 motion-planning trajectory and metadata |
| ManiSkill-GC validation | Independent physical-room cases, accepted state snapshots, material conversion and replay | ManiSkill robot, YCB and room assets |
| CARLA / LAIA | Fixed-ego segments, actor-change screening, weather holdout and selected same-frame/changed-frame triplets | Original D037 R01 central-camera JPEGs |
| Virtual KITTI 2 | Scene/lighting holdouts, world-space vehicle state tests and final visibility repairs | Original scene/weather/camera JPEGs and pose annotations |
| RoboLight | Canonical setup groups, robot state checks, camera alignment, ordered Bayer donors and weights | KTH wrist PNGs and external-camera RAW files |
| DROID | Lab and episode selection, motion checks, external-camera frame indices and seeded within-lab galleries | Original external-camera videos and trajectory HDF5s |
| RH20T | Selected episodes, configuration-specific gripper scales, timestamp/motion checks, ordered gallery blocks and native-video decoding | Original reference timestamps, native RGB videos and matching native timestamps |

The compressed files under [source](source/) store each accepted query, positive and negative together with the state indices and evidence supplied by the original builder. The two group files under [retrieval](retrieval/) store each gallery once. These are the release inputs for building manifests. The [sampling code and instructions](selection/README.md) cover selection from upstream observations, including the final 25 Virtual KITTI visibility repairs.

The source selectors and RoboLight recipes came from the legacy `vggt-lpips-dataset/tools` builders. ManiSkill replay combines the `world-model/3D_metrics` renderers with the native simulator adapter from `vggt-lpips`. DROID and RH20T use the balanced DROID and native-640 RH20T preparation code from the legacy uppercase `LPEGS/scripts` checkout. The release commands run independently of those checkouts.

## Prepare source images

For CARLA, give the directory containing `extracted/data-net/`. For Virtual KITTI, give the directory containing `Scene01/` and the other scenes. The helper copies each distinct image into its paper path after checking its SHA-256. Use `train` or `validation`.

```sh
python data_recipes/prepare_source_frames.py carla validation /datasets/laia prepared
python data_recipes/prepare_source_frames.py vkitti2 validation /datasets/vkitti2 prepared
```

For RoboLight, use the metadata generated above with the [raw reconstruction instructions](../tools/robolight.md). For ManiSkill, the [rendering guide](maniskill/README.md) covers both simulators. If you have already extracted the hosted ManiSkill images, the same helper verifies them in place.

```sh
python tools/prepare_robolight.py validation --metadata prepared --output prepared --upstream-root /datasets/robolight
python data_recipes/prepare_source_frames.py maniskill-gc validation prepared prepared
```

## Prepare test images

Use Python 3.11 and `opencv-python-headless==4.11.0.86`. DROID's [recording index](retrieval/droid-recordings.json.gz) gives each original video and trajectory URL and SHA-256. Place the two videos under `UUID/ext1.mp4` and `UUID/ext2.mp4`. The decoder checks the source video and output PNGs. Add `--episode UUID` to process one episode.

```sh
python data_recipes/retrieval/decode_droid.py /datasets/droid-videos prepared/droid
```

For RH20T, the paper filenames use the frame indices from the reference timestamp stream. The native decoder maps each reference timestamp to an exact frame in the native stream, resizes to 640 × 360 and checks the quality-95 JPEG against the released frame hash. Both input trees use `cfgN/EPISODE/cam_ID/` or `RH20T_cfgN/EPISODE/cam_ID/`. Each reference camera folder supplies `timestamps.npy`. Each native folder supplies `color.mp4` and `timestamps.npy`.

```sh
python data_recipes/retrieval/decode_rh20t.py /datasets/rh20t-reference /datasets/rh20t-native prepared/rh20t
```

If you extracted the hosted RH20T archive, use the smaller recovery command for the 58 external frames. It uses frozen native indices and verifies the authorized input videos and JPEGs. Resolve test-manifest paths under `prepared/droid/` or `prepared/rh20t/`.

```sh
python data_recipes/retrieval/restore_rh20t.py /datasets/rh20t-native prepared/rh20t
```

The upstream datasets and assets retain their respective terms. [Source credits and image archives](https://huggingface.co/datasets/shamangary/lpegs/blob/7a2f605779a4d5776c6b0ad40e663bf1fe628d53/source-images/README.md) · [Test credits and image archives](https://huggingface.co/datasets/shamangary/lpegs/blob/7a2f605779a4d5776c6b0ad40e663bf1fe628d53/images/README.md)

For maintainers, [export_selections.py](export_selections.py) regenerates the eight source triplet files and two retrieval group files from the original accepted manifests and released JSONL files. It checks the labels, pair paths, IDs and candidate ordering while freezing the records.
