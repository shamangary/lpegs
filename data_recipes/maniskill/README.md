# ManiSkill-GC rendering

Training replays exact states from the original PickCube-v1 motion-planning demonstrations. Each training job contains its episode, selected state indices by condition, camera configuration, foreground settings, lighting and background panorama. Rendering uses 1024 × 1024 internally and Lanczos downsampling to 512 × 512. The twenty fixed training panoramas accompany the jobs. The renderer procedurally creates the table and prop textures.

Use the original ManiSkill 3.0.1 and SAPIEN 3.0.3 runtime with PyTorch 2.8.0, h5py 3.14.0, Pillow 11.3.0, NumPy 1.26.4, click and transforms3d. The Linux CPU replay used the Lavapipe Vulkan driver, Mesa 23.2.1 and libvulkan 1.3.204. Point `VK_ICD_FILENAMES` to the Lavapipe ICD on your machine. Download the original trajectory files and run from the repository root. [Pinned PickCube source](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/tree/d674485bbffdd533914e52d272fdda34c0515608/demos/PickCube-v1/motionplanning)

```sh
hf download haosulab/ManiSkill_Demonstrations --repo-type dataset --revision d674485bbffdd533914e52d272fdda34c0515608 --include 'demos/PickCube-v1/motionplanning/trajectory.*' --local-dir inputs
python data_recipes/maniskill/render.py train inputs/demos/PickCube-v1/motionplanning prepared --episode 36
```

Omit `--episode` to render the full training split. The command checks both trajectory hashes and reports PNG checksum mismatches per episode. Repeated simulator runs can differ in pixels even with the same state and driver. Add `--require-exact-pngs` to stop on the first affected episode. For byte-identical training images across machines, use the published training archives.

Validation uses 30 separately simulated room cases. The repo includes their checksummed state snapshots and physics reports. A positive replays the query state. A negative replays the displaced-target state under the selected appearance, viewpoint or mixed condition. The final path mapping preserves the two distinct naming schemes used by the controlled and mixed renders.

Provide the original ManiSkill scene assets, including the ReplicaCAD and AI2-THOR iTHOR stages and objects, YCB objects and robot resources. For the validation runtime the legacy environment used NumPy 2.4.6, trimesh 5.0.0 and the same ManiSkill, SAPIEN, PyTorch and Pillow versions as above. First rebuild the 39 material overrides from the upstream geometry, then replay one case or omit `--case` for the whole split.

```sh
export MS_ASSET_DIR=/datasets/maniskill-assets
python data_recipes/maniskill/refine_materials.py "$MS_ASSET_DIR/data/scene_datasets" work/room-materials
python data_recipes/maniskill/render.py validation work/room-materials prepared --case bedroom_02
```

The material converter verifies the source and output meshes. Validation replay checks each snapshot and each output PNG against its paper checksum.
