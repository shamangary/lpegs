# RoboLight reconstruction — unfinished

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
