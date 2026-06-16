# Feature extraction with TRIDENT

Whole-slide images are segmented, tiled, and encoded with the
[TRIDENT](https://github.com/mahmoodlab/TRIDENT) pipeline. Install TRIDENT in a
dedicated environment (provides `run_batch_of_slides.py` and the patch-encoder
registry).

## Settings used in this study
- Magnification: **20×**, tile size **256×256**, overlap 0
- Tissue segmentation: **GrandQC** (`--segmenter grandqc`, confidence 0.5, holes kept)
- Encoders (`--patch_encoder`): `conch_v15`, `virchow2`, `ctranspath`,
  `midnight12k`, `phikon_v2`, `uni_v2`, `resnet50`
- Output features saved as `.h5`, then converted to `.npy` (see `h5_to_npy.py`)

## Run (per encoder)
Segment + tile once, then extract features for each encoder:

```bash
# 1) segmentation + tile coordinates (once per slide directory)
python run_batch_of_slides.py --task seg    --wsi_dir <WSI_DIR> --job_dir <OUT> \
       --segmenter grandqc --gpu 0
python run_batch_of_slides.py --task coords  --wsi_dir <WSI_DIR> --job_dir <OUT> \
       --mag 20 --patch_size 256 --overlap 0

# 2) features, repeat for each encoder
for ENC in conch_v15 virchow2 ctranspath midnight12k phikon_v2 uni_v2 resnet50; do
  python run_batch_of_slides.py --task feat --wsi_dir <WSI_DIR> --job_dir <OUT> \
         --patch_encoder $ENC --mag 20 --patch_size 256 --gpu 0 --feat_batch_size 128
done
```

Outputs land in `<OUT>/20x_256px_0px_overlap/{patches,features_<encoder>}/`.
`patches/<slide>_patches.h5` holds tile `coords`; `features_<encoder>/<slide>.h5`
holds the tile feature matrix (aligned row-for-row with the coords).

> Note: CONCH v1.5 and a few encoders were extracted at a coarser tiling than the
> 256-px coordinate grid; for spatial overlays (attention heatmaps) use an encoder
> whose per-slide tile count matches the `patches` coords (e.g. UNI v2 / CTransPath /
> ResNet-50). `attention_heatmap_abmil.py` checks this alignment automatically.

## h5 -> npy
`run_batch_of_slides.py` writes `.h5`. Convert to the `.npy` layout used by the
analysis scripts with `h5_to_npy.py` (edit `BASE_FEAT_ROOT` / `OUT_ROOT` inside).
