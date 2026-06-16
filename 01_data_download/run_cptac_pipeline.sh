#!/bin/bash
# CPTAC external-validation pipeline: download -> TRIDENT (seg -> coords -> feat x7)
# Resumable: wget -c continues partial downloads; TRIDENT --skip_errors continues past bad slides.
set -u
LOG=/mnt/10t/CPTAC/pipeline.log
exec >> "$LOG" 2>&1
echo "=================================================="
echo "===== CPTAC pipeline start $(date) ====="
echo "=================================================="

cd /mnt/10t/CPTAC || exit 1
mkdir -p svs/pda svs/luad

echo "----- [1] download PDA (one per patient) -----"
wget -c -nv --retry-connrefused --tries=10 -i urls_pda_one_per_patient.txt  -P svs/pda
echo "----- [1] download LUAD (one per patient) -----"
wget -c -nv --retry-connrefused --tries=10 -i urls_luad_one_per_patient.txt -P svs/luad
echo "downloaded -> PDA: $(ls svs/pda/*.svs 2>/dev/null | wc -l)  LUAD: $(ls svs/luad/*.svs 2>/dev/null | wc -l)"

PY=/home/holiday01/miniconda/envs/trident/bin/python
TRIDENT=/home/holiday01/foundation/trident
cd "$TRIDENT" || exit 1

ENCODERS="conch_v15 virchow2 ctranspath midnight12k phikon_v2 uni_v2 resnet50"
bs_for() { case "$1" in virchow2|uni_v2) echo 64;; *) echo 128;; esac; }

for COHORT in pda luad; do
  WSI=/mnt/10t/CPTAC/svs/$COHORT
  JOB=/mnt/10t/CPTAC/trident_$COHORT
  echo "============================================="
  echo "===== [$COHORT] segmentation $(date) ====="
  $PY run_batch_of_slides.py --task seg    --wsi_dir "$WSI" --job_dir "$JOB" \
      --segmenter grandqc --gpu 0 --skip_errors
  echo "===== [$COHORT] coords (20x/256px) $(date) ====="
  $PY run_batch_of_slides.py --task coords --wsi_dir "$WSI" --job_dir "$JOB" \
      --mag 20 --patch_size 256 --overlap 0 --skip_errors
  for ENC in $ENCODERS; do
    BS=$(bs_for "$ENC")
    echo "===== [$COHORT] feat $ENC (bs=$BS) $(date) ====="
    $PY run_batch_of_slides.py --task feat --wsi_dir "$WSI" --job_dir "$JOB" \
        --patch_encoder "$ENC" --mag 20 --patch_size 256 \
        --gpu 0 --feat_batch_size "$BS" --skip_errors
  done
  echo "===== [$COHORT] feature counts ====="
  for ENC in $ENCODERS; do
    c=$(ls "$JOB/20x_256px_0px_overlap/features_$ENC/"*.h5 2>/dev/null | wc -l)
    echo "   $ENC: $c h5"
  done
done

echo "=================================================="
echo "===== CPTAC pipeline DONE $(date) ====="
echo "=================================================="
