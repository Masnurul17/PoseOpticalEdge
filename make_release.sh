#!/usr/bin/env bash
# =====================================================================
#  make_release.sh — kumpulkan kode, checkpoint, hasil, dan log Le2i
#  dari folder kerja server ke folder repo GitHub ini.
#  Jalankan dari root folder repo ini (tempat README.md berada).
# =====================================================================
set -u
SRC=~/Documents/Multimodal_Crowdcounting/Poseoptical_iotj
DST=$(pwd)
M=$SRC/work_n640_kd2/models/le2i__base__lk_sec_stitch__p60_ssm_d64_ptdyn_nll_cw

copy() {                       # copy <sumber> <folder tujuan>; peringatan bila sumber tidak ada
  if [ -e "$1" ]; then mkdir -p "$2" && cp -r "$1" "$2"/; else echo "  [WARN] tidak ada: $1"; fi
}

echo "== kode"
for d in poe tools; do
  mkdir -p $DST/$d
  rsync -a --exclude '__pycache__' --exclude 'verify_le2i.py' $SRC/$d/ $DST/$d/
done
cp $SRC/step*.py $SRC/requirements.txt $DST/
copy $SRC/run_bench_vad.sh $DST

echo "== checkpoint CM-SSM Le2i (3 seed + 5 fold K-fold per seed)"
mkdir -p $DST/checkpoints/cmssm_le2i
cp $M/seed*.pt $DST/checkpoints/cmssm_le2i/

echo "== bundle deploy (seed 0, replay di Jetson)"
mkdir -p $DST/deploy
cp -r $SRC/deploy/le2i_n640kd2 $DST/deploy/

echo "== hasil"
copy $SRC/results_node_640_kd2/hybrid_le2i_fall_nll_cw_afa0.01.json $DST/results
copy $SRC/results_node_640_kd2_a01/collab_le2i_nll_cw_cf5.json $DST/results
mkdir -p $DST/results/jetson_bench

echo "== split dan log"
copy $SRC/work_n640_kd2/manifests/le2i.json $DST/splits
for f in run_export_n640kd2.log run_node_candidates.log run_step07_cf5_a01_v3.log; do copy $SRC/$f $DST/logs; done

echo "== checksum"
cd $DST
sha256sum $(find checkpoints deploy results splits -type f | sort) > SHA256SUMS.txt
echo "  $(wc -l < SHA256SUMS.txt) file tercatat di SHA256SUMS.txt"

echo "== cek angka"
python tools/verify_le2i.py
du -sh $DST --exclude .git
