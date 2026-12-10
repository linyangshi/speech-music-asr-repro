#!/usr/bin/env bash
# Turnkey Phase-2 runner for `colab ssh` + `tmux` (works with or without Google Drive mounted).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/speech-music-asr-repro}"
cd "$REPO_DIR"

# Auto-detect Google Drive vs local /content paths
if [ -d "/content/drive/MyDrive/HEMP_Net_Checkpoints" ]; then
  CKPT_DIR="${CKPT_DIR:-/content/drive/MyDrive/HEMP_Net_Checkpoints}"
  CACHE_DIR="${CACHE_DIR:-/content/drive/MyDrive/HEMP_Net_Datasets}"
  OUT_DIR="${OUT_DIR:-/content/drive/MyDrive/HEMP_Net_Results/neurocom_phase2}"
else
  CKPT_DIR="${CKPT_DIR:-/content/checkpoints}"
  CACHE_DIR="${CACHE_DIR:-/content/cache_datasets}"
  OUT_DIR="${OUT_DIR:-/content/results_phase2}"
fi

WORK_DIR="${WORK_DIR:-/content/data}"
MANIFEST_DIR="${MANIFEST_DIR:-/content/manifests}"
mkdir -p "$OUT_DIR" "$CACHE_DIR" "$WORK_DIR" "$MANIFEST_DIR"

# Avoid OOM on 12GB-RAM T4 nodes; use 4 workers on L4/A100
TOTAL_RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 16)
if [ "$TOTAL_RAM_GB" -lt 20 ]; then
  NUM_WORKERS=2
else
  NUM_WORKERS=4
fi

echo "=== Phase 2 SSH Runner ==="
echo "CKPT_DIR=$CKPT_DIR | OUT_DIR=$OUT_DIR | RAM=${TOTAL_RAM_GB}GB | NUM_WORKERS=$NUM_WORKERS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

FE_HARM="$CKPT_DIR/frontend_harmonic_fc_seed3407_step12000.pt"
FE_ORD="$CKPT_DIR/frontend_ordinary_fc_seed3407_step12000.pt"
FE_SHUF="$CKPT_DIR/frontend_shuffled_fc_seed3407_step12000.pt"
if [ ! -f "$FE_HARM" ]; then
  echo "ERROR: Missing $FE_HARM"
  echo "Please scp checkpoints from your Mac: scp -r <local_checkpoints> colab:/content/checkpoints"
  exit 1
fi

echo "=== [1/4] Preparing datasets (train-clean-100, test-clean, musan-music) ==="
python -m neurocom_ext.prepare_data \
  --datasets train-clean-100,test-clean,musan-music \
  --cache-dir "$CACHE_DIR" \
  --work-dir "$WORK_DIR" \
  --manifest-dir "$MANIFEST_DIR"

SPEECH_TR="$WORK_DIR/librispeech/LibriSpeech/train-clean-100"
MUSAN_DIR="$WORK_DIR/musan/musan/music"
M_TEST="$MANIFEST_DIR/test_clean_musan.jsonl"

echo "=== [2/4] Running Estimator Ablations (eta / tau / aux / Table-5 Test coords) ==="
run_ablation() {
  local name="$1" fe="$2" eta="$3" tau="$4" aux="$5"
  local rdir="$OUT_DIR/ablations/$name"
  echo "--- Ablation: $name (eta=$eta, tau=$tau, aux=$aux) ---"
  python -m neurocom_ext.train_ablations \
    --frontend "$fe" --speech-dir "$SPEECH_TR" --musan-music-dir "$MUSAN_DIR" \
    --out-dir "$rdir" --eta "$eta" --tau "$tau" --aux-weight "$aux" \
    --steps 20000 --num-workers "$NUM_WORKERS"
  python -m neurocom_ext.eval_suite \
    --frontend-kind hemp_net_sp --frontend "$fe" --estimator "$rdir/checkpoint_step20000.pt" \
    --backend wav2vec2_base --manifest "$M_TEST" --out-dir "$rdir/eval_test_clean"
}

run_ablation "eta_1.5"    "$FE_HARM" 1.5 0.10 0.1
run_ablation "eta_3.0"    "$FE_HARM" 3.0 0.10 0.1
run_ablation "eta_4.0"    "$FE_HARM" 4.0 0.10 0.1
run_ablation "tau_0.05"   "$FE_HARM" 2.0 0.05 0.1
run_ablation "tau_0.20"   "$FE_HARM" 2.0 0.20 0.1
run_ablation "no_aux"     "$FE_HARM" 2.0 0.10 0.0
run_ablation "coord_ord"  "$FE_ORD"  2.0 0.10 0.1
run_ablation "coord_shuf" "$FE_SHUF" 2.0 0.10 0.1

echo "=== [3/4] Running Fair-Comparison Baselines (+ Wav2Vec2 Shallow FC Loss) ==="
for arch in wide_backbone dccrn mpsenet_lite; do
  echo "--- Baseline: $arch ---"
  python -m neurocom_ext.train_baselines \
    --arch "$arch" --speech-dir "$SPEECH_TR" --musan-music-dir "$MUSAN_DIR" \
    --out-dir "$OUT_DIR/baselines/$arch" --eval-manifest "$M_TEST" \
    --steps 12000 --num-workers "$NUM_WORKERS"
done

echo "=== [4/4] Phase-2 Summary Table ==="
python - "$OUT_DIR" << 'PYEOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print('| Group | Model | Params (M) | WER (%) | S | D | I | SI-SNRi (dB) | STOI | PESQ |')
print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for p in sorted(root.rglob('summary.json')):
    d = json.loads(p.read_text())
    o = d['overall']
    grp = p.parent.parent.parent.name
    name = p.parent.parent.name
    pm = f"{d.get('params_m', 0):.3f}"
    snri = f"{o['si_snri']:.3f}" if o.get('si_snri') is not None else '--'
    stoi = f"{o['stoi']:.4f}" if o.get('stoi') is not None else '--'
    pesq = f"{o['pesq']:.3f}" if o.get('pesq') is not None else '--'
    print(f"| {grp} | {name} | {pm} | {o['wer_pct']:.3f} | {o['substitutions']} | {o['deletions']} | {o['insertions']} | {snri} | {stoi} | {pesq} |")
PYEOF
echo "=== ALL PHASE 2 EXPERIMENTS COMPLETE ==="
