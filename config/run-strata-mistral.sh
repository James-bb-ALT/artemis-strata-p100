#!/usr/bin/env bash
set -euo pipefail

# Artemis-Strata production launch script (Strict Pure-Q4, 128K elastic, prefill-opt)
# Replace placeholders or export environment variables before running.

MODEL_DIR="${MODEL_DIR:-/srv/ai/models/mistral/MXFP4_MOE}"
MTP_PATH="${MTP_PATH:-/srv/ai/models/mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
STRATA_BIN="${STRATA_BIN:-/srv/ai/runtimes/strata/strata-nemochonk-active}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/srv/ai/projects/m5n-opt/artifacts/draft_vocab_tekken_64k.bin}"
EXPERT_PROFILE="${EXPERT_PROFILE:-/srv/ai/projects/m5n-opt/artifacts/nemochonk-code-clean.eprof}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8081}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-<P100_GPU_UUID>}"
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}"

# Core Pure-Q4 sm_60 flags (STRATA_NC_TRUNK_Q4=0 enforces zero lossy trunk re-quantization)
export STRATA_NC_HGEMM_SM60=1
export STRATA_NC_MOE_HGEMM_MIN=8
export STRATA_NC_CPU_Q8=1
export STRATA_NC_BF16_AS_F16=1
export STRATA_NC_PIN_HOST_ARENA=1
export STRATA_NC_OUTPUT_Q8=1
export STRATA_NC_TRUNK_Q8=3
export STRATA_NC_TRUNK_Q8_PROTECT_EDGES=2
export STRATA_NC_TRUNK_Q4=0
export STRATA_NC_ROUTER_F16=1
export STRATA_NC_Q8_W8A16=1

# Artemis-Strata Decode Optimizations (exp/03, exp/08, exp/10, exp/11, exp/13, exp/15)
export STRATA_NC_HTTP_SLICE=2048
export STRATA_NC_EPROF_SAVE=0
export STRATA_NC_DUAL_EMA=1
export STRATA_NC_EMA_PIN_FRAC=0.25
export STRATA_NC_EMA_HYST=1.15
export STRATA_NC_MTP_TOPK=6
export STRATA_NC_MTP_SLOTS=32
export STRATA_NC_Q8P_PERSISTENT=2
export STRATA_NC_DRAFT_HEAD_PERS=2
export STRATA_NC_F16_PERSISTENT=0

# Artemis-Strata Prefill-Only Optimizations (exp/16, exp/17, exp/18 — zero VRAM, T>=16 only)
export STRATA_NC_MQA_PF_OPT=2
export STRATA_NC_DSA_HGEMM=1
export STRATA_NC_DSA_HIST11=0
export STRATA_NC_DSA_KTILE=32768
export STRATA_NC_COL_DEQ_OPT=1

exec "$STRATA_BIN" \
    --model "$MODEL_DIR" \
    --mtp-dir "$MTP_PATH" \
    --draft-vocab "$DRAFT_VOCAB" \
    --expert-profile "$EXPERT_PROFILE" \
    --mtp 1 \
    --mtp-depth 1 \
    --gpus 1 \
    --gpu-ids 0 \
    --ctx 131072 \
    --elastic 1 \
    --kv-init 4096 \
    --promote 2 \
    --chunk 2048 \
    --vram-reserve-gb 0.22 \
    --cpu-threads 16 \
    --conversation-cache-mib 16384 \
    --conversation-cache-slots 64 \
    --lookup 0 \
    --host "$HOST" \
    --port "$PORT" \
    --served-model-name mistral-nano
