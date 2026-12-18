#!/usr/bin/env bash
# Mistral 5 Nano (95B-A7B, MXFP4) on 4x RTX 3090 (sm86), TP4, MTP3, CUDA graphs.
# Runs Mistral's vLLM fork (/opt/mistral5-vllm) with the sm86 port (/opt/mistral5/port/sm86.patch).
# Knobs can be overridden in /opt/mistral5/tuning.env (optional).
# PCIe P2P (2026-12-18): NCCL_P2P_LEVEL=SYS uses GPU P2P; VLLM_PCIE_P2P_FULLY_CONNECTED=1 enables vLLM custom all-reduce
# over PCIe P2P (port/pcie-p2p-custom-ar.patch; checked against NVML P2P status, falls back to NCCL). +6% single, +28% at 4 conc.
set -euo pipefail
source /opt/mistral5/env
[ -f /opt/mistral5/tuning.env ] && source /opt/mistral5/tuning.env
source /opt/mistral5-venv/bin/activate
cd /tmp
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NCCL_P2P_LEVEL=SYS VLLM_PCIE_P2P_FULLY_CONNECTED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
M=/models/mistral-5-nano-mxfp4
MTP="${MTP:-3}"; MAXLEN="${MAXLEN:-32768}"; SEQS="${SEQS:-16}"; CAPTURE="${CAPTURE:-4,8,16,32,64}"
# Draft (MTP) tokens: per-rank argmax instead of full-logit gather, over the first 98304 token ids
# (port/mtp.py patch; verification keeps the full vocabulary, output unchanged). +9% single stream.
LOCAL_ARGMAX="${LOCAL_ARGMAX:-1}"; export VLLM_ML5_DRAFT_VOCAB="${VLLM_ML5_DRAFT_VOCAB:-98304}"
[ "${LOCAL_ARGMAX:-0}" = 1 ] && SPEC_EXTRA="${SPEC_EXTRA:-},\"use_local_argmax_reduction\":true"
SPEC_ARGS=(); [ "$MTP" != "0" ] && SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP${SPEC_EXTRA:-}}")
echo "serve.sh: MTP=$MTP MAXLEN=$MAXLEN SEQS=$SEQS CAPTURE=$CAPTURE EXTRA=${EXTRA_ARGS:-}"
exec vllm serve "$M" --served-model-name mistral-5-nano \
  --host "${VLLM_HOST:-::}" --port "${VLLM_PORT:-8090}" --api-key "$VLLM_API_KEY" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --tensor-parallel-size 4 \
  --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" \
  "${SPEC_ARGS[@]}" \
  -cc "{\"cudagraph_capture_sizes\":[$CAPTURE]}" ${EXTRA_ARGS:-}
