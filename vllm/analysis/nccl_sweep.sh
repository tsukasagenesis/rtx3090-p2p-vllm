#!/usr/bin/env bash
# Sweep NCCL env variants for small all-reduces. usage: nccl_sweep.sh W [GPU list]
source /opt/mistral5-venv/bin/activate; cd /tmp
W=${1:-4}; export CUDA_VISIBLE_DEVICES=${2:-0,1,2,3}
run() { local label="$1"; shift; env "$@" timeout -k 5 120 torchrun --nproc-per-node $W --master-port $((29600+RANDOM%300)) /opt/mistral5/analysis/nccl_ar.py "$label" 2>&1 | grep -E "W=|Error|error" | head -3 || true; [ ${PIPESTATUS[0]} = 124 ] && echo "$label TIMEOUT"; }
run "default"
run "P2P_LEVEL=NVL (serve.sh)" NCCL_P2P_LEVEL=NVL
run "PROTO=LL" NCCL_PROTO=LL
run "PROTO=LL128" NCCL_PROTO=LL128
run "PROTO=Simple" NCCL_PROTO=Simple
run "ALGO=Ring" NCCL_ALGO=Ring
run "ALGO=Tree" NCCL_ALGO=Tree
run "ALGO=Ring PROTO=LL" NCCL_ALGO=Ring NCCL_PROTO=LL
run "ALGO=Tree PROTO=LL" NCCL_ALGO=Tree NCCL_PROTO=LL
run "P2P_DISABLE=1" NCCL_P2P_DISABLE=1
run "SHM_DISABLE=1" NCCL_SHM_DISABLE=1
run "P2P_DISABLE SHM_DISABLE (net)" NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
run "MAX_NCHANNELS=1" NCCL_MAX_NCHANNELS=1
run "MAX_NCHANNELS=2" NCCL_MAX_NCHANNELS=2
run "MIN/MAX_NCHANNELS=4" NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4
run "NTHREADS=64" NCCL_NTHREADS=64
run "BUFFSIZE=1M" NCCL_BUFFSIZE=1048576
run "SHM_USE_CUDA_MEMCPY=1" NCCL_SHM_USE_CUDA_MEMCPY=1
run "LL+1ch" NCCL_PROTO=LL NCCL_MAX_NCHANNELS=1
run "LL+2ch" NCCL_PROTO=LL NCCL_MAX_NCHANNELS=2
run "P2P_LEVEL=SYS (force P2P)" NCCL_P2P_LEVEL=SYS
