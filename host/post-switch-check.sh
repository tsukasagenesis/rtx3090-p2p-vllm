#!/bin/bash
# Check after switching to aikitoria 595.71.05-p2p open module (2026-12-17).
echo "== kernel: $(uname -r)"
echo "== module: $(modinfo -F version nvidia) $(modinfo -F license nvidia)  loaded: $(cat /proc/driver/nvidia/version 2>/dev/null | head -1)"
echo "== gpu_unlock:"; journalctl -k -b | grep -E 'gpu_unlock: (unlocked|unlock failed|no supported)' | sed 's/^/  /'
echo "== nvidia-smi:"; nvidia-smi --query-gpu=index,pci.bus_id,driver_version,pstate --format=csv,noheader || echo "!! nvidia-smi FAILED"
echo "== Xid/NVRM errors:"; journalctl -k -b | grep -iE 'xid|NVRM:.*(error|fail)' | head || true
echo "== device majors (now vs before):"; grep -E 'nvidia|uvm|caps' /proc/devices; diff <(grep -E 'nvidia|uvm|caps' /proc/devices) /root/p2p-builds/pre-reboot-devices.txt && echo "  unchanged"
echo "== P2P read matrix:"; nvidia-smi topo -p2p r
for ct in 100 101; do echo "== CT $ct: $(pct exec $ct -- nvidia-smi -L 2>&1 | wc -l) GPUs, driver $(pct exec $ct -- nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1 | head -1)"; done
echo "== vBIOS + BAR1 (ReBAR) per card:"; for d in 01 45 81 c1; do echo "  $d: $(lspci -vv -s $d:00.0 | grep -E 'BAR 1: current' | sed 's/^\s*//')"; done
nvidia-smi --query-gpu=index,vbios_version --format=csv,noheader | sed 's/^/  /'
