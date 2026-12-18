#!/bin/bash
# Usage: vllm_ab.sh LABEL "export X=1 ..."  — restart mistral5 with the given tuning.env, run bench.py 3x, save text
L="$1"; T="$2"
pct exec 100 -- bash -c "printf '%s\n' \"$T\" > /opt/mistral5/tuning.env; systemctl restart mistral5.service"
sleep 5; INV=$(pct exec 100 -- systemctl show -p InvocationID --value mistral5.service)
for i in $(seq 1 120); do out=$(pct exec 100 -- journalctl _SYSTEMD_INVOCATION_ID=$INV --no-pager 2>/dev/null | grep -E 'Application startup complete|Failed with result|Error' | tail -1); [ -n "$out" ] && break; sleep 10; done
echo "[$L] $out"
pct exec 100 -- journalctl _SYSTEMD_INVOCATION_ID=$INV --no-pager | grep -iE 'pcie.?ipc|all.?reduce backend|AR backends' | tail -3 | cut -c40-260
for r in 1 2 3; do pct exec 100 -- bash -c 'set -a; . /opt/mistral5/env; /opt/mistral5-venv/bin/python /opt/mistral5/bench/bench.py 512' > /root/p2p-builds/ab-$L-$r.txt; echo "[$L] run $r: $(head -1 /root/p2p-builds/ab-$L-$r.txt)"; done
