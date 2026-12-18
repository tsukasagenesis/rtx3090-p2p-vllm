#!/bin/bash
# Usage: sweep.sh OUTFILE "label|tuning.env content" ...   (restores production tuning.env (none) at the end)
OUT=$1; shift
for spec in "$@"; do
  L="${spec%%|*}"; T="${spec#*|}"
  pct exec 100 -- bash -c "printf '%s\n' \"$T\" > /opt/mistral5/tuning.env; systemctl restart mistral5.service"
  sleep 5; INV=$(pct exec 100 -- systemctl show -p InvocationID --value mistral5.service); st=""
  for i in $(seq 1 120); do st=$(pct exec 100 -- journalctl _SYSTEMD_INVOCATION_ID=$INV --no-pager 2>/dev/null | grep -oE 'Application startup complete|Failed with result|vllm serve: error|Engine core initialization failed' | tail -1); [ -n "$st" ] && break; sleep 10; done
  if [ "$st" != "Application startup complete" ]; then echo "$L: FAILED TO START $(pct exec 100 -- journalctl _SYSTEMD_INVOCATION_ID=$INV --no-pager | grep -E 'Error' | tail -1 | cut -c60-260)" >> $OUT; continue; fi
  b=$(pct exec 100 -- bash -c 'set -a; . /opt/mistral5/env; for r in 1 2; do /opt/mistral5-venv/bin/python /opt/mistral5/bench/bench.py 512 > /tmp/sw_$r.txt; head -1 /tmp/sw_$r.txt | grep -oE "decode [0-9.]+"; done; sed 1d /tmp/sw_2.txt | md5sum | cut -c1-8' | tr '\n' ' ')
  mp=$(pct exec 100 -- bash -c 'set -a; . /opt/mistral5/env; /opt/mistral5-venv/bin/python -I /opt/mistral5/bench/bench_multi.py')
  c=$(for n in 4 8 16; do pct exec 100 -- bash -c "set -a; . /opt/mistral5/env; /opt/mistral5-venv/bin/python -I /opt/mistral5/bench/bench_conc.py $n 512" | grep -oE 'N=[0-9]+|aggregate=[0-9.]+' | tr '\n' ' '; done)
  acc=$(pct exec 100 -- journalctl _SYSTEMD_INVOCATION_ID=$INV --no-pager | grep -oE "Mean acceptance length: [0-9.]+|Per-position acceptance rate: [0-9., ]+" | tail -2 | sed -E "s/Mean acceptance length: /acc=/; s/Per-position acceptance rate: /pos=/" | tr '\n' ' ')
  dv=$(pct exec 100 -- journalctl _SYSTEMD_INVOCATION_ID=$INV --no-pager | grep -oE "draft vocab: [^(]*|Using local argmax reduction" | head -1)
  echo "$L: single [$b] multi [$mp] conc [$c] $acc {$dv}" >> $OUT
done
pct exec 100 -- bash -c 'rm -f /opt/mistral5/tuning.env /tmp/sw_*.txt; systemctl restart mistral5.service'
echo DONE >> $OUT
