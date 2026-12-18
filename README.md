# 4× RTX 3090: GPU P2P over PCIe + vLLM tuning for a 95B-A7B MoE

How we got working **GPU peer-to-peer (P2P) on four GeForce RTX 3090s without NVLink**, how to avoid the host crash we hit on the way, and how we tuned vLLM tensor-parallel inference on top. The result is **148 → 185 tok/s** single stream and **586 → 875 tok/s** at 16 concurrent requests, with unchanged greedy output.

> ⚠️ **Read the warnings before copying anything.** This involves an unofficial kernel driver and reflashing GPU firmware. A mistake can crash the host, corrupt memory or brick a card. Everything here worked on *our* hardware; it is shared as a record, not as a guarantee.

## Hardware and software

| | |
| --- | --- |
| GPUs | 4× PNY GeForce RTX 3090 24 GB (`10DE:2204`, subsystem `196E:136C`) |
| Board | ASRock Rack ROMED8-2T, AMD EPYC 7443P, single NUMA node |
| PCIe | Gen4; GPU0 at x8 (shared slot), GPU1–3 at x16 |
| Host | Proxmox VE, kernel 7.0.14-pve, `iommu=pt`; GPUs used from LXC containers |
| Driver | [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules) branch `595.71.05-p2p` (commit 860df94), plus NVIDIA 595.71.05 userspace |
| Model | Mistral 5 Nano (95B total / 7B active, MXFP4), Mistral's vLLM fork + an sm86 (Ampere) port, TP=4, MTP=3 |

## 1. The crash: why P2P needs Resizable BAR on GA102

The P2P fork enables P2P on GeForce cards by forcing the **BAR1** P2P path. That path needs each card's BAR1 to cover all of its VRAM (32 GB BAR1 for a 24 GB card). Our cards shipped with a vBIOS **without Resizable BAR**, so BAR1 was 256 MB. The driver then fell back to the **mailbox** P2P path. That path is unsupported on GA102 GeForce, and it computed an invalid mailbox address.

Running a P2P copy test made the GPU DMA into host RAM. The kernel then logged NVRM assertions (`kern_bus.c:298`, `kern_bus_gm200.c:89`), then `list_add corruption`, a cascade of oopses, and a reset.

**Lesson:** never enable P2P with this driver unless `lspci -vv` shows `BAR 1: current size: 32GB` on **every** card.

## 2. Safety guard (install this first)

[`host/nvidia-p2p-guard`](host/nvidia-p2p-guard) + [`host/nvidia-p2p-guard.conf`](host/nvidia-p2p-guard.conf) (goes in `/etc/modprobe.d/`) route every load of the `nvidia` module through a check:

- If every NVIDIA GPU advertises a 32 GB BAR1, the driver loads normally and P2P is enabled.
- Otherwise it loads with `NVreg_RegistryDwords="ForceP2P=0"` (P2P disabled; `nvidia-smi topo -p2p r` shows `DR`) and logs to the journal under the tag `nvidia-p2p-guard`.

This protects you after a card swap or a vBIOS restore. [`host/nvidia-p2p-safety.conf`](host/nvidia-p2p-safety.conf) is the unconditional version we used while the cards still lacked ReBAR.

## 3. Driver build

[`driver/dkms.conf`](driver/dkms.conf) builds all five modules from the fork's source tree. Copy the source tree to `/usr/src/nvidia-595.71.05/` and remove its `install.sh`, then run `dkms install`. Install the matching NVIDIA userspace with `--no-kernel-modules`; get the `.run` from NVIDIA, it is not redistributed here.

Notes:
- The 580.x P2P branch does not build on kernel 7.0 (`in_irq`, `vm_flags` API changes); 595.71.05-p2p and 610.57.04-p2p-v3 both do.
- In LXC containers, the `nvidia-uvm` device major is assigned dynamically. It moved from 510 to 511 on one reload for us, so allow both majors in the container's cgroup or re-check after a reload.

## 4. Resizable BAR via vBIOS update

Our cards came in two board revisions: P5389-0R1 (vBIOS 94.02.42.80.42) and P4932-8R1 (94.02.26.48.8F). Neither vBIOS offered ReBAR, and the motherboard BIOS needed no change.

We flashed **PNY's own ReBAR vBIOS 94.02.42.80.1E** (built for board P5382-0R1) to all four cards with `nvflash` 5.867 (Linux). Get the ROM and nvflash from PNY and NVIDIA or TechPowerUp; neither is redistributed here. Procedure:

1. Back up every card first: `nvflash --index=N --save backup-N.rom`. The NVIDIA driver must be unloaded, and anything that polls `nvidia-smi` will silently reload it.
2. Flash **one card**: `nvflash --index=N <rom>`. Do a dry run answering `n` first. Then cold boot and check `lspci -vv` for `BAR 1: current size: 32GB` and a supported list up to 32 GB.
3. Flash the rest the same way, one board revision at a time.

nvflash accepted the image as a match on both board revisions (same PCI and subsystem IDs), without any override flag. Reading the flash back after each flash differed from the image only in nvflash's update record and the InfoROM areas.

> ⚠️ The ROM's board ID (P5382) differs from both of our boards. It worked on ours; that does not make it safe for yours. Keep the backups somewhere off the machine.

## 5. Verify P2P

| Script | What it does |
| --- | --- |
| [`host/p2p_tiny.py`](host/p2p_tiny.py) | 4 KB copy between GPU0 and GPU1; run this first and check `dmesg` |
| [`host/p2p_verify.py`](host/p2p_verify.py) | 256 MiB random copies between all 12 pairs, checks the data and measures bandwidth |
| [`host/nccl_ar.py`](host/nccl_ar.py) | NCCL all-reduce bandwidth with and without P2P (`torchrun --nproc-per-node 4`) |
| [`host/p2p_lat.py`](host/p2p_lat.py) | small-copy latency, same GPU vs peer |
| [`host/post-switch-check.sh`](host/post-switch-check.sh) | driver, P2P matrix, BAR1 and vBIOS per card (written for our Proxmox setup; adapt the paths and container IDs) |

Results:

| | P2P off | P2P on |
| --- | --- | --- |
| Copy between x16 cards | 11.3 GB/s | **26.3 GB/s** (PCIe 4.0 x16 is saturated) |
| Copy involving the x8 card | 7.7 GB/s | 13.2 GB/s |
| NCCL all-reduce 256 MiB | 63 ms | 31 ms |
| NCCL all-reduce bf16 [1, 3072] (in CUDA graph) | 20 µs | 12 µs |

## 6. vLLM tuning (TP=4, MTP=3)

All measurements are greedy (`temperature=0`, `ignore_eos`); output hashes were compared for every change. Scripts are in [`vllm/bench/`](vllm/bench) and [`vllm/analysis/`](vllm/analysis); raw results are in [`results/`](results).

### Kept

1. **`NCCL_P2P_LEVEL=SYS`**: lets NCCL use PCIe P2P. A previous `NVL` setting silently forbade it.
2. **vLLM custom all-reduce over PCIe P2P** ([`vllm/patches/pcie-p2p-custom-ar.patch`](vllm/patches/pcie-p2p-custom-ar.patch), enabled by `VLLM_PCIE_P2P_FULLY_CONNECTED=1`).
   - vLLM refuses custom all-reduce on more than 2 GPUs without NVLink.
   - The patch accepts PCIe P2P as "fully connected" only if NVML reports P2P read and write OK for every pair, so it falls back to NCCL by itself if P2P is off.
   - Gain: +6% single stream, +28% at 4 concurrent requests, output identical.
   - Gotcha: vLLM's bundled `pynvml` defines `NVML_P2P_CAPS_INDEX_READ` as the tuple `(0,)` (a stray comma), so the patch uses raw values.
3. **Reduced draft vocabulary + local argmax for MTP drafts** ([`vllm/patches/mtp-draft-argmax-vocab.patch`](vllm/patches/mtp-draft-argmax-vocab.patch)).
   - A profile showed the output layer (vocabulary 262,144; 402 MB per GPU) running 4 times per step: once to verify and once per MTP draft. It was already at memory-bandwidth roofline, about 17% of GPU time.
   - With `VLLM_ML5_DRAFT_VOCAB=98304` the drafts choose only among the first 98,304 token ids. Each GPU holds 24,576 rows, and only the per-GPU (max, id) pair is gathered (`use_local_argmax_reduction`).
   - Verification still uses the full vocabulary, so output is unchanged. Acceptance stayed at about 2.05 tokens per step.
   - Gain: +9% single stream. 64k was as fast but accepted fewer drafts; 32k was slower.
4. **`--max-num-seqs 16`** with CUDA graphs up to 64 tokens: +49% at 16 concurrent requests, no single-stream cost. Greedy chat outputs are not bit-identical to the 8-sequence setup, because different kernel shapes change rounding.

| tok/s | Single | French | Code | Chat | 4 concurrent | 16 concurrent |
| --- | --- | --- | --- | --- | --- | --- |
| No P2P | 148 | | | | 356 | |
| P2P + custom all-reduce | 169 | 143 | 160 | 145 | 421 | 586 |
| **Final** | **185** | **151** | **177** | **152** | **446** | **875** |

### Tried and rejected

| Change | Result |
| --- | --- |
| FlashInfer PCIe IPC all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`) | 140 tok/s (slower), output changes |
| Forced 2-stage custom all-reduce | −2.5% single stream, +13% at 16 concurrent: a workload trade-off |
| MTP=2 / MTP=4 | 162 / 142 tok/s (MTP=4 falls outside the CUDA graph sizes) |
| Async scheduling off / depth 3 | no gain |
| Other NCCL settings (LL, LL128, Ring, channels, P2P read, CUDA memcpy) | none beat the default with P2P |
| Faster FP8 e4m3 software decode (Marlin-style shift ×256) | bit-exact, but the existing decode already runs at ~90% of memory bandwidth |
| Corpus-ranked draft vocabulary | no better coverage than token-id order |
| `nvidia-smi -lmc` (memory clock lock) | the GeForce driver keeps the reduced P2-state memory clock under CUDA |

### What the vBIOS flash is worth

Measured by reloading the driver with `ForceP2P=0`, which is what the guard does on cards without ReBAR, with the same software settings ([`results/sweep5.txt`](results/sweep5.txt)). With P2P off, the custom all-reduce patch falls back to NCCL by itself.

| tok/s | Single | French | Code | Chat | 4 concurrent | 8 concurrent | 16 concurrent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No P2P, original settings | 145 | 114 | 150 | 129 | 337 | 458 | 459 |
| No P2P, all software tuning | 155 | 138 | 154 | 148 | 318 | 508 | 783 |
| **P2P (flashed), all software tuning** | **185** | **151** | **177** | **152** | **441** | **668** | **885** |
| Gain from the flash | +19% | +9% | +15% | +3% | +39% | +32% | +13% |

Without the flash, the software changes alone still help, mostly at high concurrency (`--max-num-seqs 16` and the reduced draft vocabulary). P2P speeds up the ~101 all-reduces per token, which matters most for a single stream and moderate concurrency.

### Where the time goes (profile after tuning)

The GPU is 95% busy, so launch gaps are not the problem. Remaining shares: all-reduce about 21%, gated-delta layers about 12%, MoE experts and the other quantized layers about 8% each. Decode uses only about 25% of memory bandwidth, so it is latency-bound. See [`results/profile.txt`](results/profile.txt).

## 7. Long context, images, idle sleep

The model supports 1,048,576 tokens. With TP=4 every GPU keeps a full copy of each request's KV cache, so the default setup fits only about 380k tokens in total, and `max_model_len` was 32,768.

### Decode context parallel (DCP=4)

`--decode-context-parallel-size 4` splits the KV cache of each request across the 4 GPUs, so a 1M-token request needs only about 1.5 GiB of KV cache per GPU. The sparse-MQA backend of this model supports it. What still had to be freed:

- **Don't lower `--gpu-memory-utilization`.** This fork already defaults to 1.0, and 0.95 left less room for the KV cache.
- **Smaller work buffers:** `--max-num-seqs 2`, CUDA graph sizes `4,8` and `--max-num-batched-tokens 2048`. Several prefill buffers grow with `max_model_len`.
- **Exact 1M only without images:** 1M fits only with `--language-model-only`, which disables the vision encoder.

| Setup ([`vllm/long-context/`](vllm/long-context)) | Context | Images | Single stream | 2 concurrent |
| --- | --- | --- | --- | --- |
| Default (section 6) | 32,768 | yes | 185 tok/s | (16 concurrent: 875 tok/s) |
| `tuning-1M.env` | 1,048,576 | no | 162 tok/s | 249 tok/s |
| `tuning-736k-vision-sleep.env` | 753,664 | yes | 156 tok/s | 249 tok/s |

With images enabled, the highest context that fits is about 768k. Sleep mode (below) costs a little more, hence 736k.

**Needle test** ([`vllm/bench/needle.py`](vllm/bench/needle.py)): a code hidden in random filler text. All runs found it.

| Prompt | Position | Time to answer |
| --- | --- | --- |
| 128k tokens | 37% | 29 s |
| 512k tokens | 71% | 197 s |
| 1.03M tokens | 50% | 651 s |

Reading slows from about 4,400 to 1,600 tokens/s as the context grows, because the attention indexer scores every earlier token.

**Prefix caching works** with DCP and with the hybrid layers, which makes long chats usable ([`vllm/bench/prefix_test.py`](vllm/bench/prefix_test.py)). Resending a 115k-token prompt, or adding a chat turn to it, takes 0.48 s instead of 25 s, with 115,200 of 115,223 tokens read from the cache. vLLM's periodic log line "Prefix cache hit rate: 0.0%" is misleading: it covers only recent requests, and prompts shorter than one cache block never hit.

**Prefill chunk size doesn't matter:** 4,096 instead of 2,048 gave −2% at 115k tokens and no change at 18k, and it lowers the maximum context to 688k. Prefill is compute-bound. The first long prompt after a start or a wake-up costs about 2.6 s extra (warm-up).

### Idle sleep: weights to RAM after 3 minutes

vLLM's sleep mode (`--enable-sleep-mode`, endpoints `/sleep` and `/wake_up` with `VLLM_SERVER_DEV_MODE=1`) copies the weights to pinned host RAM and frees the GPUs. vLLM doesn't wake itself up, and a request sent to a sleeping engine just waits. A small proxy ([`vllm/idle-proxy/`](vllm/idle-proxy)) handles both:

- **Ports:** vLLM listens on `127.0.0.1:8091`, and the proxy serves the public port 8090.
- **Sleep:** after 180 s without inference requests, the proxy calls `/sleep?level=1`. That takes 1.6 s. GPU memory drops from 19.7 GB to 1 GB per card, and the 4 shards use about 66 GB of host RAM.
- **Wake:** an authenticated `/v1/*` request wakes the engine first, in 1.8 s, then is forwarded. Streaming works.
- **Passive requests:** `/health` and `GET /v1/models` are answered without waking the engine and don't count as activity, so a monitor can poll them.
- **Security:** only an allowlist of API paths is forwarded. `/sleep`, `/wake_up`, `/collective_rpc` and the other dev endpoints return 404 on the public port.
- **Trap:** a client that polls a real inference endpoint more often than the idle limit keeps the model awake forever.

### Responses API fix

With the Mistral tokenizer, `/v1/responses` rejected structured input with `'input_text' is not a valid ChunkTypes`, and LiteLLM sends structured input. [`vllm/patches/responses-input-text.patch`](vllm/patches/responses-input-text.patch) maps `input_text`/`output_text` to `text` and `input_image` to `image_url` before the chat template. All of these now work: text parts, multi-turn conversations, and images.

### KV offload to host RAM (researched, not built)

[HiSparse](https://arxiv.org/html/2608.07009) keeps a request's full KV history in host RAM and only a hot buffer of recently selected tokens on the GPU. It fetches missing top-k rows with zero-copy reads during decode. It is the right technique for indexer-based sparse attention, but in this vLLM:

- it supports only the MLA sparse backends;
- upstream it refuses DCP.

At 1M tokens under DCP=4 the main KV cache is only about 1 GB per GPU, so porting it (a new resolve/gather kernel, plus DCP support) would gain about 30% more context with images. Not worth it for now.

## Repository layout

```
host/          P2P guard, safety config, verification and latency scripts
driver/        dkms.conf for the aikitoria P2P branch
vllm/patches/  sm86 (Ampere) port, PCIe-P2P custom all-reduce, MTP draft argmax/vocab, Responses input_text fix
vllm/long-context/  tuning.env files for 1M (text only) and 736k (images + sleep mode)
vllm/idle-proxy/    proxy that puts vLLM to sleep when idle and wakes it on demand, plus its systemd unit
vllm/bench/    benchmark, sweep, needle, prefix-cache and image tests (written for a Proxmox LXC setup; adapt paths)
vllm/analysis/ NCCL microbenchmarks, FP8 decode tests, profile analysis
results/       raw sweep outputs and the profile summary
```

The patches apply to Mistral's vLLM fork at commit `16916ca8d` (`v0.1.dev1+g16916ca8d`). Known quirk in `sm86.patch`: a duplicated `@functools.cache` in `vllm/utils/deep_gemm.py` drops caching from `mqa_logits_use_mx_scales` (harmless, slightly slower).

## License

Scripts and documentation: MIT (see [LICENSE](LICENSE)). The vLLM patches are derived from vLLM and are under Apache-2.0, like vLLM itself (see [vllm/patches/LICENSE](vllm/patches/LICENSE)). The NVIDIA driver, nvflash and vBIOS images are **not** included.
