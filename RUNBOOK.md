# Phase A Runbook (rental day)

Budget gate: **US$20 max, 3–5 GPU-hours.** The clock starts when the
instance starts, not when the benchmark starts. Everything below is
ordered so the expensive minutes are never spent thinking.

## Before renting (no GPU cost)

Provider snapshot checked 2026-12-12 (verify again before paying;
stock is only visible in each console):

| Option | Single MI300X | Notes |
|---|---|---|
| AMD Developer Cloud credit | $100 credit, ~50 h at ~$1.99/h | Apply via AMD AI Developer Program; approval up to 3 business days; credit expires 30 days after deposit; powered-off instances still bill until destroyed |
| RunPod Secure Cloud | $2.39/h | Per-second billing; availability varies by region, stock has been tight |
| DigitalOcean GPU Droplet | $2.59/h | Per-second, 5-minute minimum; 20 vCPU / 240 GiB RAM / 720 GiB + 5 TiB NVMe |
| Hot Aisle | ~$2.99/h | AMD-focused; backup option |

A 4-hour Phase A run is roughly $0 with AMD credit, ~$9.60 on RunPod,
or ~$10.40 on DigitalOcean, before any storage extras. Cheaper
per-GPU rates at Vultr/TensorWave/Azure/Oracle are 8-GPU nodes; do not
rent those for Phase A.

- [ ] Confirm provider + price for a **single** MI300X (AMD Developer
      Cloud credit first, then RunPod / DigitalOcean / Hot Aisle).
- [ ] Confirm the model is downloadable without gated-access approval:
      sanity `Qwen/Qwen2.5-7B-Instruct`, main `Qwen/Qwen2.5-32B-Instruct`.
      A2 FP8 needs no separate checkpoint: it quantizes the same BF16
      weights on the fly (`--quantization fp8`, supported on MI300X).
- [ ] Copy this folder to the instance plan: `scp -r` or `git clone`
      once the repo exists. Know the exact command before you rent.
- [ ] Set a phone timer for the hard stop. Decide it now, not mid-run.

## First 15 minutes on the instance

```bash
./scripts/check_env.sh          # writes results/env.txt
rocm-smi                        # confirm 1x MI300X, ~192 GB
python3 -c "import torch; print(torch.cuda.get_device_name(0))"
vllm --version
```

If the stack is broken, time-box debugging to **45 minutes**. After
that, switch image/provider or stop the instance. Do not debug ROCm
installs on a paid clock.

## Run

```bash
# Full Phase A (A0 sanity -> A1 baseline -> A3 prefix -> A4 long ctx -> A2 FP8)
MODEL=Qwen/Qwen2.5-32B-Instruct ./scripts/run_phase_a.sh

# A2 FP8 runs by default via on-the-fly quantization of the same model.
# Optional overrides: MODEL_FP8=<fp8-checkpoint> for a pre-quantized
# checkpoint instead, or SKIP_FP8=1 to skip A2.

# Short on time/money: smaller sweep
QUICK=1 MODEL=Qwen/Qwen2.5-32B-Instruct ./scripts/run_phase_a.sh
```

Watch the first server log (`results/phase-a-raw/logs/`) until the
sanity model answers. Model download time is the biggest variable;
the 32B BF16 weights are ~65 GB.

While it runs, write down anything odd in
`notes/failures-and-limitations.md` immediately. Memory after
termination is worthless.

## Before terminating (do not skip)

- [ ] `python3 scripts/summarize.py` and eyeball the table for errors.
- [ ] Download the whole `results/` folder and `notes/`:
      `scp -r <instance>:~/mi300x-vllm-benchmark/results ./`
- [ ] Verify the download locally: summary CSV opens, raw CSVs exist,
      `env.txt` is present.
- [ ] **Terminate the instance.** Screenshot the termination/billing
      page if the provider shows one.
- [ ] Same day: fill in README results, failures, and limitations
      while the run is fresh.

## If something fails mid-run

- Server won't start for main model but sanity worked: check GPU
  memory (`rocm-smi`), lower `GPU_MEM_UTIL`/`MAX_MODEL_LEN`, read the
  log tail. One fix attempt, then fall back to a smaller main model
  and record the change.
- FP8 fails: that is a finding, not a blocker. Note the exact error,
  move on.
- Requests error at concurrency 64: keep the raw data, report the
  error count. Do not quietly drop the run.
