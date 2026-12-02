# GLM-5.3-Flash on Trainium2 (8k1k, with MTP)

`glmflash` is a serving engine for [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
(FP8 checkpoint, revision `46a050b`) on one **trn2.48xlarge** (16 Trainium2 chips, 64 logical NeuronCores at
LNC=2). It serves an OpenAI-compatible HTTP API and uses the checkpoint's own MTP layer for speculative decoding.

> **In COVEX Neuron:** this is a standalone engine. It does not import `vllm`, `vllm_neuron`, `sglang` or
> `tensorrt_llm`, and it changes nothing in `vllm_neuron/`. Results:
> [benchmarks/results/2026-11-27-glm-5.3-flash-8k1k-mtp-trn2.md](../../../benchmarks/results/2026-11-27-glm-5.3-flash-8k1k-mtp-trn2.md).

## One directory per concurrency

Each InferenceX concurrency was optimized separately, with its own kernels and layout. Each directory below is the
exact engine that was measured at that concurrency. Serve the one that matches your load.

| Directory | `--profile` | Layout | MTP drafts (AL) | Measured | Notes |
|---|---|---|---|---|---|
| `c1/` | `C1` | 1 replica over 64 ranks (latency layout) | 3 (3.00) | 95.69 tok/s/chip @ 199.1 tok/s/user | |
| `c8/` | `C8` | 2 replicas × 32 ranks | 3 (3.00) | 350.3 @ 94.2 | isolation: one-digit slip allowed* |
| `c16/` | `C16` | 2 × 32 | 3 (3.00) | 605.1 @ 89.3 | isolation: one-digit slip allowed* |
| `c32/` | `C32` | 2 × 32 | 3 (3.00) | 864.1 @ 71.8 | isolation: one-digit slip allowed* |
| `c64/` | `C64` | 2 × 32 | 1 (1.86) | 1,057 @ 47.4 | |
| `c128/` | `R1` | 2 × 32 | 1 (1.86) | 1,351.8 @ 35.1 | W8A8 routed/shared/dense MLP GEMMs, BF16 cross-rank sums** |

Tok/s/chip is total (input + output) tokens/s divided by 16 chips. Interactivity is 1000 / median TPOT.

\* The concurrent passkey isolation check accepts an answer one digit away from its own key, because the FFN's
cross-rank reduce-scatter sums in a placement-dependent order and near-tie digits can flip. No answer may contain
another request's key. A fixed-order sum would remove this at about 8% decode cost.
\** The checkpoint's own W8A8 recipe: FP8 e4m3 inputs with dynamic per-token 128-channel-group scales for the GEMMs
whose weights are FP8 in the checkpoint. Attention, state, caches, router, norms, mHC, embeddings and lm_head stay
BF16/FP32.

All other builds use FP8 checkpoint weights with BF16 activations and pass the same correctness check: greedy
outputs match an FP32 CPU oracle, exact indexer top-512 and sigmoid top-8 routing, concurrent outputs equal
sequential ones, and the outputs are deterministic.

## Running it

```bash
cd examples/covex/glm53_flash_trn2
docker build -f Dockerfile.neuron -t glm53-flash-trn2 .

C=32   # one of 1, 8, 16, 32, 64, 128
PROFILE=$([ "$C" = 128 ] && echo R1 || echo C$C)
docker run --rm --network host $(for i in $(seq 0 15); do printf -- '--device=/dev/neuron%d ' $i; done) \
    -v /path/to/GLM-5.3-Flash:/model:ro -v /path/to/neuron-cache:/cache \
    -v "$PWD/c$C":/app -w /app glm53-flash-trn2 \
    python -m glmflash.service --profile $PROFILE --host 0.0.0.0 --port 8000 --log-dir /tmp/glm-logs
```

- **First start is slow.** It compiles every graph, which takes hours. Keep `/cache` between starts.
- **Self-test.** The service self-tests on the device before it reports ready.
- **Lossless decoding.** By default MTP accepts drafts by exact greedy verification (`GLM_MTP_ACCEPT=real`).

## Benchmark protocol (how the numbers were measured)

- **Client:** InferenceX `fixed-seq point` (SemiAnalysis InferenceX, commit `67c3ed2`, in the image). Settings:
  - ISL 8192, OSL 1024, `--random-range-ratio 0.8`;
  - 10 × C prompts after a 2 × C warm-up;
  - temperature 0, `ignore_eos`.
- **Fixed acceptance for speed runs (SemiAnalysis MTP protocol).** Speed runs fix the acceptance length (AL) for
  each draft length, so the number compares hardware and kernels, not draft quality.
  - The service is launched with `GLM_MTP_ACCEPT=synthetic` and
    `GLM_MTP_AL_TABLE='{"1":1.86,"2":2.52,"3":3.0,"4":3.35,"5":3.6,"6":3.79,"7":3.93,"8":3.99}'`.
  - The engine runs the real draft and verify compute on every step, but the number of accepted tokens is set so
    that the run's mean equals the AL.
  - A run counts only if its measured tokens per verify step is within 2% of that AL.
- **Correctness runs** use `GLM_MTP_ACCEPT=real`.

```bash
cd /opt/inferencex/inferencex-e2e && .venv/bin/python -m infx.bench fixed-seq point \
    --base-url http://127.0.0.1:8000 --model zai-org/GLM-5.3-Flash --tokenizer /model --backend vllm \
    --isl 8192 --osl 1024 --random-range-ratio 0.8 --conc $C --num-prompts $((10*C)) --result 8k1k-c$C.json
```

## Limitations

- **Hardware:** the engine targets the full trn2.48xlarge only (64-core budget), with a maximum context of
  9,216 tokens.
- **Code duplication:** each directory is a near-copy of the others. They were never merged into one engine, and a
  merged build has not been measured.
- **Unit tests needing campaign data:** `glmflash/neuron/tests/test_moe_placement.py` and `test_moe_pc1.py`, and
  `glmflash/neuron/bench/bench_moe_pc1.py`, read routing dumps from the campaign repository that are not included.
  They fail without them. The served engine does not need those files.
- **Change from the measured code:** the reference loader's last fallback model path (a host home directory) was
  removed. `/model` and `/scratch/models/GLM-5.3-Flash` are unchanged.

## How it was built

An autonomous team of AI agents (vibesys, driven by Anthropic's Claude) designed and optimized the engine, guided by
the ServingStudio simulator. Every promoted change passed the protected correctness check on the device and an
independent review before promotion.
