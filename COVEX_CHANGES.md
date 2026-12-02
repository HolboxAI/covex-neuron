# COVEX changes vs stock vllm-neuron

Every change COVEX carries on top of upstream, in one place, so customers know what they get and the vllm-neuron community can pick any change. Each row is one squash commit on `main`.

| Change | Flag (set `0` for stock behavior) | Default on for | Result | Upstream status | Commit / PR |
|---|---|---|---|---|---|
| Qwen3-ASR audio-encoder MLP on the nkilib NKI kernel | `VLLM_NEURON_ASR_AUDIO_MLP_NKI` | Qwen3-ASR | +18% audio-s/s at concurrency 8, TTFT −25% to −46% ([results](benchmarks/results/2026-11-24-qwen3-asr-1.7b-audio-mlp-nki.md)) | Candidate: not yet sent | In review |
| Qwen3-ASR as two TP4 replicas behind a round-robin proxy, instead of one TP8 server ([recipe](examples/covex/qwen3_asr_two_replicas/serve.sh)); no engine code change | None: opt in by serving with the recipe | – | +34.9% audio-s/s at concurrency 8, −10.2% at concurrency 1, same WER ([results](benchmarks/results/2026-11-28-qwen3-asr-1.7b-two-tp4-replicas.md)) | COVEX-only: a deployment recipe, not engine code | This PR |
| Qwen3-TTS-1.7B-CustomVoice streaming TTS server on one Trainium2 chip ([server](examples/covex/qwen3_tts_trn2/README.md)): continuous batching over 3 LM replicas, speculate-and-verify code prediction with exact sampling, NKI streaming codec, deadline-aware admission; standalone, no `vllm_neuron` change | None: opt in by running the server | – | 26.54 req/s VoxServe goodput on 1 × Trainium2 (H100, VoxServe paper: VoxServe 47, SGLang-Omni 30, vLLM-Omni 6); stock `vllm-neuron` has no TTS path ([results](benchmarks/results/2026-11-24-qwen3-tts-1.7b-trn2-goodput.md)) | COVEX-only: a standalone model server, not engine code | This PR |

**Upstream status values:**
- **Candidate:** generally useful, to be sent to vllm-project/vllm-neuron.
- **Sent:** `vllm-project/vllm-neuron#N` is open.
- **Merged upstream:** the change is dropped from COVEX at the next sync that contains it.
- **COVEX-only:** model- or customer-specific, with the reason stated.

**Picking a change into your own vllm-neuron:** each row is one commit. `git cherry-pick <sha>` applies it to stock vllm-neuron. Every commit carries a DCO `Signed-off-by`, like upstream requires.
