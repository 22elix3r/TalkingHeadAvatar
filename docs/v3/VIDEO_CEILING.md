# Video alternatives for the 16 GB call

29 December 2026 · [Prior Gaussian results](FLEX1_CALL.md) · [Trial protocol](TRIALS.md)

The user rejected the best FLEX-1 take. Keep the same fictional adult, room and voice fixtures. We need two answers. Can a full-frame generator make this person convincing in motion? Can a driver retain that performance while reacting to both sides of a call? No local evidence yet establishes Nora-level realism or a live pass.

## Candidate decisions

- **First offline comparison.** [SoulX-FlashHead Pro](https://github.com/Soul-AILab/SoulX-FlashHead/tree/8ca0f753181ec972eb6eff8455638f0878a74317) generates the whole crop from the portrait and audio. It can change facial appearance, posture and their timing together. Its [generation loop](https://github.com/Soul-AILab/SoulX-FlashHead/blob/8ca0f753181ec972eb6eff8455638f0878a74317/generate_video.py#L161-L194) consumes 28 new frames of audio per group at 25 Hz, or 1.12 s. Even perfect throughput would leave a grouping problem for interruption. The authors' 5090 throughput does not qualify the local 4070 Ti SUPER.
- **If Pro still looks synthetic.** [LongCat-Video-Avatar 1.6](https://github.com/meituan-longcat/LongCat-Video) targets speech-related mouth motion and long-video drift. A [third-party implementation](https://github.com/palamedes/talker) reports 5–6 minutes for 3.2 seconds on a 16 GB setup using CPU offload with **1.5**. Test 1.6 separately only after checking storage, host RAM and offload support. Use it for offline quality, with a fixed seed and no hand-picked frames.
- **Higher resolution at a substantial cost.** A [Vidu S3 Avatar Mini test](https://vram16.ullu-egg.com/en/models/vidu-s3/) reports 8 seconds at 1024 square in roughly 2½ minutes on 16 GB, with about 59 GB whole-system RAM and 61 GiB of weights. That configuration exceeds current RAM and available disk. A [different INT4 path](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4/blob/main/README.md) reports 5.54 s of warm inference for 5 s on a 4090 with upscaling. Local feasibility and quality remain open.
- **Live behavior.** [AVTR-1](https://github.com/avaturn-live/avtr-1) reports 166 ms for each 200 ms group on a 4060 Ti. It uses both sides of the conversation. Its available avatars have prepared artifacts. Our character still needs a compatible representation. Treat its listener behavior as a design reference. See the [latency analysis](RESEARCH.md) before comparing to the 80 ms future-audio budget.

If an offline performance is visibly better, first test a single-identity renderer trained on aligned approved synthetic frames. Separate motion prediction from appearance. Require stable eyes and teeth, mouth contacts, listening reactions and an interruption on fresh lines before expanding the corpus. If the teacher fails those visual checks, stop before distilling its defects. No Nora samples or motion tracks enter this experiment.

## FlashHead local status

The main Pro weights were still downloading at handoff. The header matches the expected 843 tensor names and shapes. Full integrity verification and actual generation are pending. The [pinned manifest](../../v3/flashhead/assets.json) records code, weight and configuration revisions, sizes and digests. Upstream code is Apache 2.0. The [model card](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B) lists Apache 2.0 for the Pro DiT, Wan VAE and wav2vec2. Lite and its LTX VAE are excluded. The portrait and both audio fixtures remain private, with no redistribution or training authorization inferred.

- The verified [speech encoder](https://huggingface.co/facebook/wav2vec2-base-960h) produced finite features of shape 1 × 33 × 5 × 12 × 768 on the warm greeting. Transformers reports an absent training-only masked embedding. Evaluation uses no masking.
- The VAE passed SHA-256 and pickle opcode checks with only OrderedDict, FloatStorage and tensor rebuild v2. The restricted loader ran a 33-frame repeat of the portrait through encode and decode. Isolated PyTorch peak allocations were 2,934, 4,444 and 5,552 MiB at 512, 640 and 720 square. These exclude the diffusion model and speech encoder. They say nothing about generated motion.
- The runner imports only eight verified source files in an isolated temporary package. It selects single-GPU PyTorch SDPA, eager BF16, local safetensors and restricted VAE loading. Distributed execution, optional compiled kernels, FP8 and automatic face detection are disabled. The approved portrait is center-cropped. The local environment uses system Python 3.14 and CUDA Torch 2.10.0 with an isolated overlay of transformers 4.57.3, huggingface-hub 0.36.2, diffusers 0.36.0 and loguru 0.7.3.

## Resume after the transfer

Use the existing ignored `v3/.local/flashhead/` checkout, model directories and environment. The first command verifies all model pins before inference. Stop if the warm shot fails the memory or identity check.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=v3/.local/flashhead/.venv/bin/python
flock v3/.gpu.lock "$py" -m v3.flashhead.probe warm
flock v3/.gpu.lock "$py" -m v3.flashhead.probe b audition --seeds 42 77
flock v3/.gpu.lock "$py" -m v3.bench.flashhead_review warm_42_512 b_42_512 b_77_512 audition_42_512 audition_77_512
```

Inspect `v3/artifacts/flashhead/<fixture>_<seed>_<size>/take.mp4`. B also gets a comparison against FLEX-1 at equal crop and native Pro cadence. Inspect both seeds for eyelid motion, chin slip, dental texture, gaze through pauses and changes every 1.12 s. The five reference-voice audition lines test delivery without any hand-timed gesture inputs. Only try `--size 640` and then `--size 720` on the short fixture if memory and quality warrant it. These sizes are experimental. The 14,080 MiB operating limit applies to the whole desktop. Chunk-boundary samples can miss transient usage, so profile before accepting a configuration.

The original 48 kHz WAV drives the mux. The conditioning copy is resampled offline to 16 kHz. The last video frame can include up to 1,919 samples of end padding. Trace validation uses 1,920 samples per native frame and records one service observation per group. A correct mux offset cannot establish phoneme alignment. This is an offline probe with no browser, streaming TTS or live cancellation.
