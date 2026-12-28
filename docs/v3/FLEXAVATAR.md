# FlexAvatar++ for one fictional character

Research and reproduction plan, 29 December 2026 · [V3 plan](../../V3_ONE_AVATAR_PLAN.md) · [Shot specification](../../v3/character/manifest.json) · [Acceptance criteria](TRIALS.md)

**Decision.** Reproduce the visual tests first. Use an existing expression-conditioned Gaussian model to see whether our character retains her identity, eye detail and dental structure through a turn. Try a small character-specific correction only after identifying its failure. Train a camera-orbit LoRA only if missing views are the problem. The webcam demo shows how to render a performance supplied by a person. We still need to generate the performance from live dialogue.

**Scope.** The target is our approved fictional adult, 320–400 px face height in a 1280×720 call at 30 Hz on the 16,376 MiB RTX 4070 Ti SUPER. We can afford offline preparation for one character. Generalization to arbitrary selfies and a full 360° orbit are useful research comparisons but unnecessary for this shot. No model was installed or run for this report.

## What is actually available

The reference is **Cheng Peng et al., FlexAvatar++**, [paper v2](https://arxiv.org/abs/2612.23969v2), first submitted 15 December, revised 16 December 2026. [Project and video comparisons](https://pengc02.github.io/flexavatarpp/) · [presentation](https://www.youtube.com/watch?v=xRbSTIm1N9s) · [original Peng et al. paper](https://arxiv.org/abs/2512.17717). The inspected [PDF](https://arxiv.org/pdf/2612.23969v2) SHA-256 was `ab7fd5f91f65a8a0ff9bc1e63ec357cdde594fc7330cdf96b13276f3e8c81294`.

As of this review, the project page linked the papers and videos. Searches of the author's [public repositories](https://github.com/pengc02?tab=repositories), GitHub repositories and Hugging Face models, datasets and Spaces did not establish a public ++ inference package, RMS adapter, reconstruction weights, neutralizer, dynamic weights, FaceCap split or FaceGen corpus. This is a finding about discoverability, not a statement that access is impossible.

| Goal | Feasibility and smallest missing piece |
|---|---|
| Run the original ++ renderer on a sample | Ask for one redistributable neutral latent, driver and decoder weights, control example, UV mask, camera and render conventions. This isolates the demo without Wan or the training corpus. |
| Reconstruct our character using ++ | Also need the image encoder, neutralizer, fitting and preprocessing recipe. Ask for the single-view path from Table 4 first. Five-view parity additionally needs RMS weights and view selection. |
| Train from scratch and reproduce the paper's benchmark | Requires the capture and generated datasets, exact held-out splits, training recipe and far more resources than the local machine. No claim of parity. |
| Reproduce the key effects for this one character | Feasible experiment with released alternatives, bounded controls, local fitting and blind comparisons. Quality and speed remain unmeasured. |

For an author request, use the correspondence details on the paper and ask Zhuo Su and Yebin Liu for an inference-only research release, dependencies and terms. Request a known input/output sample, depth normalization, camera trajectory and selected view indices, expression basis and rotations, and the adapter target list including image attention. No request has been sent. Continue via the experiment below without waiting.

## What the demos and ablations establish

I inspected sampled frames from three silent author clips. These are selected examples with no independent measurement.

- [Position and mouth comparison](https://pengc02.github.io/flexavatarpp/assets/videos/qualitative/ab_pos_mouth.mp4?v=7) at 3.6 and 9 s. The tight squint shows a crease across the nose and between the eyes that largely disappears without the spatial signal. The mouth crop shows softer tooth boundaries without dedicated mouth supervision. Even the full result differs from the captured teeth and eye opening.
- [Single image versus synthesized views](https://pengc02.github.io/flexavatarpp/assets/videos/qualitative/ab_rms_input.mp4?v=7) around 7–10 s. The visible gains concentrate on earring shape, side hair and hat embroidery. This clip provides little evidence for better articulation.
- [Webcam demo](https://pengc02.github.io/flexavatarpp/assets/videos/demo/live_laptop.mp4) around 8.7, 17.4 and 21.7 s. The rounded mouth, tooth display and eye movements follow a human driver. At 17.4 s the overlay shows 12.02 ms tracking, 1.95 ms animation and 1.17 ms rendering. These are on-screen readings from one frame. The file is 25 fps. Neither the overlay nor the file measures end-to-end speech, encoding, browser playback or interruption.

[Table 4](https://arxiv.org/pdf/2612.23969v2#page=11) reports self-reenactment on FaceCap. Lower LPIPS is better. Full MobileUNet scores 0.1251, versus 0.1577 without the differential position map, 0.1469 without FaceGen, 0.1311 without RMS input views and 0.1295 without mouth supervision. The first change replaces the position map with broadcast coefficients. The mouth occupies few pixels, so judge the enlarged crop as well. These interventions concern different training and input conditions. Their effects cannot be added. Table 3 evaluates the 97-frame view generator, not live avatar video.

In [Table 2](https://arxiv.org/pdf/2612.23969v2#page=10) the authors report higher self-reenactment identity similarity for Kirschstein's FlexAvatar than UIKA (0.7417 vs 0.6459), while UIKA has lower cross-reenactment expression error (0.0893 vs 0.1214). ++ scores 0.8605 and 0.0845 respectively. Sixteen held-out FaceCap identities and author evaluations do not determine the best renderer for our character. Keep the existing [UIKA comparison](GAUSSIAN_DECISION.md) and add a limited FLEX-1 test for identity and expressive detail.

## The paper's pipeline

### 1. Offline multiview synthesis and LoRA

[Section 3.2 and Appendix A](https://arxiv.org/pdf/2612.23969v2#page=16) specify **Wan2.1-Fun-14B-Control**. [Pixel3DMM](https://github.com/SimonGiebenhain/Pixel3DMM/tree/fcd1fa973c7715b02a8948dfc679dff53cf85924) estimates FLAME and the camera. Freeze facial expression while moving the camera. Generate depth from the fitted mesh for every camera. For training, the RGB target is a rerendering of a captured reconstruction under those same cameras. Encode depth and portrait separately. Append zero time slices to the portrait latent. At each step concatenate noisy video, depth and padded portrait in that order, on the channel axis. The model predicts flow velocity.

- **Published adapter.** Rank 64, alpha 64. In all 40 transformer blocks target self- and cross-attention query, key, value and output plus both feed-forward linears. Freeze the base DiT, VAE and text and image encoders. Train only the adapters with AdamW, learning rate 0.0001, weight decay 0.01, BF16, one sample per GPU, no accumulation, five epochs. The paper does not enumerate separate image K/V names.
- **Training data.** 2,000 FaceCap identities × 20 expressions, roughly 40,000 paired sequences. Each is 97 frames at 752×1024, with 17 transition and 80 full orbit frames. That is 3.88 million RGB frames before depth, about 8.15 TiB if materialized uncompressed as RGB8. Authors report about two days on eight 80 GB GPUs for this stage alone.
- **Creating one head.** 13 frames with 5 transition and 8 orbit frames. Use 50 sampling steps, guidance 5.0, merge strength 1.0. Reported RMS time is about seven minutes on one 80 GB GPU. Evaluation uses **five synthesized views**. Do not mistake five transition frames for the five inputs. The exact five indices, depth encoding, camera intrinsics, prompts and training noise schedule require verification.

This LoRA learns a camera-controlled view transformation across people. An identity LoRA trained on unrelated portraits or a talking clip changes the task. A turntable video with varying jaw and gaze gives the reconstructor mutually inconsistent geometry.

### 2. Reconstruct and neutralize once

The image encoder combines RGB patches with six Plücker ray components. Eight transformer blocks with eight heads aggregate the views into 4,096 UV queries of width 512. The decoder maps the resulting 64×64×512 latent to 256×256×23 parameters. Each valid texel contributes position offset, rotation, scale, opacity and first-order spherical harmonics (3+4+3+1+12). The paper retains 56,875 Gaussians. A roughly 1.95M-parameter residual U-Net maps an expressive input latent to neutral using paired expressions of the same identity. Its losses cover latent alignment, neutral preservation, idempotence and two-scale rendered LPIPS. Cache the neutral latent and its upsampled 256×256×32 features. Together these two dense arrays are 8 MiB at two bytes per element, excluding all models, buffers and rasterization.

### 3. Drive the face every frame

Build a 256×256×3 field from the difference between the expression-deformed and neutral FLAME surfaces sampled in the same UV space, holding pose canonical. Concatenate it with 32 cached identity channels and 12 broadcast pose channels for neck, jaw and both eyes. MobileNetV3-Large with a U-Net decoder maps 47 channels to 32. Downsample and project back to 512, add the residual to the neutral latent and decode the changed Gaussians. This lets wrinkles, mouth appearance and geometry change together. Avoid a second independent lip warp. The paper's 1.325 ms driver and 0.628 ms decoder figures in Table 5 exclude complete rasterization and delivery. No explicit clothing or body model is provided.

### 4. What supplies expression detail

The authors combine 2,000 captured identities at 50 expressions and 30 views with about 10,000 curated synthetic identities at 50 frames and 12 views. The latter use FFHQ and Seedream portraits, dense RMS, 12 views within ±90° and **LivePortrait** animation synchronized across views. The authors use captured targets as the final quality reference. Our existing LivePortrait outputs can test the data pipeline, but learning solely from those outputs risks preserving the very drift we want to remove.

Each branch trains for 50 mixed epochs then 10 FaceCap-only epochs with mouth LPIPS raised from 1 to 10. Eight 80 GB GPUs, batch four per GPU, BF16 and AdamW at 0.00003 are reported. The dynamic stage freezes the static encoder and decoder. Its targets include the corresponding expressive latent encoded from multiview ground truth. The loss uses image L1, SSIM loss, global LPIPS and mouth LPIPS, plus latent matching. A single portrait does not supply those supervision pairs. No amount of low-rank tuning creates the missing observations.

## Resources that can be used now

| Component | Verified resource | Boundary |
|---|---|---|
| Rigged head control | [UIKA source and asset audit](GAUSSIAN_DECISION.md#source-level-checks-before-spending-gpu-time) | Public checkpoint. No explicit teeth in the inspected default configuration. Reconstruct once and compare cached versus stock rendering. |
| Expression-dependent head | [Kirschstein et al. FLEX-1](https://github.com/tobias-kirschstein/flexavatar/tree/6e009870cad61150163da30b7ee4fedca316d773) · [checkpoint endpoint](https://kaldir.vc.cit.tum.de/flexavatar/models/FLEX-1/checkpoints/ckpt-900k.pt) | Separate CVPR work. HEAD returned 200 and 729,835,514 bytes. Contents and peak memory untested. [Author statement](https://github.com/tobias-kirschstein/flexavatar/issues/2) describes inference release and camera alignment. |
| Source tracking | [Pixel3DMM](https://github.com/SimonGiebenhain/Pixel3DMM/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/README.md) · [FLEX-1 setup](https://github.com/tobias-kirschstein/flexavatar/blob/6e009870cad61150163da30b7ee4fedca316d773/README.md) | Track each image offline. Verify the packaged tracking fork against the linked source, camera convention, FLAME revision, jaw, eyes and crops. |
| Optional additional views | [DiffPortrait360](https://github.com/FreedomGu/Diffportrait360/tree/91106e7098d8fbd84a1e397033136322a969c1eb) · [models](https://huggingface.co/gym890/diffportrait360/tree/main) | A view-generation comparator. Refit its cameras. [HumanOrbit](https://github.com/otiek/HumanOrbit/tree/7671e47ae1156ca442d467d9068230fc7044e7a1) links a real orbit LoRA for Wan I2V 480P, a different base and full-human task. Neither is the ++ adapter. |
| Synthetic pipeline reference | [HeadEngine](https://github.com/Zijian-Wu/HeadEngine/tree/bff44eae11c328bef4f5c88d839a0e35063cb9f6) | UIKA's synthetic pipeline. Its default matting batch targets 48 GB. Start with a single sample if using a stage. No role as independent ground truth. |
| Optional training sources | [FaceScape](https://github.com/zhuhao-nju/facescape) · [RenderMe-360](https://renderme-360.github.io/) | Candidate textured scans and calibrated multiview sequences, respectively. Check research access, subject permissions, coverage and fit quality before use. These datasets cannot reproduce the paper's split. An original rig rendered offline can test camera and conditioning code without using either dataset. |

**Access and safety.** FLEX-1 and Pixel3DMM repositories carry CC BY-NC 4.0 licenses. Check weights, fitted assets, datasets, FLAME registration and third-party component terms separately. The Wan model cards indicate Apache-2.0. No commercial-use filter was applied. Inspect the [FLEX-1 loader](https://github.com/tobias-kirschstein/flexavatar/blob/6e009870cad61150163da30b7ee4fedca316d773/src/flexavatar/model_manager/flexavatar_model_manager.py#L31-L35) before loading anything. It calls torch.load without explicit restrictions. Require trusted provenance, static inspection and restricted tensor-only loading or verified safetensors. Check helper models and plugins separately. Do not execute setup scripts blindly. Keep source media, derivatives, weights and traces local. No Nora training or legacy asset reuse.

## Can a LoRA fit on this computer?

I read the Hugging Face metadata and the first 512 KiB of each pinned transformer file with HTTP range requests. No deserialization or tensor allocation. The headers report BF16 and a 48-channel input convolution for both bases. Sizes are binary units. These are storage calculations, not training peaks.

| Base | Transformer alone | Repository files | Proposed targets | Adapter weights alone |
|---|---:|---:|---|---:|
| [Wan2.1-Fun-14B-Control](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-Control/tree/4f5b7cbba88ad8da3043907d393ee19b1e725f5c) | 30.54 GiB | 46.08 GiB | 400 linears at rank 64 | 306,708,480 values, 585 MiB BF16 |
| [Wan2.1-Fun-1.3B-Control](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-Control/tree/ce96ebd52b1134d2c8a903ceb491ab27aa1e5b7c) | 2.91 GiB | 18.45 GiB | 300 linears at rank 8 | 10,936,320 values, 20.86 MiB BF16 |

The calculation uses rank × (input width + output width) per projection, excluding distinct image K/V projections. The adapter count for ++ is an interpretation pending release. A 16-byte-per-trainable-value budget would already add 4.57 GiB at rank 64. Gradients, optimizer state, activation memory, attention, VAE and conditioning compete for space. At review, home had about 30 GiB free and the ComfyUI volume about 19 GiB. The full 14B checkpoint alone exceeds the GPU and available space on either partition. We verified no usable local Fun Control checkpoint. A 14B [low-memory inference example](https://github.com/modelscope/DiffSynth-Studio/blob/83ded2927887d556c3240ae137c815f789fbac95/examples/wanvideo/model_inference_low_vram/Wan2.1-Fun-14B-Control.py) uses CPU offload and quantization. It does not validate 97-frame training here.

The public [14B](https://github.com/modelscope/DiffSynth-Studio/blob/83ded2927887d556c3240ae137c815f789fbac95/examples/wanvideo/model_training/lora/Wan2.1-Fun-14B-Control.sh) and [1.3B](https://github.com/modelscope/DiffSynth-Studio/blob/83ded2927887d556c3240ae137c815f789fbac95/examples/wanvideo/model_training/lora/Wan2.1-Fun-1.3B-Control.sh) training examples use rank 32 and video plus control video. [FunControl](https://github.com/modelscope/DiffSynth-Studio/blob/83ded2927887d556c3240ae137c815f789fbac95/diffsynth/pipelines/wan_video.py#L568-L613) can fill missing conditioning with zeros. Passing a separate reference image can follow a different path. Verify the actual transformer input numerically against Eq. 1 before training. Matching the model name or the number of channels alone is insufficient.

### Recheck adapter estimates without downloading models

Run this optional Python snippet with network access. It reads bounded header ranges and fails if the server ignores the request. The full file hashes advertised by the Hub are `c3964786fab26a715ef5421a9e19f7130a0cec0e23c18999118209347e9891c6` and `9ff6289322b41bf187206eac2a57e85ce85c9ee5bfe8bc44eabeaeb86b44129a` respectively. A header check cannot verify a full file hash.

```python
import json
import re
from urllib.request import Request, urlopen

for size, revision, rank, blocks in [
    ("14B", "4f5b7cbba88ad8da3043907d393ee19b1e725f5c", 64, 40),
    ("1.3B", "ce96ebd52b1134d2c8a903ceb491ab27aa1e5b7c", 8, 30),
]:
    url = (f"https://huggingface.co/alibaba-pai/Wan2.1-Fun-{size}-Control/"
           f"resolve/{revision}/diffusion_pytorch_model.safetensors")
    with urlopen(Request(url, headers={"Range": "bytes=0-524287"}), timeout=30) as res:
        if res.status != 206 or not res.headers["Content-Range"].startswith("bytes 0-524287/"):
            raise ValueError("Expected a bounded prefix")
        n = int.from_bytes(res.read(8), "little")
        if not 0 < n <= 524280:
            raise ValueError("Unexpected header length")
        tensors = json.loads(res.read(n))
    tensors.pop("__metadata__", None)
    targets = [v for k, v in tensors.items() if re.fullmatch(
        r"blocks\.\d+\.((self|cross)_attn\.[qkvo]|ffn\.[02])\.weight", k)]
    assert len(targets) == 10 * blocks
    assert all(v["dtype"] == "BF16" for v in tensors.values())
    params = sum(rank * sum(v["shape"]) for v in targets)
    print(size, max(v["data_offsets"][1] for v in tensors.values()) / 2**30,
          "GiB base", params, "adapter parameters", params * 2 / 2**20, "MiB BF16")
```

## Local reproduction plan

All stages below are proposed experiments. The first deliverable is a paired short video on this character. Stop before scaling a failed experiment. Keep the existing [LivePortrait B take](PERFORMANCE.md) as the visual baseline. Execute GPU trials one at a time under the V3 lock, with isolated environments, pinned manifests, per-stage peaks and 48 kHz traces. No unreviewed package or weights in the call process.

### A. Establish the closest public baseline

1. **Control.** Run UIKA's stock versus cached head check from the [previous plan](GAUSSIAN_DECISION.md#acceptance-sequence). Hold pose and expression fixed separately. This gives a reference for ordinary skinning and measured rotation errors.
2. **Expression-conditioned alternative.** Inspect FLEX-1 with its bundled test first, then the approved portrait. Compare feed-forward to 50 and 200 steps of [latent fitting](https://github.com/tobias-kirschstein/flexavatar/blob/6e009870cad61150163da30b7ee4fedca316d773/src/flexavatar/model/inversion.py#L53-L144). The upstream default fits for 200 steps with frozen model weights and can optimize per-view expression offsets. Disable these offsets initially to avoid hiding inconsistent cameras. Record SAM and DINO losses and memory separately. If necessary, test an explicitly labelled reduced-loss variant. Reuse the best identity code with the image encoder unloaded after verifying numerical parity. Fitting this code is the cheapest form of character personalization to test.
3. **Respect the control basis.** The released [model config](https://github.com/tobias-kirschstein/flexavatar/blob/6e009870cad61150163da30b7ee4fedca316d773/models/FLEX-1/model_config.json) uses a 32×32 query grid, width 768 and an eight-layer expression transformer. Its [control vector](https://github.com/tobias-kirschstein/flexavatar/blob/6e009870cad61150163da30b7ee4fedca316d773/src/flexavatar/config/expression_config.py) contains 100 expression, 12 eye, 2 eyelid, 6 neck, 6 jaw and 9 global pose values in that order. Check rotation conventions and physical scale with one-axis sweeps. Do not substitute the ++ 12-vector or pad LivePortrait keypoints. Use the same physical targets through separate fitted adapters. Replace the [example's moving camera](https://github.com/tobias-kirschstein/flexavatar/blob/6e009870cad61150163da30b7ee4fedca316d773/scripts/render_example.py#L101-L110) with the calibrated call camera. Apply global pose exactly once.
4. **Output.** Render the 25-cell grid at yaw −12°, −6°, 0°, +6°, +12° crossed with neutral, blink, seal, open and round. Add a smooth ±20° stress pass outside normal operation. Produce the same 12.27 s Voice B audio with matched target expressions and camera. Include a fixed-expression turn, a smile with visible teeth, an asymmetric squint, sideways gaze, full closure and a gaze return. Review the cropped face and full shot silently, then voiced. Hide renderer labels and randomize order. Save raw and encoded versions, trajectories, landmark residuals, alpha and timings separately.
5. **Decide.** Reject lost identity, face sliding over a rigid jaw, popping hair, double teeth, frozen eyes or a visible collar seam. Separate a poor retarget by comparing realized landmarks to requested controls. For drift, compare projected rigid anchors to observed lips during fixed-expression rotation and repeat with inverse camera motion. Inspect the difference at call size. If both renderers fail the neutral still, fix identity before training expression detail. If the single-view result already survives the turn, skip Wan.

### B. Test missing views before training a view generator

For one character, manually review a small set of same-expression targets rather than learning to synthesize thousands of identities. Start with the approved frontal image. Create candidate left/right three-quarter views from that source using a controlled image generator or the view comparator above. Keep lighting, jaw, gaze, focal length and hair part fixed. Fit and check cameras independently. Discard changed eyes, teeth, hairline or ears. These are hypotheses about invisible geometry.

Compare one real source, three views (0°, ±25°) and five (add ±50°) with otherwise fixed fitting budget. These angles are a local design, not Peng's undocumented indices. For FLEX-1 the [fitter](https://github.com/tobias-kirschstein/flexavatar/blob/6e009870cad61150163da30b7ee4fedca316d773/src/flexavatar/model/inversion.py#L53-L107) can share one code across view batches. Keep two intermediate angles out of fitting. Evaluate at unseen viewpoints, including inside the call range. Report consistency and human preference rather than ground-truth accuracy for imagined views. If additional images hurt frontal likeness, drop them. If they help, retain the fitted code. No LoRA is necessary just to repeat that result.

### C. Reproduce the expression benefit for one identity

**Entry condition.** The neutral identity and turn pass but skin creases, lips or teeth fail. Use the better cached renderer. Keep a fixed neutral code and freeze its network. Assemble a small supervised set for the fictional adult, starting with 12 distinct static expressions × 3 views. Include smiling with and without tooth display, rounded lips, a lip seal, open vowels, blinks, squints and brow movement. Author or curate the key expressions against our original portrait and one consistent dental reference. Use the same fitted surface and cameras for all views. Reject target pairs that change identity. Reserve four further expression combinations, intermediate angles and complete motion sequences before optimization. Weak generated targets can test consistency but cannot independently establish photorealism.

- **First experiment.** Compare the unmodified fitted code to a small, zero-initialized local residual at the decoder input or on canonical Gaussian attributes. Keep stable correspondences. Build the canonical UV displacement field from the exact supported mesh and feed jaw, neck and eye rotations separately. For an incompatible grid, explicitly map UV to the renderer's surface samples or stop. Start with appearance and opacity, then allow tightly bounded local geometry corrections only where needed. Multiply by an anatomical mask and enforce zero residual at rest. Never move upper teeth with the jaw.
- **Controlled ablation.** Keep data, camera, seed and optimizer fixed. Compare broadcast expression coefficients against the position field, then add mouth supervision. Begin with batch one, 256 px crops and 100 update steps. Check gradients, overfit a single target and validate that neutral is unchanged. Only then run up to 1,000 steps with 512 px evaluation, checking held-out views every 100 steps. Use image reconstruction, perceptual mouth and eye crops, seal/landmark error and a penalty on unexplained frame-to-frame variation. Compare mouth weights 1 and 10. The paper's latent loss requires compatible expressive latents. Omit and disclose it if unavailable.
- **Alternative character LoRA.** If fitting and a local residual fail, test rank 4 then 8 on verified expression-transformer projections of FLEX-1. Log exact parameters and confirm zero-initialized output parity and frozen base gradients. Never train on a single neutral image or use this to compensate for wrong pose. This is our proposed adaptation, separate from the paper's Wan LoRA.
- **Decision.** Keep a correction only if the held-out combinations and moving clips improve without a new visual defect. A local gain on train images is insufficient. When the source has no believable mouth interior, a matched Blender dental pass may provide better supervision than additional optimization. If no trustworthy expressive targets exist, stop training and retain the strongest baseline.

### D. Conditional Wan LoRA experiment

**Entry condition.** The character genuinely needs multiview evidence, available image methods fail camera or identity consistency, and aligned training pairs are available. Otherwise this is separate research. Use the 1.3B Control model as a deliberately smaller test. No GPU fit has been demonstrated.

1. Validate camera geometry on an original textured test rig. Render RGB and matching FLAME depth with identical intrinsics and transforms. Freeze the expression within a sequence. Save source image, cameras, face mask, lighting, depth units and near/far planes. A plain FLAME depth mesh alone cannot supervise RGB appearance. No unrelated orbit clips or arbitrary prompts as paired training data.
2. For an initial feasibility run use 8 independently sourced, authorized development heads × 4 expressions × 2 start poses, giving 64 paired sequences. Hold two additional heads out entirely. These are proposed pilot sizes for the camera prior. Keep the deployed character separate. If such assets are unavailable, run only a one-rig overfit check and label it accordingly. Do not start a capture product.
3. Begin with 13 frames at 384×512, batch one, BF16, rank and alpha 8, activation checkpointing and cached VAE/text/image features. Serialize the encoders and training stages. Fail on unexpected allocations, host swapping or missing conditioning. Verify the input is 16 noisy + 16 depth + 16 portrait channels, with portrait time slices after the first exactly zero. Swap only the source and then only the depth. Check that identity and viewpoint respond independently.
4. Establish a frozen-base control, overfit one sequence, then train 100 updates at 0.0001 with a fixed seed and compare to that control. Extend to 500 only if the held-out camera path improves without expression drift. Measure camera-angle error against target, visible landmark reprojection, lip-gap variation at fixed expression, first/last orbit consistency, identity preference and reconstruction quality using exactly the same downstream fitter. A prettier orbit alone cannot qualify the adapter.
5. If successful, try more frames or higher resolution one variable at a time. Neither the 1.3B adapter nor a generic I2V adapter transfers directly to the 14B Control backbone. A larger-machine faithful replication would require the actual paired data and release details above. No remote training or new hardware is assumed.

### E. Prove it works in a call

Drive the selected head on three unheard Voice B lines with no hand timing or reference motion. Test the same PCM with two intents and compare contingent listening to shifted and silent caller inputs. Interrupt mid-vowel and resume without stale articulation or a posture reset. Continue to the [45-second shot and held-out tests](TRIALS.md) including closure F1 ≥0.90. Confirm that gaze and facial changes reflect the conversation, since the webcam demo gets these from its human performer.

Measure warm and cold separately. Keep offline adaptation out of the live process. Use 48 kHz sample time, 1,600 samples per frame and ≤80 ms future PCM. Reuse the [alternating co-load benchmark](COLOAD.md) with actual incremental speech, measuring through completed encoder output. Targets remain 3,000 MiB for the portrait path, 14,080 MiB total desktop, p95 ≤25 ms and p99 ≤33.33 ms through encode under load. Verify browser presentation separately. If rendering fails this budget after a visual pass, profile the cached expression transformer and rasterizer first. A smaller position-conditioned driver distilled from a passing renderer is a subsequent speed experiment, with its own fidelity gate.
