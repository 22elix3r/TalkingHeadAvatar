# Making the first V3 character

**Decision, 28 December 2026.** Author one fictional adult as a photographic webcam shot, then judge that identity in motion. Keep image synthesis, segmentation and matting offline. They should occupy no VRAM during a call. Use the same approved still for every renderer comparison.

## Why start with a still

[LivePortrait](https://arxiv.org/abs/2407.03168) separates source appearance, motion and stitching. Its [decoder configuration](https://github.com/KlingAIResearch/LivePortrait/blob/main/src/config/models.yaml) upsamples 256 to 512. Our [renderer](../../v3/portrait/render.py) also shrinks the source crop to 256. A face 360 pixels tall at 720p therefore contributes roughly 180 input pixels vertically. An extremely detailed master helps with masks and the static shot, but cannot guarantee crisp eyelids or consistent teeth after reconstruction. Compare the source to a neutral reconstruction before investing in expressions.

A Blender build would require a new head, skin and eye shading, grooming, mouth interior, rig and a path to render it in the live budget. Defer it for this fixed camera. If two controlled revisions still fail because the face stretches or loses volume, benchmark [LAM](https://arxiv.org/abs/2502.17796) on the same source, pose sweep, crop and background. [FA-LAM](https://arxiv.org/abs/2607.20922) is a research lead for local facial detail. Neither method is qualified on this desktop. A 3D editor becomes useful if a specific geometry or occlusion defect survives that comparison.

## 1. Prepare candidates

Use the [Comfy-Org Qwen-Image 2.1 workflows](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) with native ComfyUI nodes. The text encoder is Qwen3-VL 8B. The existing PE-I2I checkpoint is a prompt enhancer. Skip that optional stage. First try one candidate at 1536×864, batch one. Offload the encoder before diffusion, then offload diffusion before decoding. Record peak host and device memory. Reduce to 1280×720 on memory pressure. Close the generator before testing the renderer. Local image generation is still unmeasured.

Make six exploratory seeds with a fixed wardrobe, lighting and room. Select two finalists, vary only crop or lighting when diagnosing a defect, and retain one approved identity. Save the workflow, seed, prompt, model revisions, original PNG and SHA-256 for each finalist. Never use a reference to a real person.

Suggested first direction, subject to review

> A candid frame from an ordinary high-quality laptop video call. One fictional adult in their early thirties, listening with quiet interest, facing the camera squarely at eye level. Head upright, natural facial asymmetry, visible eyelid margins, soft realistic catchlights, relaxed brows, gently touching lips, subtle skin pores and fine cheek texture. Hair tucked behind the ears, simple muted blue knit crew neck. Both shoulders in frame, head centered with space above the hair. Soft daylight from a broad window just left of camera, gentle fill on the opposite cheek. A warm pale wall and a softly focused shelf well away from the silhouette. Natural white balance and moderate depth of field. No text, glasses, hands, jewelry, beauty retouching, studio glamour lighting or dramatic bokeh.

Inspect the full-resolution still and a 640×360 call preview. Reject mismatched irises, plastic skin, a fixed smile, soft lip edges, occluded eyes, strong cheek shadows, loose hair over the mouth or a collar touching the chin. Match the shot by crop without stretching. Target 360 px face height at 720p, within 320–400 px. Obtain a human decision on one still before setting the manifest approval flag.

## 2. Build one aligned pack

1. Keep the master immutable. Export a 16:9 sRGB PNG. Use a 1280×720 working canvas and a 512×512 unrotated crop entirely inside it. Start near (640, 290). Record measured values for this face.
2. Use [BiRefNet Portrait](https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX) for a rough subject mask. Inspect hair gaps, both ears, neck and shoulder edges. Use the downloaded preprocessor settings. Check output range before applying any sigmoid. Restore the mask to the master dimensions.
3. Build a three-level trimap in GIMP. Start with definite subject inside an eroded mask, definite background outside a dilated mask and unknown pixels between. Try 8 pixels each way at 720p, widening the unknown band at hair. Refine with [ViTMatte](https://arxiv.org/abs/2305.15272) using the [small checkpoint](https://huggingface.co/hustvl/vitmatte-small-composition-1k). Inspect the continuous alpha against black, white and mid-gray. Export a single-channel grayscale matte with white foreground. Preserve translucent hair.
4. Make the empty room plate by removing the subject within an expanded mask using the image edit workflow or GIMP cloning. Keep every original pixel outside the repair region. Check for a ghost silhouette with the head and shoulders displaced. Independently generating the room again invites background drift.
5. Test the [compositor](../../v3/portrait/compose.py) at neutral. It currently treats the original RGB as clean foreground. At fractional alpha the original may already contain the wall. Applying alpha again can create a pale fringe. Compare neutral recomposition with the original in linear light and inspect against contrasting plates. If visible, estimate premultiplied foreground as source minus (1 − alpha) × plate in linear light before warping. Keep the original crop for appearance extraction. Test CPU and GPU parity before adopting the change.
6. Use [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) to propose eye, brow, nose, lip and chin positions. Draw the points over the actual crop, checking screen-left versus subject-left. Manually mark hairline, ears, neck pivot, shoulder and chest anchors. The mesh is a starting estimate. The current loader requires [these fields](../../v3/portrait/contracts.py). Follow the [pack instructions](../../v3/portrait/README.md) and keep private images in the ignored character directory. These preparation steps still need a tool or manual execution.

## 3. Make the decision from motion

- For each finalist, inspect source, neutral reconstruction and recomposed frame side by side. Separate a bad crop from reconstruction blur and matte seams. Use a diagnostic pack for unapproved candidates and keep the human approval gate intact.
- For the approved still, run the [R1 ceiling commands](../../v3/portrait/README.md). Inspect the 25 cells plus /f/ at both yaw extremes. Compare natural blinks, lip contact, rounded vowels, lower lip at teeth, gaze and head-to-neck motion. The default synthetic oral atlas is a diagnostic only.
- Watch the compressed 45 seconds at normal size and speed first, then inspect full resolution. Record timestamps, region, severity and the single variable to change. Reject repeated eye smearing, changing teeth, floating hair, jaw seams, background swim or an apparent frozen torso. Repeat after one targeted revision. Follow the [trial rules](TRIALS.md) before moving to speech-driven motion.

## Local preparation inventory

Model files stay outside Git. The preparatory models are under `v3/.local/r1/portrait-tools/`. The local SHA256SUMS file records the downloaded assets. No custom remote Python modules are required for these three loaders.

| Asset | Pinned source | Review state |
| --- | --- | --- |
| Face Landmarker | [Google float16 v1](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) | MediaPipe initialized |
| BiRefNet Portrait | [ONNX FP32](https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX/tree/dd7167f6a8b54ff7efc29a4c988938d79866464f) | CPU session initialized, 1024² input and output |
| ViTMatte Small | [Safetensors](https://huggingface.co/hustvl/vitmatte-small-composition-1k/tree/6a58ad7646403c1df626fbd746900aec7361ea1d) | Processor and model loaded offline |
| Qwen-Image 2.1 | [Comfy-Org](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/aacf31a6d48e707f352ecba714cee0680da3479b) | Local INT8 diffusion and BF16 VAE hashes matched. INT8 Qwen3-VL encoder download initiated separately. Require SHA-256 `8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f` before use. |
