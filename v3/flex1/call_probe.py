"""Offline, fixed-identity FLEX-1 call-size motion and appearance probe."""

import hashlib
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from v3.eval.probe_trace import export_events
from v3.motion.directed import build_take
from v3.portrait.compose import _torch_linear_to_srgb_u8, _torch_srgb_to_linear
from v3.portrait.contracts import SAMPLES_PER_FRAME, load_manifest
from v3.portrait.placement import SubjectPlacement, place_subject
from v3.portrait.render import load_vetted_character_pack

from .contracts import (
    DEFAULT_CHARACTER_MANIFEST_PATH,
    DEFAULT_FLEX1_CHECKPOINT_PATH,
    DEFAULT_FLEX1_LOCAL_ROOT,
    DEFAULT_FLEX1_REPO_DIR,
    FLEX1_CHECKPOINT_SHA256,
    REPO_ROOT,
    safe_load_flex1_state_dict,
)
from .controls import (
    Flex1ControlVector,
    build_calibrated_orbit_camera,
    euler_xyz_to_matrix_np,
    matrix_to_rotation_6d_np,
)
from .experiment import _select_expression_controls, blend_semantic_to_flex1_control
from .model import Flex1Model
from .renderer import GsplatRenderer
from .tracking import MediaPipeLandmarkObserver, align_approved_character_to_flex1

V3 = REPO_ROOT / "v3"
OUT = V3 / "artifacts/gaussian/call_probe"
FIT = DEFAULT_FLEX1_LOCAL_ROOT / "avatar_codes/banana01-gemini-v1_fit200.npy"
TRACK = V3 / "artifacts/performance/voice_b/timeline.npz"
AUDIO = V3 / "artifacts/expressive_b/master.wav"


def anchor_neck(means, rest, camera, base):
    """Blend the lower lateral neck into its rest position in camera space."""

    def transform(points, matrix):
        mat = torch.as_tensor(matrix, dtype=points.dtype, device=points.device)
        return points @ mat[:3, :3].T + mat[:3, 3]

    view = transform(rest, base.world2cam_opencv)
    k = torch.as_tensor(base.intrinsics_px, dtype=view.dtype, device=view.device)
    x, y, _ = (view @ k.T / view[..., 2:]).unbind(-1)
    # Fixed neutral 512 px coordinates. Leave the central jaw mobile at full opening.
    lateral = ((x - 256).abs() / 70).clamp(0, 1).square()
    t = ((y - 445 + 105 * lateral) / 48).clamp(0, 1)
    weight = (t * t * (3 - 2 * t))[..., None]
    return torch.lerp(means, transform(view, camera.cam2world_opencv), weight)


def load_trial(observer):
    for path, expected in (
        (FIT, "f0dc2af0ff7dbc5786af207666c0bb6c556029cd8389b6bcc4c4f2552cad6a51"),
        (TRACK, "d54b88d87fec9a77450b39694915dd74d8f15fcb34eed90fdb4f075615ad5352"),
        (AUDIO, "00d8b28e5d7bcc79a20c4e2cdbd2f1c98a3433e785f9d0ed4db5fc79bc3c8c88"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Probe input mismatch {path.name}")
    state, _ = safe_load_flex1_state_dict(
        DEFAULT_FLEX1_CHECKPOINT_PATH, expected_sha256=FLEX1_CHECKPOINT_SHA256
    )
    model = Flex1Model(
        template_obj_path=DEFAULT_FLEX1_REPO_DIR / "assets/gghead_template.obj",
        use_bfloat16=False,
    )
    model.load_verified_state_dict(state)
    model.eval().cuda()
    code = torch.from_numpy(np.load(FIT, allow_pickle=False)).cuda()
    renderer = GsplatRenderer()
    kw = dict(manifest_path=DEFAULT_CHARACTER_MANIFEST_PATH, repo_root=REPO_ROOT)
    landmarks, _ = observer.detect(
        align_approved_character_to_flex1(**kw).rgb_masked_white_512
    )
    if landmarks is None:
        raise ValueError("Missing reference landmarks")
    portrait = align_approved_character_to_flex1(
        **kw, mediapipe_landmarks_512=landmarks
    )
    bank, _ = _select_expression_controls(
        model=model,
        renderer=renderer,
        avatar_code=code,
        base_camera=portrait.input_camera,
        repo_dir=DEFAULT_FLEX1_REPO_DIR,
        device=torch.device("cuda"),
        observer=observer,
    )

    rest = model.decode_gaussians_from_code(
        code, bank["neutral"].to_tensor(device="cuda")
    ).means
    detail = None

    def add_detail(camera, pack):
        nonlocal detail
        cloud = model.decode_gaussians_from_code(
            code, bank["neutral"].to_tensor(device="cuda")
        )
        detail = fit_detail(renderer, cloud, camera, pack, portrait.crop_box_yx)

    def render(ctrl, camera):
        cloud = model.decode_gaussians_from_code(code, ctrl.to_tensor(device="cuda"))
        if detail is not None:
            cloud = replace(cloud, shs=cloud.shs + detail)
        cloud = replace(
            cloud, means=anchor_neck(cloud.means, rest, camera, portrait.input_camera)
        )
        return renderer.render_frame(cloud, camera)

    return portrait, bank, render, add_detail


@torch.enable_grad()
def fit_detail(renderer, cloud, camera, pack, box):
    """Fit bounded achromatic DC corrections on persistent UV indices. No new geometry."""
    y0, y1, x0, x1 = box
    source = pack.source_portrait_720p[:y1, x0:x1]
    ref = (
        np.pad(source, ((-y0, 0), (0, 0), (0, 0)), mode="edge").astype(np.float32) / 255
    )
    neutral = renderer.render_frame(cloud, camera)
    orig = (
        cv2.resize(
            neutral.rgb_white_bg_u8, ref.shape[:2], interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        / 255
    )
    # Keep broad shading and mobile features from the expression decoder.
    diff = (ref - orig).mean(-1)
    high = diff - cv2.GaussianBlur(diff, (0, 0), 2.0)
    roi = cv2.resize(neutral.alpha_f32, ref.shape[:2]) > 0.99
    mask = cv2.erode(roi.astype(np.float32), np.ones((17, 17), np.uint8))
    for center, axes in [
        ((318, 428), (112, 64)),
        ((249, 293), (58, 34)),
        ((385, 293), (58, 34)),
    ]:
        cv2.ellipse(mask, center, axes, 0, 0, 360, 0, -1)
    mask[474:] = 0
    mask = cv2.GaussianBlur(mask, (0, 0), 6)
    correction = np.clip(1.7 * high, -0.068, 0.068) * mask
    target = torch.as_tensor(orig.mean(-1) + correction, device="cuda")
    dc = torch.zeros_like(cloud.shs[..., :1], requires_grad=True)
    opt = torch.optim.Adam([dc], lr=0.028)
    for _ in range(75):
        opt.zero_grad(set_to_none=True)
        rgb, _ = renderer.render_torch(
            replace(cloud, shs=cloud.shs + dc), camera, bg_color=(1.0, 1.0, 1.0)
        )
        intensity = torch.nn.functional.avg_pool2d(rgb.mean(-1)[None], 2)[0]
        loss = (intensity - target).square().sum() + 0.003 * dc.square().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            dc.clamp_(-0.24, 0.24)
    return dc.detach()


def features(points):
    """Brow height relative to canthi, lid opening, mouth width, gap and vertical position."""
    x, y = points.T
    return np.array(
        [
            y[33] - y[70],
            y[133] - y[107],
            y[362] - y[336],
            y[263] - y[300],
            y[145] - y[159],
            y[374] - y[386],
            x[291] - x[61],
            y[14] - y[13],
            y[61] - y[2],
            y[291] - y[2],
            y[13] - y[2],
            y[14] - y[2],
        ]
    )


def solve_brows(response):
    # Ridge inverse avoids amplifying tiny and noisy singular directions.
    goal = np.array([7, 10, 10, 7, 2, 2, 0, 0, 0, 0, 0, 0])
    return response.T @ np.linalg.solve(
        response @ response.T + np.eye(len(goal)) * 2, goal
    )


def calibrate(observer, render, camera):
    neutral = Flex1ControlVector.canonical_neutral()

    def measure(delta):
        rgb = render(replace(neutral, exp=delta), camera).rgb_white_bg_u8
        points, _ = observer.detect(rgb)
        if points is None:
            raise ValueError("Missing calibration landmarks")
        return features(points)

    # Central differences on this exact decoder, camera and fitted head.
    jac = np.stack(
        [
            (measure(axis) - measure(-axis)) / 2
            for axis in np.eye(100, dtype=np.float32)
        ],
        axis=1,
    )
    brow = solve_brows(jac).astype(np.float32)
    (OUT / "calibration.json").write_text(
        json.dumps(
            dict(
                brow_norm=float(np.linalg.norm(brow)),
                response=(measure(brow) - measure(neutral.exp)).tolist(),
            )
        )
    )
    return brow


def direct(c, bank, brow, pose):
    yaw, pitch, _ = pose
    base = blend_semantic_to_flex1_control(c, bank)
    blink = np.array([c["blink_l"], c["blink_r"]], dtype=np.float32)
    # A smile also closes the eyes in this bank. Decouple lids to avoid double closure.
    squint = np.array([1.34, 1.12], dtype=np.float32) * c["squint"]
    lids = np.clip(1 - (1 - blink) * (1 - squint), 0, 1)
    lift = 1.38 * c["brow_raise"] - 1.55 * c["brow_furrow"]
    eye_pitch, eye_yaw = np.radians(
        [25 * c["gaze_y"] - 0.8 * pitch, 32 * c["gaze_x"] - 0.85 * yaw]
    )
    eyes = matrix_to_rotation_6d_np(euler_xyz_to_matrix_np(eye_pitch, eye_yaw, 0))
    return replace(
        base,
        exp=base.exp + brow * lift,
        eyelids=lids,
        left_eye_6d=eyes,
        right_eye_6d=eyes,
    )


def resize_camera(camera, size):
    k = camera.intrinsics_px.copy()
    k[:2] *= size / camera.width
    return replace(camera, intrinsics_px=k, width=size, height=size)


class Shot:
    """Fixed reference crop. The full moving head comes from 3D rasterization."""

    def __init__(self, pack, box):
        def lin(rgb):
            return _torch_srgb_to_linear(
                torch.as_tensor(rgb, device="cuda").permute(2, 0, 1)[None].float()
                / 255.0
            )

        self.src = lin(pack.source_portrait_720p)
        self.plate = lin(pack.clean_backdrop_720p)
        self.matte = torch.as_tensor(pack.subject_matte_720p, device="cuda")[None, None]
        self.src = torch.lerp(self.plate, self.src, self.matte)
        self.y, self.x = torch.meshgrid(
            torch.arange(720, device="cuda", dtype=torch.float32),
            torch.arange(1280, device="cuda", dtype=torch.float32),
            indexing="ij",
        )
        y0, y1, x0, x1 = box
        if not (y0 <= 0 < y1 <= 720 and 0 <= x0 < x1 <= 1280 and x1 - x0 == y1 - y0):
            raise ValueError("Unexpected framing")
        self.box = box
        # Transition to the original collar outside the jaw, then across the lower neck.
        edge = (((self.x - (x0 + x1) / 2).abs() - 46) / 37).clamp(0, 1)
        w = ((self.y - 530 + edge * 78) / (56 - edge * 31)).clamp(0, 1)
        self.mix = w * w * (3 - 2 * w)

    def compose(self, rgba, place):
        y0, y1, x0, x1 = self.box
        t = torch.as_tensor(rgba, device="cuda").permute(2, 0, 1)[None].float() / 255
        a = t[:, 3:] ** 1.5
        layer = torch.cat((_torch_srgb_to_linear(t[:, :3]) * a, a), 1)
        layer = torch.nn.functional.avg_pool2d(layer, 2)
        layer = torch.nn.functional.pad(
            layer[:, :, -y0:, :], (x0, 1280 - x1, 0, 720 - y1)
        )
        alpha = torch.lerp(layer[:, 3:], self.matte, self.mix)
        shot = torch.lerp(
            layer[:, :3] + (1 - layer[:, 3:]) * self.plate, self.src, self.mix
        )
        moved, _ = place_subject(
            shot,
            self.plate,
            alpha,
            SubjectPlacement(*map(float, place)),
            (self.x, self.y),
            (640, 284),
        )
        rgb = (
            _torch_linear_to_srgb_u8(moved)[0]
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        cv2.putText(
            rgb,
            "AI Character (Local Research Demo)",
            (23, 689),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (36, 36, 36),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            rgb,
            "AI Character (Local Research Demo)",
            (23, 689),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return rgb


def write_take(out, pack, frames, count):
    out.mkdir(exist_ok=True, parents=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
        "-pix_fmt",
        "rgb24",
        "-r",
        "30",
        "-i",
        "-",
        "-i",
        str(AUDIO),
        "-t",
        str(count / 30),
        "-vf",
        "scale=out_color_matrix=bt709",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-b:a",
        "192k",
        "-movie_timescale",
        "48000",
        "-movflags",
        "+faststart",
        str(out / "take.mp4"),
    ]
    trace = out / "trace.jsonl"
    run = f"flex1-{time.time_ns()}"
    basis = "flex1-call-" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    with (
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
        trace.open("w") as events,
    ):
        for i in range(count):
            start = time.monotonic_ns()
            frame = next(frames)
            end = time.monotonic_ns()
            encoder.stdin.write(frame.tobytes())
            first = i * SAMPLES_PER_FRAME
            events.write(
                json.dumps(
                    dict(
                        run=run,
                        session="r1-flex1",
                        turn=0,
                        epoch=0,
                        seq=i,
                        event="frame_composed",
                        clock_id="master_48khz_monotonic",
                        monotonic_ns=end,
                        frame_id=i,
                        source_sample_start=first,
                        source_sample_end=first + SAMPLES_PER_FRAME,
                        media_pts=first,
                        rate_hz=48000,
                        service_ns=end - start,
                        outcome="ok",
                        synthetic_or_measured="measured",
                        evidence_class=pack.evidence_class,
                        character_revision=pack.character_revision,
                        basis_revision=basis,
                        details=dict(offline=True, mode=out.name),
                    )
                )
                + "\n"
            )
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Encoder failed")
    export_events(trace)


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    pack = load_vetted_character_pack(
        load_manifest(DEFAULT_CHARACTER_MANIFEST_PATH), REPO_ROOT
    )
    with MediaPipeLandmarkObserver() as observer:
        portrait, bank, render, add_detail = load_trial(observer)
        brow = calibrate(observer, render, portrait.input_camera)
    shot = Shot(pack, portrait.crop_box_yx)
    states = build_take(expressive=True)
    with np.load(TRACK, allow_pickle=False) as track:
        poses, places = track["pose"], track["placement"]
    if poses.shape != (len(states), 3) or places.shape != (len(states), 4):
        raise ValueError("Timeline mismatch")
    _, _, x0, x1 = portrait.crop_box_yx
    base = resize_camera(portrait.input_camera, 2 * (x1 - x0))

    def frames(enhanced):
        for st, pose, place in zip(states, poses, places, strict=True):
            if enhanced:
                ctrl = direct(st.controls, bank, brow, pose)
            else:
                ctrl = blend_semantic_to_flex1_control(st.controls, bank)
                pose = (st.yaw_deg, st.pitch_deg, st.roll_deg)
                place = (0, 0, 1, 0)
            cam = build_calibrated_orbit_camera(
                yaw_deg=pose[0], pitch_deg=pose[1], roll_deg=pose[2], base_camera=base
            )
            yield shot.compose(render(ctrl, cam).rgba_straight_u8, place)

    (OUT / "run.json").write_text(
        json.dumps(
            dict(
                character=pack.character_revision,
                checkpoint_sha256=FLEX1_CHECKPOINT_SHA256,
                offline=True,
                inputs={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (TRACK, AUDIO, FIT)
                },
                motion="Directed voice B, with pose and placement from the private Nora comparison in directed/detail",
                resolution=[1280, 720],
                raster_size=base.width,
                fps=30,
                frames=len(states),
                rate_hz=48000,
                gpu=torch.cuda.get_device_name(),
                torch_version=str(torch.__version__),
                cuda=torch.version.cuda,
                service_boundary="control through composed CPU RGB, excludes encoder and speech",
            ),
            indent=2,
        )
    )
    for mode in ["baseline", "directed", "detail"]:
        if mode == "detail":
            add_detail(base, pack)
        print(mode)
        write_take(OUT / mode, pack, frames(mode != "baseline"), len(states))


if __name__ == "__main__":
    main()
