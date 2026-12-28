"""Profile, scenes catalog, held-out lines, and asset provenance loader for V3 R0."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Any, Sequence

from v3 import REPO_ROOT, V3_ROOT

DEFAULT_PROFILE_PATH = V3_ROOT / "eval" / "profile.toml"
DEFAULT_SCENES_PATH = REPO_ROOT / "docs" / "v3" / "scenes.json"
DEFAULT_HELD_OUT_PATH = V3_ROOT / "eval" / "held_out_lines.json"
DEFAULT_CHARACTER_MANIFEST_PATH = V3_ROOT / "character" / "manifest.json"


def _reject_nonfinite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {constant}")


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streamed reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class EvalProfile:
    """Validated V3 evaluation profile loaded from eval/profile.toml."""

    path: Path
    sha256: str
    raw: dict[str, Any]

    @property
    def schema_version(self) -> int:
        return int(self.raw["schema_version"])

    @property
    def profile_id(self) -> str:
        return str(self.raw["profile_id"])

    @property
    def status(self) -> str:
        return str(self.raw["status"])

    @property
    def presentation_sample_rate_hz(self) -> int:
        return int(self.raw["clock"]["presentation_sample_rate_hz"])

    @property
    def audio_cadence_samples(self) -> int:
        return int(self.raw["clock"]["audio_cadence_samples"])

    @property
    def video_cadence_samples(self) -> int:
        return int(self.raw["clock"]["video_cadence_samples"])

    @property
    def video_fps(self) -> int:
        return int(self.raw["clock"]["video_fps"])

    @property
    def capture_sample_rate_hz(self) -> int:
        return int(self.raw["clock"]["capture_sample_rate_hz"])

    @property
    def supported_source_rates_hz(self) -> tuple[int, ...]:
        return tuple(int(r) for r in self.raw["clock"]["supported_source_rates_hz"])

    @property
    def startup_pcm_lead_samples(self) -> int:
        ms = int(self.raw["buffers"]["startup_pcm_lead_ms"])
        return (self.presentation_sample_rate_hz * ms) // 1000

    @property
    def irreversible_sender_cap_samples(self) -> int:
        ms = int(self.raw["buffers"]["irreversible_sender_audio_cap_ms"])
        return (self.presentation_sample_rate_hz * ms) // 1000

    @property
    def prepared_cap_samples(self) -> int:
        ms = int(self.raw["buffers"]["prepared_cap_ms"])
        return (self.presentation_sample_rate_hz * ms) // 1000

    @property
    def motion_max_future_samples(self) -> int:
        ms = int(self.raw["clock"]["motion_max_future_ms"])
        return (self.presentation_sample_rate_hz * ms) // 1000

    @property
    def vram_operating_ceiling_mib(self) -> int:
        return int(self.raw["hardware"]["vram_operating_ceiling_mib"])

    @property
    def vram_reserve_mib(self) -> int:
        return int(self.raw["hardware"]["vram_reserve_mib"])


@dataclass(frozen=True)
class ScenesCatalog:
    """Read-only validated catalog from docs/v3/scenes.json."""

    path: Path
    sha256: str
    schema_version: int
    status: str
    scope: str
    units: str
    scenes: tuple[dict[str, Any], ...]

    def by_id(self, scene_id: str) -> dict[str, Any]:
        for scene in self.scenes:
            if scene["id"] == scene_id:
                return scene
        raise KeyError(f"Unknown scene id: {scene_id!r}")

    def by_group(self, group: str) -> list[dict[str, Any]]:
        return [dict(scene) for scene in self.scenes if scene.get("group") == group]


@dataclass(frozen=True)
class HeldOutCatalog:
    """Validated frozen held-out lines catalog from v3/eval/held_out_lines.json."""

    path: Path
    sha256: str
    schema_version: int
    status: str
    split: str
    language: str
    lines: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class AssetRecord:
    """Provenance record for a versioned or optional runtime asset."""

    name: str
    path: str
    owner: str
    required: bool
    status: str  # "present" | "absent" | "missing" | "invalid"
    sha256: str | None
    revisions: dict[str, str | None]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_profile(path: Path = DEFAULT_PROFILE_PATH) -> EvalProfile:
    """Load and validate v3/eval/profile.toml."""
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Eval profile not found: {resolved}")
    raw = tomllib.loads(resolved.read_text(encoding="utf-8"))

    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported profile schema_version: {raw.get('schema_version')!r}")
    if not isinstance(raw.get("profile_id"), str) or not raw["profile_id"].strip():
        raise ValueError("profile_id must be a non-empty string")

    required_sections = ("hardware", "shot", "clock", "buffers", "assets", "targets")
    for section in required_sections:
        if not isinstance(raw.get(section), dict):
            raise ValueError(f"Missing required profile section: [{section}]")

    clock = raw["clock"]
    for key in (
        "presentation_sample_rate_hz",
        "audio_cadence_samples",
        "video_cadence_samples",
        "video_fps",
        "capture_sample_rate_hz",
    ):
        if not _is_exact_int(clock.get(key)) or clock[key] <= 0:
            raise ValueError(f"clock.{key} must be a positive integer")

    if clock["presentation_sample_rate_hz"] != 48000:
        raise ValueError("V3 profile requires presentation_sample_rate_hz == 48000")
    if clock["audio_cadence_samples"] != 480:
        raise ValueError("V3 profile requires audio_cadence_samples == 480 (10 ms at 48 kHz)")
    if clock["video_cadence_samples"] != 1600:
        raise ValueError("V3 profile requires video_cadence_samples == 1600 (30 Hz at 48 kHz)")
    if clock["video_cadence_samples"] * clock["video_fps"] != clock["presentation_sample_rate_hz"]:
        raise ValueError("video_cadence_samples * video_fps must equal presentation_sample_rate_hz")

    rates = clock.get("supported_source_rates_hz")
    if not isinstance(rates, list) or not rates or not all(_is_exact_int(r) and r > 0 for r in rates):
        raise ValueError("clock.supported_source_rates_hz must be a non-empty list of positive ints")

    hw = raw["hardware"]
    for key in ("gpu_vram_observed_mib", "vram_operating_ceiling_mib", "vram_reserve_mib"):
        if not _is_exact_int(hw.get(key)) or hw[key] <= 0:
            raise ValueError(f"hardware.{key} must be a positive integer")
    if hw["vram_operating_ceiling_mib"] + hw["vram_reserve_mib"] != hw["gpu_vram_observed_mib"]:
        raise ValueError(
            "hardware.vram_operating_ceiling_mib + vram_reserve_mib must equal gpu_vram_observed_mib"
        )

    buffers = raw["buffers"]
    b_min = buffers.get("prepared_target_min_ms")
    b_max = buffers.get("prepared_target_max_ms")
    b_cap = buffers.get("prepared_cap_ms")
    if not (_is_exact_int(b_min) and _is_exact_int(b_max) and _is_exact_int(b_cap)):
        raise ValueError("Buffer millisecond thresholds must be exact integers")
    if not (0 < b_min <= b_max <= b_cap):
        raise ValueError("Require 0 < prepared_target_min_ms <= prepared_target_max_ms <= prepared_cap_ms")

    return EvalProfile(path=resolved, sha256=compute_file_sha256(resolved), raw=raw)


def load_scenes(path: Path = DEFAULT_SCENES_PATH) -> ScenesCatalog:
    """Load and validate docs/v3/scenes.json strictly read-only."""
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Scenes catalog not found: {resolved}")
    raw = json.loads(
        resolved.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json,
    )
    if not isinstance(raw, dict):
        raise ValueError("Scenes catalog must be a JSON object")
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported scenes schema_version: {raw.get('schema_version')!r}")
    scenes_raw = raw.get("scenes")
    if not isinstance(scenes_raw, list) or not scenes_raw:
        raise ValueError("Scenes catalog must contain a non-empty 'scenes' list")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(scenes_raw):
        if not isinstance(item, dict):
            raise ValueError(f"Scene entry {idx} must be a JSON object")
        for req_key in ("id", "group", "caller", "expect"):
            if not isinstance(item.get(req_key), str) or not item[req_key].strip():
                raise ValueError(f"Scene entry {idx} missing non-empty string field {req_key!r}")
        scene_id = item["id"]
        if scene_id in seen_ids:
            raise ValueError(f"Duplicate scene id: {scene_id!r}")
        seen_ids.add(scene_id)
        validated.append(dict(item))

    return ScenesCatalog(
        path=resolved,
        sha256=compute_file_sha256(resolved),
        schema_version=int(raw["schema_version"]),
        status=str(raw.get("status", "unknown")),
        scope=str(raw.get("scope", "")),
        units=str(raw.get("units", "ms")),
        scenes=tuple(validated),
    )


def load_held_out_lines(path: Path = DEFAULT_HELD_OUT_PATH) -> HeldOutCatalog:
    """Load and validate frozen held-out lines catalog."""
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Held-out lines catalog not found: {resolved}")
    raw = json.loads(
        resolved.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json,
    )
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("Invalid held_out_lines schema_version")
    if raw.get("split") != "held_out":
        raise ValueError("Held-out lines catalog must declare split == 'held_out'")
    lines_raw = raw.get("lines")
    if not isinstance(lines_raw, list) or not lines_raw:
        raise ValueError("Held-out lines catalog must contain a non-empty 'lines' list")

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(lines_raw):
        if not isinstance(item, dict):
            raise ValueError(f"Held-out line {idx} must be an object")
        for req in ("id", "category", "text"):
            if not isinstance(item.get(req), str) or not item[req].strip():
                raise ValueError(f"Held-out line {idx} missing field {req!r}")
        if item["id"] in seen:
            raise ValueError(f"Duplicate held-out line id: {item['id']!r}")
        seen.add(item["id"])
        validated.append(dict(item))

    return HeldOutCatalog(
        path=resolved,
        sha256=compute_file_sha256(resolved),
        schema_version=int(raw["schema_version"]),
        status=str(raw.get("status", "unknown")),
        split=str(raw["split"]),
        language=str(raw.get("language", "en")),
        lines=tuple(validated),
    )


def _display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _resolve_repo_relative(raw_path: str, repo_root: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return repo_root / candidate


def inspect_character_manifest(
    path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    required: bool = False,
) -> AssetRecord:
    """Inspect R1's character manifest, cleanly allowing it to be absent in R0."""
    display = _display_path(path, repo_root)
    if not path.exists():
        return AssetRecord(
            name="character_manifest",
            path=display,
            owner="r1",
            required=required,
            status="missing" if required else "absent",
            sha256=None,
            revisions={"character_revision": None, "basis_revision": None},
            detail="Character manifest belongs to R1 and is currently absent.",
        )

    try:
        sha256 = compute_file_sha256(path)
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite_json,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return AssetRecord(
            name="character_manifest",
            path=display,
            owner="r1",
            required=required,
            status="invalid",
            sha256=None,
            revisions={"character_revision": None, "basis_revision": None},
            detail=f"Character manifest unreadable or invalid JSON: {exc}",
        )

    if not isinstance(raw, dict):
        return AssetRecord(
            name="character_manifest",
            path=display,
            owner="r1",
            required=required,
            status="invalid",
            sha256=sha256,
            revisions={"character_revision": None, "basis_revision": None},
            detail="Character manifest JSON root must be an object.",
        )

    char_rev = raw.get("character_revision") or raw.get("revision") or raw.get("character_id")
    basis_rev = raw.get("basis_revision") or raw.get("model_basis_revision")
    if basis_rev is None:
        char_pack = raw.get("character_pack")
        if isinstance(char_pack, dict):
            pack_assets = char_pack.get("assets")
            if isinstance(pack_assets, dict):
                cal_pack = pack_assets.get("calibration_pack")
                if isinstance(cal_pack, dict):
                    basis_rev = cal_pack.get("basis_revision")
    char_rev_str = str(char_rev) if isinstance(char_rev, str) and char_rev.strip() else None
    basis_rev_str = str(basis_rev) if isinstance(basis_rev, str) and basis_rev.strip() else None
    char_status = raw.get("character_status")
    revisions: dict[str, str | None] = {
        "character_revision": char_rev_str,
        "basis_revision": basis_rev_str,
    }
    if isinstance(char_status, str) and char_status.strip():
        revisions["character_status"] = char_status.strip()

    return AssetRecord(
        name="character_manifest",
        path=display,
        owner="r1",
        required=required,
        status="present",
        sha256=sha256,
        revisions=revisions,
        detail="Character manifest present and hashed.",
    )


def inspect_assets(
    profile: EvalProfile,
    *,
    repo_root: Path = REPO_ROOT,
    scenes_path: Path | None = None,
    held_out_path: Path | None = None,
    character_manifest_path: Path | None = None,
    require_character_manifest: bool = False,
    extra_required_assets: Sequence[Path] = (),
) -> list[AssetRecord]:
    """Build explicit provenance records for profile, scenes, held-out lines, and optional assets."""
    assets_cfg = profile.raw.get("assets", {})
    eff_scenes = scenes_path or _resolve_repo_relative(
        str(assets_cfg.get("scenes_path", "docs/v3/scenes.json")), repo_root
    )
    eff_held_out = held_out_path or _resolve_repo_relative(
        str(assets_cfg.get("held_out_lines_path", "v3/eval/held_out_lines.json")), repo_root
    )
    eff_char = character_manifest_path or _resolve_repo_relative(
        str(assets_cfg.get("character_manifest_path", "v3/character/manifest.json")), repo_root
    )

    records: list[AssetRecord] = [
        AssetRecord(
            name="eval_profile",
            path=_display_path(profile.path, repo_root),
            owner="r0",
            required=True,
            status="present",
            sha256=profile.sha256,
            revisions={"profile_id": profile.profile_id},
            detail=f"Loaded eval profile ({profile.status}).",
        )
    ]

    # Scenes catalog (read-only)
    if eff_scenes.exists():
        try:
            catalog = load_scenes(eff_scenes)
            records.append(
                AssetRecord(
                    name="scenes_catalog",
                    path=_display_path(eff_scenes, repo_root),
                    owner="docs/v3 (read-only)",
                    required=True,
                    status="present",
                    sha256=catalog.sha256,
                    revisions={"scene_count": str(len(catalog.scenes))},
                    detail=f"Validated {len(catalog.scenes)} scenes read-only.",
                )
            )
        except (ValueError, json.JSONDecodeError, OSError) as exc:
            records.append(
                AssetRecord(
                    name="scenes_catalog",
                    path=_display_path(eff_scenes, repo_root),
                    owner="docs/v3 (read-only)",
                    required=True,
                    status="invalid",
                    sha256=None,
                    revisions={},
                    detail=f"Scenes catalog invalid: {exc}",
                )
            )
    else:
        records.append(
            AssetRecord(
                name="scenes_catalog",
                path=_display_path(eff_scenes, repo_root),
                owner="docs/v3 (read-only)",
                required=True,
                status="missing",
                sha256=None,
                revisions={},
                detail="Required scenes catalog file is missing.",
            )
        )

    # Held-out lines catalog
    if eff_held_out.exists():
        try:
            held_out = load_held_out_lines(eff_held_out)
            records.append(
                AssetRecord(
                    name="held_out_lines",
                    path=_display_path(eff_held_out, repo_root),
                    owner="r0",
                    required=True,
                    status="present",
                    sha256=held_out.sha256,
                    revisions={"line_count": str(len(held_out.lines))},
                    detail=f"Validated {len(held_out.lines)} held-out lines.",
                )
            )
        except (ValueError, json.JSONDecodeError, OSError) as exc:
            records.append(
                AssetRecord(
                    name="held_out_lines",
                    path=_display_path(eff_held_out, repo_root),
                    owner="r0",
                    required=True,
                    status="invalid",
                    sha256=None,
                    revisions={},
                    detail=f"Held-out lines invalid: {exc}",
                )
            )
    else:
        records.append(
            AssetRecord(
                name="held_out_lines",
                path=_display_path(eff_held_out, repo_root),
                owner="r0",
                required=True,
                status="missing",
                sha256=None,
                revisions={},
                detail="Required held-out lines file is missing.",
            )
        )

    # Character manifest (owned by R1; optional by default in R0)
    records.append(
        inspect_character_manifest(
            eff_char,
            repo_root=repo_root,
            required=require_character_manifest,
        )
    )

    # Any explicitly requested extra assets (e.g., voice reference, weights)
    for idx, extra_path in enumerate(extra_required_assets):
        disp = _display_path(extra_path, repo_root)
        if extra_path.exists() and extra_path.is_file():
            records.append(
                AssetRecord(
                    name=f"extra_asset_{idx}",
                    path=disp,
                    owner="external",
                    required=True,
                    status="present",
                    sha256=compute_file_sha256(extra_path),
                    revisions={},
                    detail="Explicitly requested asset present and hashed.",
                )
            )
        else:
            records.append(
                AssetRecord(
                    name=f"extra_asset_{idx}",
                    path=disp,
                    owner="external",
                    required=True,
                    status="missing",
                    sha256=None,
                    revisions={},
                    detail="Explicitly requested asset is missing.",
                )
            )

    return records


def missing_required_assets(records: Sequence[AssetRecord]) -> list[AssetRecord]:
    """Return all required assets that are missing or invalid."""
    return [r for r in records if r.required and r.status in {"missing", "invalid"}]
