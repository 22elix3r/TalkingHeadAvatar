"""Fixed, offline single-GPU subset of the reviewed FlashHead Pro release."""

import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from v3.flex1.contracts import audit_checkpoint_zip_pickle

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".local/flashhead"
PINS = json.loads(Path(__file__).with_suffix(".json").read_text())
VAE = "VAE_Wan/Wan2.1_VAE.pth"


def verify(path, pin):
    if path.stat().st_size != pin["size"]:
        raise ValueError(f"Unexpected file size for {path.name}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != pin["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def check_models():
    for folder, model in PINS["models"].items():
        for name, pin in model["files"].items():
            path = CACHE / folder / name
            if name == VAE:
                audit_checkpoint_zip_pickle(
                    path, expected_sha256=pin["sha256"], expected_size_bytes=pin["size"]
                )
            else:
                verify(path, pin)


def adapt(name, text):
    """Omit unsupported optional imports. Select upstream single-device SDPA fallback."""
    if name.endswith("flash_head_model.py"):
        start = text.index("from xfuser.core.distributed")
        end = text.index("def flash_attention(", start)
        return (
            text[:start]
            + """
FLASH_ATTN_3_AVAILABLE = FLASH_ATTN_2_AVAILABLE = SAGE_ATTN_AVAILABLE = False
USE_FUSED_RMSNORM_ROPE = FUSED_RMSNORM_ROPE_AVAILABLE = False

"""
            + text[end:]
        )
    if name.endswith("flash_head_pipeline.py"):
        text = text.replace("from flash_head.utils.facecrop import process_image", "")
        text = text.replace(
            "image = process_image(cond_image_path)",
            "raise ValueError('Face cropping disabled')",
        )
        text = text.replace("COMPILE_MODEL = True", "COMPILE_MODEL = False").replace(
            "COMPILE_VAE = True", "COMPILE_VAE = False"
        )
        text = text.replace(
            "from_pretrained(model_dir)",
            "from_pretrained(model_dir, local_files_only=True, use_safetensors=True)",
        )
        return text.replace(
            "from_pretrained(wav2vec_dir, local_files_only=True).to",
            "from_pretrained(wav2vec_dir, local_files_only=True, use_safetensors=True).to",
        )
    if name.endswith("/vae.py"):
        return text.replace(
            "torch.load(pretrained_path, map_location=device)",
            "torch.load(pretrained_path, map_location=device, weights_only=True)",
        )
    return text


def pipeline_class():
    """Import only the eight checked files, leaving the upstream checkout untouched."""
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", FLASHHEAD_LOSSY_ACCEL="0"
    )
    if any(k.split(".")[0] == "flash_head" for k in sys.modules):
        raise RuntimeError("Use a fresh process for the pinned FlashHead source")
    with TemporaryDirectory(dir=CACHE) as tmp:
        folder = Path(tmp) / "flash_head"
        for name, pin in PINS["code"].items():
            source = CACHE / "src/flash_head" / name
            verify(source, pin)
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(adapt(name, source.read_text()))
        for sub in [folder, *folder.rglob("*")]:
            if sub.is_dir():
                (sub / "__init__.py").touch(exist_ok=True)
        sys.path.insert(0, tmp)
        try:
            from flash_head.src.pipeline.flash_head_pipeline import FlashHeadPipeline
            from flash_head.wan.modules import WanVAE  # noqa: F401
        finally:
            sys.path.remove(tmp)
    return FlashHeadPipeline
