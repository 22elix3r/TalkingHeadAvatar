"""Real-symlink regression tests for v3.live_voice interpreter path preservation.

Verifies that default, relative, absolute, and custom interpreter symlinks are preserved
all the way into the spawned worker subprocess (keeping PEP 405 `pyvenv.cfg` activation
intact) while keeping artifact verification, executable checks, and CPU-safe imports.
Runs strictly on CPU with zero model downloads, zero GPU, and zero model weights.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import site
import stat
import subprocess
import sys

import pytest

from v3 import REPO_ROOT
from v3.live_voice import (
    DEFAULT_R2_PYTHON,
    Voice,
    VoicePromptConfig,
    VoiceStartupError,
)
from v3.live_voice.config import REQUIRED_DOTS_MODEL_FILES, resolve_interpreter_path


def _base_python_binary() -> Path:
    """Return the resolved base Python executable (the symlink target a venv uses)."""
    return Path(sys.executable).resolve()


def _create_symlink_venv(
    venv_dir: Path,
    *,
    binary_name: str = "python",
    chained_alias: str | None = None,
) -> Path:
    """Create a minimal PEP 405 venv whose interpreter is a real symlink to base Python.

    Writes a venv-only `.pth` file adding `REPO_ROOT` (plus active runner/user site-packages)
    so `v3.live_voice.worker` is importable ONLY when Python actually activates this venv via
    the preserved symlink path.
    """
    base_py = _base_python_binary()
    bin_dir = venv_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    pyvenv_cfg = venv_dir / "pyvenv.cfg"
    pyvenv_cfg.write_text(
        f"home = {base_py.parent}\ninclude-system-site-packages = true\n",
        encoding="utf-8",
    )

    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_packages = venv_dir / "lib" / py_ver / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)

    pth_entries = [str(REPO_ROOT)]
    if sys.prefix != sys.base_prefix:
        for sp in site.getsitepackages():
            if sp not in pth_entries:
                pth_entries.append(sp)
    user_site = site.getusersitepackages()
    if user_site and Path(user_site).is_dir() and user_site not in pth_entries:
        pth_entries.append(user_site)
    (site_packages / "v3_symlink_test_paths.pth").write_text(
        "\n".join(pth_entries) + "\n",
        encoding="utf-8",
    )

    py_link = bin_dir / binary_name
    py_link.symlink_to(base_py)
    if chained_alias is None:
        return py_link

    alias_link = bin_dir / chained_alias
    alias_link.symlink_to(binary_name)
    return alias_link


def test_default_voice_preserves_default_r2_python_symlink_and_cpu_safe_imports() -> None:
    """Default Voice() anchors DEFAULT_R2_PYTHON without resolving symlinks or loading heavy libs."""
    code = (
        "from pathlib import Path; "
        "import sys; "
        "from v3 import REPO_ROOT; "
        "from v3.live_voice import DEFAULT_R2_PYTHON, Voice; "
        "loaded = [m for m in ('torch', 'scipy', 'numpy', 'dots_tts') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'; "
        "v = Voice(); "
        "expected = (REPO_ROOT / DEFAULT_R2_PYTHON).absolute(); "
        "assert v.python_executable == expected, f'{v.python_executable!r} != {expected!r}'; "
        "assert v.python_executable != Path(sys.executable).resolve()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_resolve_interpreter_path_preserves_symlinks_across_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    default_py = _create_symlink_venv(repo / "v3/.local/r2/.venv")
    custom_py = _create_symlink_venv(tmp_path / "custom_env", binary_name="r2-python")

    # Default relative path
    got_default = resolve_interpreter_path(DEFAULT_R2_PYTHON, repo_root=repo)
    assert got_default == default_py
    assert got_default.is_symlink()
    assert got_default != got_default.resolve()

    # Relative path with ./ and ..
    got_dot = resolve_interpreter_path("./v3/.local/r2/.venv/bin/python", repo_root=repo)
    assert got_dot == default_py
    assert got_dot.is_symlink()

    got_dotdot = resolve_interpreter_path("../custom_env/bin/r2-python", repo_root=repo)
    assert got_dotdot.is_symlink()
    assert got_dotdot != got_dotdot.resolve()
    assert got_dotdot.resolve() == _base_python_binary()

    # Absolute path and tilde path
    got_abs = resolve_interpreter_path(custom_py, repo_root=repo)
    assert got_abs == custom_py
    assert got_abs.is_symlink()

    monkeypatch.setenv("HOME", str(tmp_path))
    got_tilde = resolve_interpreter_path("~/custom_env/bin/r2-python", repo_root=repo)
    assert got_tilde == custom_py
    assert got_tilde.is_symlink()


def test_default_r2_python_symlink_subprocess_activates_venv_without_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default python_executable=None preserves v3/.local/r2/.venv/bin/python in the worker."""
    tmp_repo = tmp_path / "fake_repo"
    tmp_repo.mkdir()
    venv_dir = tmp_repo / "v3/.local/r2/.venv"
    venv_py = _create_symlink_venv(venv_dir)

    # Clear PYTHONPATH and run from an unrelated cwd so v3.live_voice.worker can ONLY be
    # imported if Python activated `venv_dir` via the preserved symlink path.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    # Negative control: invoking the resolved base interpreter directly loses the venv
    # (reproducing the original ModuleNotFoundError failure when symlinks are dereferenced).
    resolved_voice = Voice(
        backend="synthetic_fixture",
        repo_root=tmp_repo,
        python_executable=venv_py.resolve(),
        warmup_enabled=False,
        startup_timeout_s=15.0,
    )
    try:
        with pytest.raises(VoiceStartupError, match="No module named"):
            resolved_voice.start()
    finally:
        resolved_voice.close()

    voice = Voice(
        backend="synthetic_fixture",
        repo_root=tmp_repo,
        warmup_enabled=False,
        startup_timeout_s=15.0,
    )
    try:
        assert voice.python_executable == venv_py
        assert voice.python_executable is not None
        assert voice.python_executable.is_symlink()
        assert voice.python_executable != voice.python_executable.resolve()

        voice.start()
        assert voice.worker_info["python_executable"] == str(venv_py)
        assert voice.worker_info["sys_prefix"] == str(venv_dir)

        pcm = b"".join(voice.stream(text="Yes.", epoch=1))
        assert len(pcm) > 0
        assert len(pcm) % 2 == 0
    finally:
        voice.close()


@pytest.mark.parametrize("case", ["rel_str", "rel_dot_path", "rel_parent_str"])
def test_relative_interpreter_symlinks_preserve_venv_in_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    tmp_repo = tmp_path / "repo"
    tmp_repo.mkdir()

    if case == "rel_str":
        venv_dir = tmp_repo / "custom_r2_venv"
        expected_py = _create_symlink_venv(venv_dir)
        py_arg: str | Path = "custom_r2_venv/bin/python"
    elif case == "rel_dot_path":
        venv_dir = tmp_repo / "custom_r2_venv"
        expected_py = _create_symlink_venv(venv_dir)
        py_arg = Path("./custom_r2_venv/bin/python")
    else:
        venv_dir = tmp_path / "sibling_r2_venv"
        expected_py = _create_symlink_venv(venv_dir)
        py_arg = "../sibling_r2_venv/bin/python"

    monkeypatch.delenv("PYTHONPATH", raising=False)
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    voice = Voice(
        backend="synthetic_fixture",
        repo_root=tmp_repo,
        python_executable=py_arg,
        warmup_enabled=False,
        startup_timeout_s=15.0,
    )
    try:
        assert voice.python_executable is not None
        assert voice.python_executable.is_symlink()
        assert voice.python_executable != voice.python_executable.resolve()

        voice.start()
        assert voice.worker_info["python_executable"] == str(expected_py)
        assert voice.worker_info["sys_prefix"] == str(venv_dir)

        pcm = b"".join(voice.stream(text="Hello.", epoch=1))
        assert len(pcm) > 0
        assert len(pcm) % 2 == 0
    finally:
        voice.close()


@pytest.mark.parametrize("case", ["abs_path", "abs_str", "tilde_str", "symlinked_parent_dir"])
def test_absolute_and_custom_dir_interpreter_symlinks_in_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    tmp_repo = tmp_path / "repo"
    tmp_repo.mkdir()
    monkeypatch.delenv("PYTHONPATH", raising=False)

    if case == "symlinked_parent_dir":
        real_venv = tmp_path / "real_venv"
        _create_symlink_venv(real_venv)
        link_venv = tmp_path / "linked_venv"
        link_venv.symlink_to(real_venv)
        expected_py = link_venv / "bin/python"
        expected_prefix = link_venv
        py_arg: str | Path = expected_py
    elif case == "tilde_str":
        fake_home = tmp_path / "home"
        venv_dir = fake_home / "venvs/r2"
        expected_py = _create_symlink_venv(venv_dir)
        expected_prefix = venv_dir
        monkeypatch.setenv("HOME", str(fake_home))
        py_arg = "~/venvs/r2/bin/python"
    else:
        venv_dir = tmp_path / "abs_venv"
        expected_py = _create_symlink_venv(venv_dir)
        expected_prefix = venv_dir
        py_arg = expected_py if case == "abs_path" else str(expected_py)

    voice = Voice(
        backend="synthetic_fixture",
        repo_root=tmp_repo,
        python_executable=py_arg,
        warmup_enabled=False,
        startup_timeout_s=15.0,
    )
    try:
        assert voice.python_executable == expected_py
        assert voice.python_executable is not None
        assert voice.python_executable.is_symlink()
        assert voice.python_executable != voice.python_executable.resolve()

        voice.start()
        assert voice.worker_info["python_executable"] == str(expected_py)
        assert voice.worker_info["sys_prefix"] == str(expected_prefix)

        pcm = b"".join(voice.stream(text="Ready.", epoch=1))
        assert len(pcm) > 0
        assert len(pcm) % 2 == 0
    finally:
        voice.close()


def test_custom_chained_symlink_and_wrapper_argv0_in_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_repo = tmp_path / "repo"
    tmp_repo.mkdir()
    monkeypatch.delenv("PYTHONPATH", raising=False)

    # 1. Chained relative symlink: custom_venv/bin/r2-py3 -> python -> /usr/bin/python3.X
    venv_dir = tmp_path / "chained_venv"
    chained_py = _create_symlink_venv(
        venv_dir, binary_name="python", chained_alias="r2-py3"
    )
    assert chained_py.is_symlink()
    assert os.readlink(chained_py) == "python"

    v_chain = Voice(
        backend="synthetic_fixture",
        repo_root=tmp_repo,
        python_executable=chained_py,
        warmup_enabled=False,
        startup_timeout_s=15.0,
    )
    try:
        assert v_chain.python_executable == chained_py
        v_chain.start()
        assert v_chain.worker_info["python_executable"] == str(chained_py)
        assert v_chain.worker_info["sys_prefix"] == str(venv_dir)
    finally:
        v_chain.close()

    # 2. Custom executable wrapper behind a symlink: verify OS execve receives symlink as argv[0]
    argv0_file = tmp_path / "recorded_argv0.txt"
    real_wrapper = tmp_path / "real_wrapper.sh"
    real_wrapper.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$0\" > \"{argv0_file}\"\nexec \"{chained_py}\" \"$@\"\n",
        encoding="utf-8",
    )
    real_wrapper.chmod(real_wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    wrapper_link = tmp_path / "custom_bin" / "my-r2-launcher"
    wrapper_link.parent.mkdir(parents=True)
    wrapper_link.symlink_to(real_wrapper)

    v_wrap = Voice(
        backend="synthetic_fixture",
        repo_root=tmp_repo,
        python_executable=wrapper_link,
        warmup_enabled=False,
        startup_timeout_s=15.0,
    )
    try:
        assert v_wrap.python_executable == wrapper_link
        v_wrap.start()
        assert argv0_file.read_text(encoding="utf-8").strip() == str(wrapper_link)
        assert v_wrap.worker_info["python_executable"] == str(chained_py)
        assert v_wrap.worker_info["sys_prefix"] == str(venv_dir)

        pcm = b"".join(v_wrap.stream(text="Okay.", epoch=1))
        assert len(pcm) > 0
        assert len(pcm) % 2 == 0
    finally:
        v_wrap.close()


def test_dots_mode_default_symlink_preserves_venv_and_artifact_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real backend='dots' launches via default symlink venv and still fails closed on bad artifacts."""
    tmp_repo = tmp_path / "dots_repo"
    tmp_repo.mkdir()
    venv_dir = tmp_repo / "v3/.local/r2/.venv"
    venv_py = _create_symlink_venv(venv_dir)

    wav = tmp_path / "prompt.wav"
    wav.write_bytes(b"RIFF0000WAVEfmt " + (b"\x00" * 64))
    wav_sha = hashlib.sha256(wav.read_bytes()).hexdigest()

    fake_model = tmp_path / "fake_model"
    fake_model.mkdir()
    for fname in REQUIRED_DOTS_MODEL_FILES:
        (fake_model / fname).write_bytes(b"{}")

    fake_src = tmp_path / "fake_src"
    (fake_src / "dots_tts").mkdir(parents=True)
    (fake_src / "dots_tts" / "__init__.py").write_text(
        "raise AssertionError('unverified dots_tts must never import')\n",
        encoding="utf-8",
    )

    # Clear PYTHONPATH so reaching UnsafeArtifactError proves the default symlink venv was active
    # (otherwise the worker fails with ModuleNotFoundError before artifact checks even run).
    monkeypatch.delenv("PYTHONPATH", raising=False)

    voice = Voice(
        backend="dots",
        repo_root=tmp_repo,
        dots_model_dir=fake_model,
        dots_src_dir=fake_src,
        voice_prompt=VoicePromptConfig.authorized_custom(
            audio_path=wav,
            transcript="Exact line.",
            provenance="synthetic_test_prompt",
            expected_sha256=wav_sha,
        ),
        startup_timeout_s=15.0,
    )
    try:
        assert voice.python_executable == venv_py
        assert voice.python_executable is not None
        assert voice.python_executable.is_symlink()
        with pytest.raises(VoiceStartupError, match="UnsafeArtifactError|verification failed"):
            voice.start()
        assert not voice.is_started
        assert voice.worker_pid is None
    finally:
        voice.close()


def test_executable_checks_reject_broken_loop_nonexec_and_dir_symlinks(tmp_path: Path) -> None:
    # 1. Broken symlink
    broken = tmp_path / "broken_python"
    broken.symlink_to(tmp_path / "does_not_exist")

    # 2. Symlink loop
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    # 3. Symlink to non-executable regular file
    non_exec_target = tmp_path / "non_exec_file"
    non_exec_target.write_text("#!/bin/sh\n", encoding="utf-8")
    non_exec_target.chmod(0o644)
    non_exec_link = tmp_path / "non_exec_link"
    non_exec_link.symlink_to(non_exec_target)

    # 4. Symlink to directory
    some_dir = tmp_path / "a_dir"
    some_dir.mkdir()
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(some_dir)

    for bad_path in (broken, loop_a, non_exec_link, dir_link, non_exec_target):
        voice = Voice(
            backend="synthetic_fixture",
            repo_root=tmp_path,
            python_executable=bad_path,
        )
        try:
            assert voice.python_executable == bad_path
            with pytest.raises(
                VoiceStartupError, match="R2 Python interpreter not found or not executable"
            ):
                voice.start()
        finally:
            voice.close()
