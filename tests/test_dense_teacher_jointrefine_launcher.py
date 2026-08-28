"""Launcher contract for the fixed-rate training-method ablation."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess


def test_dense_teacher_joint_refinement_uses_one_gpu_and_fixed_rate(
    tmp_path: Path,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    launcher = (
        project_root
        / "experiments/llama_qtip/"
        "run_llama3_8b_dense_teacher_jointrefine_gate_local.sh"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\nprintf 'CUDA=%s ARGS=%s\\n' "
        '"$CUDA_VISIBLE_DEVICES" "$*"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    fake_nvidia_smi = fake_bin / "nvidia-smi"
    fake_nvidia_smi.write_text(
        "#!/usr/bin/env bash\nprintf '100000\\n'\n",
        encoding="utf-8",
    )
    fake_nvidia_smi.chmod(0o755)

    nowag_repo = tmp_path / "nowag"
    llama_model = tmp_path / "model"
    token_cache = tmp_path / "tokens.pt"
    nowag_repo.mkdir()
    llama_model.mkdir()
    token_cache.touch()
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "PROJECT_ROOT": str(tmp_path),
            "PYTHON": str(fake_python),
            "NOWAG_REPO": str(nowag_repo),
            "LLAMA_MODEL": str(llama_model),
            "TOKEN_CACHE": str(token_cache),
            "RESULT_ROOT": str(tmp_path / "results"),
            "RUN_ID": "dense-teacher-method-ablation",
            "CUDA_PHYSICAL_DEVICE": "5",
        }
    )

    completed = subprocess.run(
        ["bash", str(launcher)],
        cwd=project_root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    calls = [
        line for line in completed.stdout.splitlines() if line.startswith("CUDA=")
    ]
    assert len(calls) == 2
    assert all(line.startswith("CUDA=5 ") for line in calls)
    arguments = [call.split("ARGS=", 1)[1].split() for call in calls]
    assert all(args[args.index("--scale-group-size") + 1] == "160" for args in arguments)
    assert all("--staged-joint-group-scales" in args for args in arguments)
    assert [args[args.index("--block-polish-steps") + 1] for args in arguments] == [
        "0",
        "1280",
    ]
