import subprocess
import sys


def test_generate_help_runs():
    result = subprocess.run(
        [sys.executable, "-m", "maxwell_fdtd.generate", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--config" in result.stdout
