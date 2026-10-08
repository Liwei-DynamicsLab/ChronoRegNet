"""Regression test for profiling a child that exits before the first sample."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from profile_command import profile


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="profile_command_test_"))
    try:
        output = profile(
            [
                sys.executable,
                "-c",
                "import sys; print('stdout sentinel'); print('stderr sentinel', file=sys.stderr)",
            ],
            workspace / "profile",
            interval_s=0.01,
        )
        record = json.loads((output / "resource_profile.json").read_text(encoding="utf-8"))
        assert record["technical_status"] == "PASS"
        assert record["return_code"] == 0
        assert record["command"][0] == sys.executable
        assert record["requested_command"][0] == sys.executable
        assert set(record["child_logs"]) == {"stdout", "stderr"}
        assert (output / record["child_logs"]["stdout"]["path"]).read_text(encoding="utf-8").strip() == "stdout sentinel"
        assert (output / record["child_logs"]["stderr"]["path"]).read_text(encoding="utf-8").strip() == "stderr sentinel"
        assert "peak_process_tree_gpu_memory_mib" in record
        assert "peak_device_gpu_utilization_percent" in record
        assert record["cpu_ram_status"] in {
            "RECORDED",
            "UNAVAILABLE_process_exited_before_first_sample",
            "UNAVAILABLE_psutil_missing",
        }
        try:
            profile([sys.executable, "-c", "pass"], output, interval_s=0.01)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Profile output must reject overwrite")
        bare_python = profile(["python", "-c", "pass"], workspace / "bare_python", interval_s=0.01)
        bare_record = json.loads(
            (bare_python / "resource_profile.json").read_text(encoding="utf-8")
        )
        assert bare_record["technical_status"] == "PASS"
        assert bare_record["requested_command"][0] == "python"
        assert bare_record["command"][0] == sys.executable
    finally:
        shutil.rmtree(workspace)
    print("Profile command short-child regression test: PASS")


if __name__ == "__main__":
    main()
