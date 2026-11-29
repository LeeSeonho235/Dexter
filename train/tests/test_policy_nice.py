"""policy_server.raise_nice_to: nice를 올리기만 한다. os.nice는 프로세스 전체에 적용되므로 pytest 프로세스가 아니라 자식 프로세스에서 확인한다."""

import subprocess
import sys
from pathlib import Path

POLICY_SERVER = Path(__file__).resolve().parents[1] / "policy_server.py"

SCRIPT = """
import os, sys, importlib.util
spec = importlib.util.spec_from_file_location("policy_server", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
start = os.getpriority(os.PRIO_PROCESS, 0)
os.nice(10 - start) if start < 10 else None
a = mod.raise_nice_to(19)   # 10 -> 19
b = mod.raise_nice_to(5)    # 낮추려 해도 그대로(19)
c = mod.raise_nice_to(19)   # 이미 19
print(a, b, c, os.getpriority(os.PRIO_PROCESS, 0))
"""


def test_raise_nice_only_goes_up():
    out = subprocess.run([sys.executable, "-c", SCRIPT, str(POLICY_SERVER)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["19", "19", "19", "19"]
