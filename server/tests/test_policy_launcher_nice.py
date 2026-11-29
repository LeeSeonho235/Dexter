"""정책 프로세스 기동 nice(4-1 개선): default_launcher가 기동용 nice(POLICY_START_NICE)로 시작하고 --ready-nice로 POLICY_NICE까지 올리게 한다.
프로세스를 실제로 띄우지 않는다(subprocess.Popen을 가짜로 바꾼다).
"""

from server import auto_config
from server import policy_ipc as ipc


def capture_cmd(monkeypatch, tmp_path) -> list[str]:
    seen: dict = {}

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        return object()

    monkeypatch.setattr(ipc.subprocess, "Popen", fake_popen)
    ipc.default_launcher(str(tmp_path / "policy.sock"), str(tmp_path / "policy.log"))
    return seen["cmd"]


def flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_launcher_starts_at_start_nice_and_raises_to_policy_nice_when_ready(monkeypatch, tmp_path):
    cmd = capture_cmd(monkeypatch, tmp_path)
    assert flag_value(cmd, "--nice") == str(min(auto_config.POLICY_START_NICE, auto_config.POLICY_NICE))
    assert flag_value(cmd, "--ready-nice") == str(auto_config.POLICY_NICE)


def test_start_nice_is_never_higher_than_running_nice(monkeypatch, tmp_path):
    assert auto_config.POLICY_START_NICE <= auto_config.POLICY_NICE
    monkeypatch.setattr(auto_config, "POLICY_START_NICE", 25)  # 실수로 더 크게 적어도 기동 nice가 실행 nice를 넘지 않는다
    cmd = capture_cmd(monkeypatch, tmp_path)
    assert flag_value(cmd, "--nice") == str(auto_config.POLICY_NICE)
