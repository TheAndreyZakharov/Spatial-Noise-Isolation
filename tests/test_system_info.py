import json

from spatial_noise_isolation import system_info


def test_system_report_has_runtime_identity_without_repository_access() -> None:
    report = system_info.system_report()
    assert report["python_version"]
    assert report["python_executable"]
    assert report["architecture"]
    assert "git_commit" not in report
    assert "git_dirty" not in report
    json.dumps(report)


def test_system_report_never_uses_subprocess(monkeypatch) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("system report must not query external commands")

    monkeypatch.setattr(system_info, "subprocess", fail_if_called, raising=False)
    report = system_info.system_report()
    assert report["system"]
