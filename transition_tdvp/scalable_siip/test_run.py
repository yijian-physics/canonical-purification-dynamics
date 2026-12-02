import json
import numpy as np
import pytest
from .run import main


@pytest.mark.parametrize("model", ["ring", "pump", "spin"])
def test_guarded_driver_reports_and_persists_a_complete_native_path(
    model, capsys, tmp_path
):
    dst = tmp_path / (model + ".npz")
    assert main([model, "--save-root", str(dst)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["reached"] == 0.002 and report["peak_bound"] <= report["target"]
    assert report["accepted_updates"] >= (1 if model == "ring" else 2)
    with np.load(dst) as root:
        assert root["t"] == report["reached"] and str(root["model"]) == model
        assert root["site_0"].shape[0] == 1


def test_refusal_returns_failure_and_only_saves_an_accepted_root(tmp_path, capsys):
    dst = tmp_path / "last.npz"
    args = [
        "spin",
        "--target",
        "1e-15",
        "--config",
        '{"window":1,"single":false}',
        "--guard",
        '{"blocks":[1],"retries":0}',
        "--save-root",
        str(dst),
    ]
    assert main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert (
        result["status"] == "unmet"
        and result["reached"] == 0
        and result["rejections"] > 0
    )
    with np.load(dst) as data:
        assert data["t"] == 0


def test_bad_options_fail_before_a_run():
    with pytest.raises(SystemExit) as bad:
        main(["ring", "--config", '{"target":0}'])
    assert bad.value.code == 2
