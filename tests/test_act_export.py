from pathlib import Path
from runpy import run_path


def test_export_selects_the_final_pretrained_model(tmp_path) -> None:
    script = Path(__file__).resolve().parents[1] / "kaggle/act/train_act.py"
    latest_checkpoint = run_path(str(script))["latest_checkpoint"]
    root = tmp_path / "checkpoints"
    for name in ("005000", "030000", "logs"):
        (root / name / "pretrained_model").mkdir(parents=True)
    assert latest_checkpoint(tmp_path).name == "030000"
    (root / "last").symlink_to("030000", target_is_directory=True)
    assert latest_checkpoint(tmp_path).resolve().name == "030000"
