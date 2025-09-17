import os
from train_loop import smoke_train


def test_smoke_resume(tmp_path):
    # run initial smoke train to create checkpoint
    ckpt = tmp_path / "smoke.pt"
    ckpt_path = smoke_train(steps=1, save_path=str(ckpt))
    assert os.path.exists(ckpt_path)

    # now resume from that checkpoint (should not raise)
    ckpt2 = tmp_path / "smoke2.pt"
    ckpt_path2 = smoke_train(
        steps=1, resume_path=str(ckpt), save_path=str(ckpt2)
    )
    assert os.path.exists(ckpt_path2)
