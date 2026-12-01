import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.transforms import get_eval_transforms, get_train_transforms, train_aug  # noqa: E402


def _sample():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    m = np.zeros((256, 256), np.uint8)
    m[100:140, 60:120] = 1
    return img, m


def test_eval_shapes_and_normalization():
    img = np.full((256, 256, 3), 255, np.uint8)
    out = get_eval_transforms()(image=img, mask=np.zeros((256, 256), np.uint8))
    x = out["image"]
    assert tuple(x.shape) == (3, 256, 256)
    # (1 - 0.485) / 0.229
    assert abs(float(x[0, 0, 0]) - (1 - 0.485) / 0.229) < 1e-4


def test_train_mask_stays_binary_and_size():
    img, m = _sample()
    t = get_train_transforms()
    for _ in range(20):
        out = t(image=img, mask=m)
        y = np.asarray(out["mask"])
        assert y.shape == (256, 256)
        assert set(np.unique(y).tolist()) <= {0, 1}
        assert tuple(out["image"].shape) == (3, 256, 256)


def test_rotation_bounded_area_preserved():
    img, m = _sample()
    aug = train_aug()
    for _ in range(20):
        y = aug(image=img, mask=m)["mask"]
        # ±15° döndürme alanı ~korur (en yakın komşu örnekleme hatası küçük)
        assert abs(int(y.sum()) - int(m.sum())) / m.sum() < 0.08


def test_flip_applies_to_image_and_mask_together():
    import albumentations as A

    img = np.zeros((256, 256, 3), np.uint8)
    img[:, :10] = 255
    m = np.zeros((256, 256), np.uint8)
    m[:, :10] = 1
    out = A.Compose([A.HorizontalFlip(p=1.0)])(image=img, mask=m)
    assert out["mask"][:, -10:].all() and out["image"][:, -10:].all()
