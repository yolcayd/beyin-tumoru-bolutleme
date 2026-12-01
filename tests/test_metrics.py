import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import metrics as M  # noqa: E402


def square(y, x, s, shape=(64, 64)):
    m = np.zeros(shape, np.uint8)
    m[y : y + s, x : x + s] = 1
    return m


def test_identical_mask():
    a = square(10, 10, 20)
    assert M.dice(a, a) == 1.0
    assert M.iou(a, a) == 1.0
    assert M.precision(a, a) == 1.0
    assert M.recall(a, a) == 1.0
    assert M.hd95(a, a) == 0.0


def test_disjoint_masks():
    a, b = square(0, 0, 10), square(40, 40, 10)
    assert M.dice(a, b) == 0.0
    assert M.iou(a, b) == 0.0
    assert M.precision(a, b) == 0.0
    assert M.recall(a, b) == 0.0


def test_known_overlap():
    a = square(0, 0, 10)  # 100 px
    b = square(0, 5, 10)  # 50 px kesişim
    assert M.dice(a, b) == pytest.approx(2 * 50 / 200)
    assert M.iou(a, b) == pytest.approx(50 / 150)


def test_known_shift_hd95_single_pixel():
    a = np.zeros((32, 32), np.uint8)
    b = np.zeros((32, 32), np.uint8)
    a[10, 10] = 1
    b[13, 14] = 1  # (3,4) kayma -> 5 piksel
    assert M.hd95(a, b) == pytest.approx(5.0)


def test_known_shift_hd95_square_vertical():
    # Tam genişlikte olmayan kare 4 piksel dikey kaydırılınca her yüzey noktasının karşıya uzaklığı <= 4,
    # üst/alt kenar noktaları tam 4 -> HD95 = 4 (yüzey noktalarının %5'inden fazlası 4 uzaklıkta).
    a = square(10, 10, 20)
    b = square(14, 10, 20)
    assert M.hd95(a, b) == pytest.approx(4.0)


def test_hd95_symmetric():
    a = square(10, 10, 20)
    b = square(12, 15, 12)
    assert M.hd95(a, b) == pytest.approx(M.hd95(b, a))


def test_empty_empty():
    z = np.zeros((16, 16), np.uint8)
    assert M.dice(z, z) == 1.0
    assert M.iou(z, z) == 1.0
    assert M.precision(z, z) == 1.0
    assert M.recall(z, z) == 1.0
    assert math.isnan(M.hd95(z, z))


def test_gt_nonempty_pred_empty():
    a, z = square(2, 2, 4, (16, 16)), np.zeros((16, 16), np.uint8)
    assert M.dice(a, z) == 0.0
    assert M.recall(a, z) == 0.0
    assert M.precision(a, z) == 0.0
    assert math.isnan(M.hd95(a, z))


def test_gt_empty_pred_nonempty():
    a, z = square(2, 2, 4, (16, 16)), np.zeros((16, 16), np.uint8)
    assert M.dice(z, a) == 0.0
    assert M.precision(z, a) == 0.0
    assert math.isnan(M.recall(z, a))


def test_accepts_255_masks():
    a = square(5, 5, 10) * 255
    assert M.dice(a, a // 255) == 1.0


def test_torch_batch_dice_matches_numpy():
    torch = pytest.importorskip("torch")
    a, b, z = square(10, 10, 20), square(15, 12, 20), np.zeros((64, 64), np.uint8)
    probs = torch.tensor(np.stack([b, z, z, a])[:, None].astype(np.float32))
    tgts = torch.tensor(np.stack([a, z, a, z])[:, None].astype(np.float32))
    d = M.dice_batch_torch(probs, tgts).numpy()
    expected = [M.dice(a, b), M.dice(z, z), M.dice(a, z), M.dice(z, a)]
    assert np.allclose(d, expected)
