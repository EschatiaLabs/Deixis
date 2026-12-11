import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import score


def test_harness_point_on_unit_scale_hits_its_box():
    # Harness output: {"x": 369, "y": 631} is stored as [0.369, 0.631].
    pred = {"prediction_normalized": [0.369, 0.631], "raw_answer": '{"x": 369, "y": 631}'}
    point = score.pred_point(pred)
    assert point == (369.0, 631.0)
    assert score.hit(point, [439, 480, 513, 530], [1280, 800])


def test_point_on_1000_grid_is_kept():
    assert score.pred_point({"prediction_normalized": [369, 631]}) == (369, 631)
