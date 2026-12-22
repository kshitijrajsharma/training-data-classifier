import math

import numpy as np
import pytest

from conftest import chip_at
from tdc.evaluate import (
    bootstrap,
    f1_threshold,
    fit_calibration,
    out_of_fold,
    p_problem,
    report,
)


def test_f1_threshold_separates_problems_from_fine() -> None:
    y = np.array([1, 1, 0, 0, 0])
    p_fine = np.array([0.01, 0.2, 0.5, 0.7, 0.9])
    assert f1_threshold(y, p_fine) == (0.2, 1.0)


def test_bootstrap_of_a_perfect_score_is_one() -> None:
    blocks = [(0, 0), (0, 0), (1, 1), (2, 2)]
    y = np.array([1, 0, 1, 0])
    score = np.array([0.9, 0.1, 0.8, 0.2])
    ci = bootstrap(blocks, y, score, y)
    assert ci["auroc"] == [1.0, 1.0]
    assert ci["f1"] == [1.0, 1.0]


def row(tile: str, decision: str, p_fine: float, pred: str) -> dict:
    return {**chip_at(tile, "test", decision), "p_fine": str(p_fine), "pred": pred}


def test_report_flags_chips_at_or_below_the_threshold() -> None:
    rows = [
        row("OAM-10-0-19", "incomplete", 0.1, "fine"),
        row("OAM-11-0-19", "fine", 0.3, "stale"),
        row("OAM-100-0-19", "misaligned", 0.3, "misaligned"),
        row("OAM-200-0-19", "fine", 0.9, "fine"),
    ]
    by_threshold = report(rows, 0.1, 5000)["model"]
    by_class = report(rows, None, 5000)["model"]
    assert by_threshold["f1"] == pytest.approx(2 / 3)
    assert by_class["f1"] == pytest.approx(0.5)
    assert report(rows, 0.1, 5000)["n_blocks"] == 3


def test_p_problem_is_one_half_where_the_logit_cancels() -> None:
    assert p_problem(np.array(0.5), -0.7, 0.0) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("p_fine", "a", "b", "expected"),
    [(0.9, -1.0, 0.0, 0.1), (0.5, 0.0, math.log(3), 0.75), (0.2, 1.0, math.log(2), 1 / 3)],
)
def test_p_problem_matches_known_values(p_fine: float, a: float, b: float, expected: float) -> None:
    assert p_problem(np.array(p_fine), a, b) == pytest.approx(expected)


def test_fit_recovers_known_platt_coefficients() -> None:
    rng = np.random.default_rng(0)
    p_fine = rng.uniform(0.001, 0.999, 20000)
    y = (rng.random(20000) < p_problem(p_fine, -0.6, -1.0)).astype(int)
    result = fit_calibration(y, p_fine)
    assert result["a"] == pytest.approx(-0.6, abs=0.05)
    assert result["b"] == pytest.approx(-1.0, abs=0.05)
    assert result["n"] == 20000
    assert result["n_problem"] == y.sum()


def test_out_of_fold_pools_folds_for_the_threshold_and_scores_each_fold(tmp_path) -> None:
    header = "project,tile,decision,p_fine\n"
    (tmp_path / "a.csv").write_text(header + "1,t1,fine,0.9\n1,t2,incomplete,0.1\n")
    (tmp_path / "b.csv").write_text(header + "1,t3,fine,0.2\n1,t4,stale,0.6\n")
    result = out_of_fold([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")])
    assert result["p_fine_threshold"] == 0.6
    assert result["f1"] == pytest.approx(0.8)
    assert result["auroc"] == pytest.approx(0.75)
    assert result["auroc_per_fold"] == [1.0, 0.0]
