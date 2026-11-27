import numpy as np

from src.metrics import average_decision_cost, bayes_threshold, pr_auc
from src.protocol import PRIMARY_COST_RATIO, PRIMARY_PROB_THRESHOLD, SENSITIVITY_COST_RATIO


def test_bayes_thresholds_are_locked():
    assert bayes_threshold(20) == PRIMARY_PROB_THRESHOLD
    assert abs(bayes_threshold(PRIMARY_COST_RATIO) - 1.0 / 21.0) < 1e-15
    assert abs(bayes_threshold(SENSITIVITY_COST_RATIO) - 1.0 / 11.0) < 1e-15


def test_decision_cost_is_20_for_a_miss_and_1_for_a_false_alarm():
    y = np.array([1, 1, 0, 0])
    flags = np.array([0, 1, 1, 0])
    # one miss (20), one true positive (0), one false alarm (1), one true negative (0) -> 21/4
    assert average_decision_cost(y, flags, cost_ratio=20) == 21.0 / 4.0


def test_pr_auc_none_when_only_one_class():
    assert pr_auc([0, 0, 0], [0.1, 0.2, 0.3]) is None
