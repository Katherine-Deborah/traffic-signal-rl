from baselines.fixed_time import FixedTimeController
from training.evaluate import aggregate_seeds, fixed_time_from_greens


def schedule(controller, steps):
    out = []
    for _ in range(steps):
        out.append(controller.select_action())
        controller.step()
    return out


def test_uneven_splits_give_exact_green_times():
    c = fixed_time_from_greens(main=25, left=15, delta_time=5)
    assert schedule(c, 16) == [0] * 5 + [1] * 3 + [2] * 5 + [3] * 3


def test_equal_split_unchanged():
    c = FixedTimeController(cycle_time=60, delta_time=5, num_phases=4)
    assert schedule(c, 12) == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3


def test_aggregate_seeds_spreads_across_training_seeds():
    runs = [{"controller": "DQN", "mean_delay_mean": m, "mean_delay_std": 99.0} for m in (10.0, 14.0)]
    out = aggregate_seeds("DQN", runs)
    assert out["mean_delay_mean"] == 12.0
    assert out["mean_delay_std"] == 2.0
