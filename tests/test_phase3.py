from env.traffic_env import TrafficEnv
from training.evaluate import apply_variant, load_config


def test_variant_changes_state_and_checkpoints_without_touching_base():
    base = load_config("configs/config.yaml")
    variant = apply_variant(base, "mixed_lanes")
    assert "per_lane" not in base["state"] and "demand_range" not in base["training"]
    assert variant["state"]["per_lane"] and variant["training"]["demand_range"] == [1.0, 2.4]
    assert variant["training"]["checkpoint_dir"].endswith("mixed_lanes")
    env = TrafficEnv(variant)
    env._num_green_phases = 4
    assert env._compute_state_size() == 4 * 3 * 3 + 4 + 1
