import pytest

from env.trip_metrics import trip_metrics


def test_counts_finished_unfinished_and_never_entered(tmp_path):
    path = tmp_path / "trips.xml"
    path.write_text(
        '<tripinfos>'
        '<tripinfo depart="0" arrival="60" departDelay="0" timeLoss="30" waitingTime="20"/>'
        '<tripinfo depart="10" arrival="-1" departDelay="3" timeLoss="50" waitingTime="40"/>'
        '<tripinfo depart="-1" arrival="-1" departDelay="100" timeLoss="0" waitingTime="0"/>'
        '</tripinfos>'
    )
    m = trip_metrics(str(path))
    assert m["vehicles"] == 3
    assert m["vehicles_arrived"] == 1
    assert m["vehicles_never_entered"] == 1
    assert m["mean_delay"] == pytest.approx((30 + 53 + 100) / 3)
    assert m["max_delay"] == pytest.approx(100)
    assert m["p95_delay"] == pytest.approx(53)
    assert m["mean_stopped_wait"] == pytest.approx(20)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "trips.xml"
    path.write_text("<tripinfos/>")
    with pytest.raises(ValueError):
        trip_metrics(str(path))
