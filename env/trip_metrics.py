"""Per-vehicle metrics from a SUMO tripinfo file.

The file must be written with --tripinfo-output.write-unfinished and
.write-undeparted, so vehicles still on the road or never let in are counted.
"""

import xml.etree.ElementTree as ET
from typing import Dict


def trip_metrics(path: str) -> Dict[str, float]:
    trips = ET.parse(path).getroot().findall("tripinfo")
    if not trips:
        raise ValueError(f"No vehicles in {path}")

    delays = sorted(float(t.get("timeLoss")) + float(t.get("departDelay")) for t in trips)

    def mean(key: str) -> float:
        return sum(float(t.get(key)) for t in trips) / len(trips)

    return {
        # total delay: time lost on the road plus time queued waiting to get on
        "mean_delay":          mean("timeLoss") + mean("departDelay"),
        # the mean hides a starved movement, so report the tail too
        "p95_delay":           delays[int(0.95 * (len(delays) - 1))],
        "max_delay":           delays[-1],
        "mean_time_loss":      mean("timeLoss"),
        "mean_depart_delay":   mean("departDelay"),
        "mean_stopped_wait":   mean("waitingTime"),
        "vehicles":            float(len(trips)),
        "vehicles_arrived":    float(sum(float(t.get("arrival")) >= 0 for t in trips)),
        "vehicles_never_entered": float(sum(float(t.get("depart")) < 0 for t in trips)),
    }
