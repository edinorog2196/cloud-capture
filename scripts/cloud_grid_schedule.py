"""Schedule existing contiguous QC checkpoints on fewer Slurm workers."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
from uuid import uuid4

if __package__:
    from . import cloud_grid as grid
else:
    import cloud_grid as grid


PLAN = "schedule.json"


def case_count(config):
    """Count the Cartesian combinations of the manifest's four axes."""
    return math.prod(len(config["axes"][axis]) for axis in grid.AXES)


def atomic_json(path, payload):
    """Replace an entire scheduling record atomically on shared storage."""
    draft = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        draft.write_text(json.dumps(payload, sort_keys=True) + "\n")
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def snapshot_costs(previous, current):
    """Estimate seconds per case from closed snapshot ranges of the same grid."""
    if previous is None:
        return [], 0
    payload = (previous / "manifest.json").read_bytes()
    older = json.loads(payload)
    grid.check_timing_source(older, current, previous)
    grid._check_partition(older)
    digest = grid.sha256(payload).hexdigest()
    total = case_count(current)
    costs = []
    for shard in range(older["shards"]):
        low, high = grid._shard_bounds(total, older, shard)
        status = previous / f"shard_{shard:04d}.status.json"
        if not status.is_file():
            continue
        snapshot = json.loads(status.read_text())
        if snapshot["phase"] != "closed":
            continue
        counts = snapshot["counts"]
        runtimes = snapshot["completed_runtime_s"]
        if (
            snapshot["manifest_sha256"] != digest
            or snapshot["first_case"] != low
            or snapshot["case_count"] != high - low
            or len(counts) != 4
            or any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) != high - low
            or len(runtimes) != counts[1]
            or any(not math.isfinite(value) or value < 0 for value in runtimes)
        ):
            raise ValueError(f"Inconsistent closed timing snapshot: {status}")
        if runtimes:
            # Failed rows have no runtime in this snapshot format. Give each
            # unsolved row at least the longest measured runtime in its shard.
            missing = high - low - len(runtimes)
            elapsed = sum(runtimes) + missing * max(runtimes)
            costs.append((low, high, elapsed / (high - low)))
    return costs, digest


def priority(config, costs):
    """Order microshards by overlapping historical ranges, then by case index."""
    total = case_count(config)
    default = statistics.median(item[2] for item in costs) if costs else 1.0
    ranking = []
    for shard in range(config["shards"]):
        low, high = grid._shard_bounds(total, config, shard)
        covered = 0
        predicted = 0.0
        for start, stop, cost in costs:
            overlap = max(0, min(high, stop) - max(low, start))
            covered += overlap
            predicted += overlap * cost
        ranking.append((predicted + (high - low - covered) * default, shard))
    return [shard for _, shard in sorted(ranking, reverse=True)]


def read_plan(directory):
    """Validate the planned shard order against the pinned grid manifest."""
    config, digest = grid._manifest(directory)
    plan = json.loads((directory / PLAN).read_text())
    if (
        plan.get("manifest_sha256") != digest
        or sorted(plan.get("order", [])) != list(range(config["shards"]))
        or ("partition" in config and plan["order"] != config["partition"]["order"])
    ):
        raise ValueError(f"Invalid schedule for {directory}")
    return config, digest, plan


def prepare_plan(directory, previous=None):
    """Reuse the saved plan or rank shards using row timings or closed snapshots."""
    path = directory / PLAN
    if path.exists():
        _, _, plan = read_plan(directory)
        return plan
    config, digest = grid._manifest(directory)
    if "partition" in config:
        partition = config["partition"]
        plan = dict(manifest_sha256=digest, order=partition["order"],
                    timing_ranges=case_count(config), runtime_sha256=partition["runtime_sha256"])
    else:
        costs, previous_digest = snapshot_costs(previous, config)
        plan = dict(manifest_sha256=digest, timing_manifest_sha256=previous_digest or None,
                    timing_ranges=len(costs), order=priority(config, costs))
    atomic_json(path, plan)
    return plan


@contextmanager
def claim(path):
    """Allow one worker per checkpoint, releasing the claim on worker exit."""
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def fingerprint(path):
    """Return file size and nanosecond modification time for a checkpoint if present."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return [info.st_size, info.st_mtime_ns]


def is_done(marker, checkpoint, digest):
    """Require a completion marker for the current manifest and checkpoint."""
    if not marker.is_file():
        return False
    record = json.loads(marker.read_text())
    state = fingerprint(checkpoint)
    return state is not None and record == {"manifest_sha256": digest, "checkpoint": state}


def solve(directory, shard):
    """Keep the same two-pass retry policy as the canonical worker command."""
    result = grid.run_shard(directory, shard, retry_failed=True)
    if result["new_failures"]:
        result = grid.run_shard(directory, shard, retry_failed=True)
    return result


def work(directory, run_id, worker_index=0):
    """Claim and solve open shards, reporting any unresolved rows to Slurm."""
    _, digest, plan = read_plan(directory)
    claims = directory / ".schedule"
    claims.mkdir(exist_ok=True)
    failures = []
    order = plan["order"]
    if 0 < worker_index < len(order):
        # Spread initial lock attempts across the highest-priority wave.
        order.insert(0, order.pop(worker_index))
    for shard in order:
        basename = f"shard_{shard:04d}"
        checkpoint = directory / f"{basename}.h5"
        marker = claims / f"{basename}.done"
        attempt = claims / f"{basename}.failed"
        if is_done(marker, checkpoint, digest):
            continue
        with claim(claims / f"{basename}.lock") as acquired:
            if not acquired or is_done(marker, checkpoint, digest):
                continue
            # Other workers in this same array skip a failed shard. A later
            # array gets a new ID and may resume its committed rows.
            if run_id and attempt.is_file() and attempt.read_text() == run_id:
                continue
            print(f"Claimed {basename}", flush=True)
            result = solve(directory, shard)
            if result["failed"]:
                failures.append(shard)
                if run_id:
                    attempt.write_text(run_id)
                print(result, flush=True)
                continue
            atomic_json(marker, {"manifest_sha256": digest, "checkpoint": fingerprint(checkpoint)})
    if failures:
        raise SystemExit(f"Unresolved failures in shards {failures}")


def main():
    """Create a scheduling plan or execute one Slurm worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    plan = command.add_parser("plan")
    plan.add_argument("directory", type=Path)
    plan.add_argument("--previous", type=Path)
    worker = command.add_parser("worker")
    worker.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        result = prepare_plan(args.directory, args.previous)
        units = "recorded case runtimes" if "runtime_sha256" in result else "closed timing ranges"
        print(f"Planned {len(result['order'])} shards using {result['timing_ranges']} {units}")
    else:
        work(args.directory, os.environ.get("SLURM_ARRAY_JOB_ID"),
             int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))


if __name__ == "__main__":
    main()
