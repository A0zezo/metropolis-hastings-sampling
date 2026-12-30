"""Random-walk Metropolis-Hastings, with the diagnostics that decide whether the chain is usable.

The proposal is a Gaussian step around the current point; the step is accepted with probability
min(1, target(new) / target(old)), computed in log space so a target with a small density does not
underflow. A chain that is accepted too often crawls and one that is accepted too rarely stands still, so
the acceptance rate, the autocorrelation and the effective sample size are part of the output rather than
something a caller has to remember to compute.
"""
from __future__ import annotations

import math
import random


def _log_density(log_target, point):
    value = log_target(point)
    if value != value or value == -math.inf:
        return -math.inf
    return float(value)


def metropolis_hastings(log_target, initial, steps: int = 1000, proposal_sd: float = 1.0,
                        burn_in: int = 0, seed: int = 0):
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if proposal_sd <= 0:
        raise ValueError("proposal_sd must be positive")
    if burn_in < 0 or burn_in >= steps:
        raise ValueError("burn_in must be between 0 and steps - 1")
    point = [float(value) for value in initial]
    if not point:
        raise ValueError("initial point must have at least one dimension")
    rng = random.Random(seed)
    current = _log_density(log_target, point)
    if current == -math.inf:
        raise ValueError("the initial point has zero density")
    samples = []
    accepted = 0
    for step in range(steps):
        proposal = [value + rng.gauss(0.0, proposal_sd) for value in point]
        proposed = _log_density(log_target, proposal)
        if proposed == -math.inf:
            log_ratio = -math.inf
        else:
            log_ratio = proposed - current
        if log_ratio >= 0 or math.log(rng.random() or 1e-300) < log_ratio:
            point = proposal
            current = proposed
            accepted += 1
        if step >= burn_in:
            samples.append(list(point))
    return {
        "samples": samples,
        "acceptance_rate": accepted / steps,
        "proposal_sd": proposal_sd,
        "steps": steps,
        "burn_in": burn_in,
    }


def autocorrelation(values, lag: int) -> float:
    if lag < 0:
        raise ValueError("lag must be non-negative")
    data = [float(value) for value in values]
    if not data:
        raise ValueError("no samples")
    if lag >= len(data):
        return 0.0
    mean = sum(data) / len(data)
    variance = sum((value - mean) ** 2 for value in data)
    if variance == 0:
        return 1.0          # a constant chain is perfectly correlated with itself at every lag
    total = sum((data[index] - mean) * (data[index + lag] - mean) for index in range(len(data) - lag))
    return total / variance


def effective_sample_size(values, max_lag: int = 200) -> float:
    """n / (1 + 2 * sum of autocorrelations), stopping at the first non-positive lag."""
    data = [float(value) for value in values]
    if not data:
        raise ValueError("no samples")
    mean = sum(data) / len(data)
    centred = [value - mean for value in data]
    variance = sum(value * value for value in centred)
    if variance == 0:
        return 1.0
    total = 1.0
    for lag in range(1, min(max_lag, len(data) - 1) + 1):
        rho = sum(centred[index] * centred[index + lag] for index in range(len(centred) - lag)) / variance
        if rho <= 0:
            break
        total += 2 * rho
    return len(data) / total
