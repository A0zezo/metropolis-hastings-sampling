import math
import statistics

import pytest

from mcmc import autocorrelation, effective_sample_size, metropolis_hastings


def gaussian_1d(point, mean=3.0, sd=1.5):
    value = point[0]
    return -0.5 * ((value - mean) / sd) ** 2 - math.log(sd)


def test_recovers_a_gaussian():
    result = metropolis_hastings(gaussian_1d, [0.0], steps=20000, proposal_sd=1.0, burn_in=1000, seed=0)
    samples = [sample[0] for sample in result["samples"]]
    assert statistics.mean(samples) == pytest.approx(3.0, abs=0.15)
    assert statistics.pstdev(samples) == pytest.approx(1.5, abs=0.15)


def test_acceptance_rate_is_sane():
    result = metropolis_hastings(gaussian_1d, [0.0], steps=5000, proposal_sd=1.0, seed=1)
    assert 0.1 < result["acceptance_rate"] < 0.95
    tiny = metropolis_hastings(gaussian_1d, [0.0], steps=2000, proposal_sd=0.001, seed=1)
    assert tiny["acceptance_rate"] > result["acceptance_rate"]


def test_burn_in_is_dropped():
    result = metropolis_hastings(gaussian_1d, [0.0], steps=1000, proposal_sd=1.0, burn_in=400, seed=2)
    assert len(result["samples"]) == 600


def test_autocorrelation_and_ess():
    rng = __import__("random").Random(0)
    independent = [rng.gauss(0, 1) for _ in range(2000)]
    assert abs(autocorrelation(independent, 1)) < 0.1
    assert effective_sample_size(independent) > 1000
    assert autocorrelation([1.0, 1.0, 1.0], 1) == pytest.approx(1.0)
    chain = metropolis_hastings(gaussian_1d, [0.0], steps=4000, proposal_sd=0.5, seed=3)
    values = [sample[0] for sample in chain["samples"]]
    assert effective_sample_size(values) < len(values)


def test_deterministic_with_a_seed():
    first = metropolis_hastings(gaussian_1d, [0.0], steps=500, seed=9)
    second = metropolis_hastings(gaussian_1d, [0.0], steps=500, seed=9)
    assert first["samples"] == second["samples"]
    assert first["acceptance_rate"] == second["acceptance_rate"]


def test_validation():
    with pytest.raises(ValueError):
        metropolis_hastings(gaussian_1d, [0.0], steps=0)
    with pytest.raises(ValueError):
        metropolis_hastings(gaussian_1d, [0.0], proposal_sd=0)
    with pytest.raises(ValueError):
        metropolis_hastings(gaussian_1d, [0.0], steps=100, burn_in=100)
    with pytest.raises(ValueError):
        metropolis_hastings(gaussian_1d, [], steps=10)
    with pytest.raises(ValueError):
        metropolis_hastings(lambda point: -math.inf, [0.0], steps=10)
    with pytest.raises(ValueError):
        autocorrelation([], 1)
    with pytest.raises(ValueError):
        effective_sample_size([])
