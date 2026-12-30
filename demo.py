"""A correlated 2-D Gaussian: sample means and covariance against the analytic answer, plus diagnostics."""
import math
import statistics
import time

from mcmc import autocorrelation, effective_sample_size, metropolis_hastings

MEAN = (1.0, -2.0)
COVARIANCE = [[1.0, 0.7], [0.7, 1.0]]


def log_target(point):
    x = point[0] - MEAN[0]
    y = point[1] - MEAN[1]
    determinant = COVARIANCE[0][0] * COVARIANCE[1][1] - COVARIANCE[0][1] * COVARIANCE[1][0]
    inverse = [[COVARIANCE[1][1] / determinant, -COVARIANCE[0][1] / determinant],
               [-COVARIANCE[1][0] / determinant, COVARIANCE[0][0] / determinant]]
    quadratic = sum(x * inverse[0][0] * x + x * inverse[0][1] * y + y * inverse[1][0] * x + y * inverse[1][1] * y for _ in [0])
    return -0.5 * quadratic


print("target: mean (1, -2), covariance [[1, 0.7], [0.7, 1]]")
print(f"  {'proposal sd':>12} {'acceptance':>11} {'mean x':>8} {'mean y':>8} {'sd x':>7} {'sd y':>7} {'corr':>7} {'ESS x':>8}")
for proposal_sd in (0.2, 1.0, 4.0):
    start = time.perf_counter()
    result = metropolis_hastings(log_target, [0.0, 0.0], steps=10000, proposal_sd=proposal_sd, burn_in=1000, seed=0)
    seconds = time.perf_counter() - start
    xs = [sample[0] for sample in result["samples"]]
    ys = [sample[1] for sample in result["samples"]]
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    correlation = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    correlation /= (len(xs) - 1) * statistics.pstdev(xs) * statistics.pstdev(ys)
    print(f"  {proposal_sd:>12} {result['acceptance_rate']:>11.3f} {statistics.mean(xs):>8.3f} {statistics.mean(ys):>8.3f} "
          f"{statistics.pstdev(xs):>7.3f} {statistics.pstdev(ys):>7.3f} {correlation:>7.3f} {effective_sample_size(xs):>8.0f}")
    if proposal_sd == 1.0:
        print(f"  ({seconds:.2f} s for 10000 steps, autocorrelation at lag 1 {autocorrelation(xs, 1):.3f}, lag 10 {autocorrelation(xs, 10):.3f})")

print()
print("analytic: mean (1, -2), sd (1, 1), correlation 0.7")
