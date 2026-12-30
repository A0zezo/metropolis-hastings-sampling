# metropolis-hastings-sampling

Random-walk Metropolis-Hastings, with the diagnostics that decide whether the chain is usable. The
proposal is a Gaussian step around the current point, and the step is accepted with probability
`min(1, target(new) / target(old))`, computed in log space so a small density does not underflow. The
acceptance rate, the autocorrelation and the effective sample size come back with the samples instead of
being something the caller has to remember to compute.

## Layout

```
mcmc/sampler.py      metropolis_hastings, autocorrelation, effective_sample_size
tests/test_sampler.py recovers a Gaussian, acceptance behaviour, burn-in, ESS, seeds, errors
demo.py              a correlated 2-D Gaussian at three proposal widths
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
target: mean (1, -2), covariance [[1, 0.7], [0.7, 1]]
   proposal sd  acceptance   mean x   mean y    sd x    sd y    corr    ESS x
           0.2       0.867    0.826   -2.113   1.196   1.200   0.783       41
           1.0       0.450    0.912   -2.077   1.013   1.011   0.713      472
  (0.02 s for 10000 steps, autocorrelation at lag 1 0.873, lag 10 0.327)
           4.0       0.072    1.068   -1.969   0.982   1.021   0.745      384

analytic: mean (1, -2), sd (1, 1), correlation 0.7
```

Tests:

```
......                                                                   [100%]
6 passed in 0.10s
```

## What the numbers say

- With proposal sd 1.0 the chain gets mean (0.912, -2.077) against the truth (1, -2), standard deviations
  1.013 and 1.011 against 1, and correlation 0.713 against 0.7. That is a correct sample of a correlated
  Gaussian, not just a correct marginal.
- The proposal width shows the usual trade-off: sd 0.2 is accepted 86.7 percent of the time but the chain
  crawls, so the effective sample size is 41 out of 9000; sd 4.0 is accepted 7.2 percent of the time and
  gives ESS 384; sd 1.0 is accepted 45 percent and gives ESS 472. Acceptance alone would pick the wrong
  setting.
- The autocorrelation at lag 1 is 0.873 and at lag 10 it is 0.327, which is why the ESS is a few hundred
  rather than the sample count.
- 10000 steps take 0.02 s, so the cost of a longer chain is negligible compared with the cost of a badly
  chosen proposal.

## Limits

- Random-walk proposal only. No gradient-based moves (HMC, MALA), which is what you want in more than a few
  dimensions.
- No adaptation: the proposal width is a constant you choose, and choosing it badly is visible in the ESS
  but nothing fixes it automatically.
- Burn-in is a number of steps, not a diagnostic. There is no R-hat, no trace plot, no convergence test, and
  a single chain cannot tell you it has not converged.
- The ESS estimate uses the autocorrelation up to the first non-positive lag, which is biased and
  underestimates long memory. It is a diagnostic, not a theorem.
- A constant chain returns autocorrelation 1 at every lag, so its ESS is small rather than undefined, which
  is the behaviour I chose after a test forced the question.
