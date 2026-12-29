# What runs in this experiment

The [manuscript](NOEMA.pdf) motivates the implementation. The source here was written for this project. Dimensions, sample rates, thresholds, topology of the arena, and the inference approximations are implementation choices. No original model weights were supplied.

## One perception and action cycle

| Component | Computation | Limits |
|---|---|---|
| [S1](../noema/sensors.py) | A local extrapolator transmits signed bursts when errors cross a threshold. A reflex brakes the actuator at the edge. | A discrete CPU simulation. We did not measure hardware energy or latency. |
| [S2](../noema/prediction.py) | Four learned queries compete for sensor tokens in three attention rounds. Two causal temporal layers cover 4 and 16 frames. Action-conditioned predictors forecast detached target embeddings 1, 4 and 16 actions ahead. | Fixed slot count, spatial priors and a hand-designed sensory field. Roles can drift. |
| [S3](../noema/memory.py) | An episode is written when its 90th percentile prediction error beats a moving baseline. Content retrieval uses mean squared distance in latent space. Replay probability is proportional to the square root of residual error. | FIFO eviction at 48 episodes. Stored keys are snapshots in a changing representation. |
| [S4](../noema/analogy.py) | Online cosine clustering discovers relation types from slot displacements. Typed edges associate actuator ports with slot changes. | Each graph retains the last edge for each ordered pair. The intervention ports are supplied. |
| [S5](../noema/analogy.py) | A type histogram shortlists graphs. Iterated log-domain Sinkhorn matching rewards relational agreement and subtracts surface cosine similarity. Discrete decoding projects missing edges. | Matching is differentiable up to decoding. Matching hyperparameters are fixed. Alignment confidence is a heuristic. |
| [S6](../noema/inference.py) | Precision ranks bids. The two winning information-gain vectors enter the decision through a normalized precision-weighted average. | Uncertainties across channels are only approximately comparable. |

[The controller](../noema/agent.py) executes an action, observes an outcome and tests projected edges against the next observed type. The ledger distinguishes when a projection won a workspace slot from when the same experiment happened incidentally. A hit records a type match on a single trial. It is not causal validation.

## Training objective and policy

The predictor uses a unit-scale Gaussian latent-error surrogate for equation (3), with a slow target encoder (EMA rate 0.025) and a variance/covariance regularizer weighted by 1.8. Two higher levels predict the level beneath them. A frame spans 20 physics steps of 5 ms each. The prediction horizons are 0.1, 0.4 and 1.6 seconds. Training uses four AdamW updates at each episode boundary. Replay adds two samples per update to the current trajectory. With replay disabled, the same number of updates uses the current trajectory alone.

For action choice we approximate equation (2) with a one-step expectation. S2 uses the Gaussian information gain per output coordinate of an auxiliary Bayesian linear dynamics model. S3 estimates Beta–Bernoulli information gain about the sign of a latent change using a recalled trajectory. S5 estimates the information a test gives about a projected edge with a symmetric observation channel. The default free-play prior over outcomes is uniform. Ties are randomized. No reward or external training labels enter play.

The regularizer, the separate approximate posterior and the finite workspace mean this implementation does not establish a single exact variational objective. Uncertainty of a hypothesis alone does not imply that a test is informative. If the observation distribution is identical under both hypotheses, mutual information is zero even for a 50/50 prior. The [unit test](../tests/test_core.py) checks this counterexample to an unconditional reading of Claim 2.

## Weights and reproducibility

The weights are small enough to store directly in Git. [Snapshots](../noema/checkpoint.py) use safetensors with JSON metadata. They include the online encoder, three predictors, target encoder, AdamW state, linear posterior, graph anchors, operator codebook, retained trajectories, generator state, and step counters. The model has 48,224 trainable parameters plus 15,896 target parameters. Reproducibility is tested at episode boundaries on a single CPU thread. Different native library builds can accumulate different floating-point errors. The ledger records each simulator seed and every requested and executed command.

The simulated tasks cover a limited part of Stage A. Open-world perception, human-level physics, long-horizon self-directed development, neuromorphic execution, hardware embodiment and social learning are unverified.
