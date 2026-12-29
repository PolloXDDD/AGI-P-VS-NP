# NOEMA · P vs NP in Lean 4

An experimental implementation of Kaoru Aguilera Katayama’s NOEMA architecture. We ask two questions. What can an agent learn from scratch by acting in a simulated environment? Which arguments about computational complexity can it construct and check in Lean?

[Read the original NOEMA manuscript (PDF)](docs/NOEMA.pdf) · [Research log](docs/PROGRESS.md)

**P vs NP remains open.** The repository separates kernel-checked results, unsuccessful proof searches, and measurements from simulation. None of these establishes general intelligence.

## Check the formalization

With [Lean and Lake](https://lean-lang.org/install/) on the path, run these commands from the project root.

```sh
lake build
lake env lean -DwarningAsError=true Checks/Kernel.lean
```

The toolchain is pinned in `lean-toolchain`. Only the Lean standard library is needed.

- [Machines](Complexity/Machine.lean) defines finite binary stack programs with unit-cost instructions. Input and certificate start on separate stacks. Timeouts differ from rejection.
- [Classes](Complexity/Basic.lean) proves P ⊆ NP for any oracle, including the constantly false oracle. It reduces separation to exhibiting a language in NP outside P.
- [Research log](docs/PROGRESS.md) records partial results and open obligations.

## Run the implementation tests

Use [uv](https://docs.astral.sh/uv/) for a pinned CPU installation.

```sh
uv sync --locked --extra test
uv run --locked --extra test pytest
```

The commits on this branch preserve successive stages of the experiments.

## MuJoCo

[Engine and bindings](vendor/README.md) · [Simulator interface](noema/world.py) · [Standalone scene](scenes/playground.xml)

The default scene has an orange actuator and two passive pucks. The XML includes a top camera and a visual table. To regenerate it, run `uv run --locked python -m noema.scene > scenes/playground.xml`. The scene test checks the exported dynamics against the training environment.

## Train and resume

The first run contains [weights and training state](runs/playground/agent.safetensors), [all 160 episodes](runs/playground/episodes.jsonl) and a [metric summary](runs/playground/summary.json). The policy collected 7,680 transitions with no pretraining. It correctly predicted 233 of 921 tested relations. Predicting the most frequent outcome seen so far scored 235. These results give no evidence of an advantage for the analogy engine on this measurement.

```sh
uv run --locked python -m noema.train --seed 7 --episodes 160 --out local/reproduction
uv run --locked python -m noema.report local/reproduction/episodes.jsonl
uv run --locked python -m noema.train --resume runs/playground/agent.safetensors --episodes 10 --out local/continuation
```

Use a fresh output directory for each run. The [implementation notes](docs/ARCHITECTURE.md) describe the assumptions, equations and tests.

## Run the Lean agent

On Linux with the pinned Lean toolchain and uv, the following commands run a bounded search and recheck the published proof scripts independently.

```sh
uv run --locked python -m noema.prover.search --out local/lean-search
lake env lean -DwarningAsError=true runs/search-01/Proofs.lean
```

[First search](runs/search-01/summary.json) · [Checked scripts](runs/search-01/Proofs.lean) · [Adapted weights](runs/search-01/agent.safetensors) · [Failed and successful steps](runs/search-01/)

The agent tried 1,448 tactics and solved six supporting goals. Both directions of P vs NP remain open. [Search tasks](noema/prover/tasks.py) show the available premises and witnesses. To run just the open targets, append `--only separate collapse diagonalMembership` and choose a new output directory.
