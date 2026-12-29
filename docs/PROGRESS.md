# Research log

## 01 · Computation model and target

The clock is `(n+2)^d`, with a fixed exponent for each program. A stack is only read and changed at its top, except for oracle calls. A finite program mentions only finitely many stacks. Two stacks can represent a tape with its head between them. A multitape machine can maintain each stack on a separate tape. These standard simulations motivate the model. The correspondence with other formalizations of Turing machines has yet to be mechanized here.

NP witnesses have length strictly below `(n+2)^k`. A verifier must halt for **all** admissible witnesses, including those it rejects. Degree zero allows just the empty word. This gives `p_subset_np`. The ordinary classes use the constantly false oracle, equivalent to a fixed branch at each query.

`target_iff` states what a separation proof needs. Diagonalizing against P would still leave NP membership of the diagonal language to prove. A separation relative to another oracle would hold for that oracle. Specializing it to the empty oracle requires a separate argument.

The initial definitions and lemmas were written during implementation. Agent search results are identified separately.

## Source

Kaoru Aguilera Katayama, *AGI: A Sufficient Architecture for Artificial General Intelligence. NOEMA — The Sufficiency Thesis, Its Construction, and Its Burden of Proof*, June 19, 2026, §§3–9. The [original manuscript](NOEMA.pdf) has SHA-256 `faec93407899ab6ef44018d07bb58c7ae8267ac1a83c036e28546de50626fe53`. Its sufficiency thesis remains an empirical hypothesis.

## 02 · First six-subsystem simulation

The [seed-7 run](../runs/playground/summary.json) executed 160 episodes with 48 actions per episode. About 5.01% of sensor entries emitted an event. There were 208 action windows containing contact. These are activity counts, not physical energy measurements. The codebook grew to 27 relation types. Mean latent standard deviation over the last 32 training batches was 0.603. This statistic alone does not establish that slots track objects.

The first few episodes produced only one relation type. We therefore measured a simple baseline on the same 921 tested edges. The baseline predicted the mode of earlier observed types, abstaining on the first trial. S5 scored 233 correct against 235 for the baseline. The difference provides no evidence of a benefit. Some trials occurred without a winning S5 bid. The data are sequential and dependent. The more specific far-transfer claim in §8 needs a different controlled test.

## 03 · Diagonalization and oracle transcripts

[Diagonal.lean](../Complexity/Diagonal.lean) gives every program and exponent an injective natural number code. On the unary encoding of a machine's own code, the diagonal language reverses its acceptance bit. `diagonal_outside` proves this defeats every polynomial-clock decider for any fixed oracle. The construction provides **no polynomial verifier**. The exponent of the simulated program is part of the index and cannot serve as a single fixed exponent for a verifier.

[Trace.lean](../Complexity/Trace.lean) proves two facts for arbitrary programs, inputs and time budgets. At most one query is made per step. Altering an oracle off the observed transcript leaves the outcome unchanged, including timeouts. These are implementation-stage proofs. They support an investigation of relativization.

[Probe.lean](../Probe.lean) is an experimental tactic interface for Linux. It accepts pairs of indices referring to a saved proof state and a tactic in a fixed menu. It is isolated from the core library and cannot turn an unfinished goal into a successful session. Candidate proofs will be replayed without this interface.

## 04 · First agent search

The [first run](../runs/search-01/summary.json) loaded the MuJoCo checkpoint, made 1,448 tactic attempts across 11 statements and obtained [six proof scripts](../runs/search-01/Proofs.lean). A second Lean invocation checked them without the interactive probe. The scripts are elementary consequences of the supplied definitions and lemmas. For example, if the relative classes are equal then the corresponding diagonal language is outside relative NP. Four tactics establish this by rewriting and applying the existing lower bound.

Two support statements remained open within budget, as did diagonal membership, equality and separation. An exhausted menu or budget supplies no mathematical evidence against a statement. The three frontier targets are marked separately in the summary. The named conjectures are never admitted as axioms.

Each JSONL begins with the exact problem and tactic menu. Later lines store parent index, tactic index, policy diagnostics, and Lean's response. Accepted branches have a state index and the list of remaining goals. Only an empty goal list followed by independent replay leads to a checked result. `policy.json` stores the Beta counts and `agent.safetensors` stores the adapted prediction model and its state.

The problem list, premises, witness pool, tactic grammar and agenda are supplied by the implementation. NOEMA chooses among those moves. Syntax is projected onto a sensor field. Feedback comes from Lean, including rejected moves. A categorical posterior estimates whether a tactic will yield a novel accepted state. The 0.85 preference for this event is a design choice in the proof domain. This experiment is not a demonstration that formal language or mathematical goals emerge from physical play.

## 05 · A slice verifier and an adversarial oracle

[OracleLanguage.lean](../Complexity/OracleLanguage.lean) defines a language containing an input x precisely when some word of the same length is accepted by an oracle. The six-instruction verifier asks about the witness, then pops two stacks in lockstep. Lean checks the exact answer, termination within the clock, and membership in relative NP.

[Counting.lean](../Complexity/Counting.lean) shows there are arbitrarily large n with more than `(n+2)^d` distinct n-bit words. [Extension.lean](../Complexity/Extension.lean) picks a fresh such length and records every query a candidate machine makes on its unary representative. If the machine accepts, the length stays empty. Otherwise one unqueried word is marked true. Freezing all inspected lengths preserves this disagreement under future extensions.

[OracleChain.lean](../Complexity/OracleChain.lean) schedules each machine infinitely often, constructs the pointwise limit and proves `arbitrarily_late`. Every clocked machine disagrees with the slice language of that single oracle on arbitrarily long unary inputs. The proof uses classical choice. This is a mechanization of the separation side of the classical oracle method. See Baker, Gill and Solovay, [Relativizations of the P =? NP Question](https://doi.org/10.1137/0204037), 1975. The construction depends on the freedom to choose the oracle.

## 06 · Agent lemmas enter the dependency graph

The [second run](../runs/search-02/summary.json) continued from the first proof learner. It added a search priority for closing subgoals, limited the influence of older tactic counts and exposed combinations of existing lemmas to Lean's standard tactics. It checked five statements in 418 attempts. This includes the two previously missed support statements. Because both the policy and the grammar changed, this is not an isolated measure of learning.

[Bridges.lean](../Complexity/Generated/Bridges.lean) copies the theorem bodies directly from the generated file. In particular, `sliceDefeats` combines `arbitrarily_late` with the semantics of a correct decider. The previous formalization proved the infinitely many mismatches, and the agent found the steps to use that result. `diagonalSuffices` is conditional on `InNP (diagonal emptyOracle)`. This hypothesis is precisely what is missing.

Reproduce the second search with `uv run --locked python -m noema.prover.rounds bridges --out local/bridges`.
