# Research log

## 01 · Computation model and target

The clock is `(n+2)^d`, with a fixed exponent for each program. A stack is only read and changed at its top, except for oracle calls. A finite program mentions only finitely many stacks. Two stacks can represent a tape with its head between them. A multitape machine can maintain each stack on a separate tape. These standard simulations motivate the model. The correspondence with other formalizations of Turing machines has yet to be mechanized here.

NP witnesses have length strictly below `(n+2)^k`. A verifier must halt for **all** admissible witnesses, including those it rejects. Degree zero allows just the empty word. This gives `p_subset_np`. The ordinary classes use the constantly false oracle, equivalent to a fixed branch at each query.

`target_iff` states what a separation proof needs. Diagonalizing against P would still leave NP membership of the diagonal language to prove. A separation relative to another oracle would hold for that oracle. Specializing it to the empty oracle requires a separate argument.

The initial definitions and lemmas were written during implementation. Agent search results are identified separately.

## Source

Kaoru Aguilera Katayama, *AGI: A Sufficient Architecture for Artificial General Intelligence. NOEMA — The Sufficiency Thesis, Its Construction, and Its Burden of Proof*, June 19, 2026, §§3–9. The [original manuscript](NOEMA.pdf) has SHA-256 `faec93407899ab6ef44018d07bb58c7ae8267ac1a83c036e28546de50626fe53`. Its sufficiency thesis remains an empirical hypothesis.
