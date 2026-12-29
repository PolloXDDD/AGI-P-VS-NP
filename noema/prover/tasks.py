"""The human-specified statements, available premises and tactic grammar.

There are no reference proofs. Menus consist of individual tactics, local
hypotheses, rewrite rules, named lemmas and candidate witness expressions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    text: str
    family: int


@dataclass(frozen=True)
class Problem:
    name: str
    binders: str
    target: str
    terms: tuple[str, ...] = ()
    lemmas: tuple[str, ...] = ()
    rewrites: tuple[str, ...] = ()
    definitions: tuple[str, ...] = ()
    budget: int = 90
    module: str = "Complexity.Diagonal"
    frontier: bool = False
    facts: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    focused: bool = False

    @property
    def signature(self) -> str:
        return f"{self.binders} : {self.target}"

    def menu(self) -> list[Move]:
        moves = []

        def add(family, *tactics):
            moves.extend(Move(t, family) for t in tactics)

        add(0, "assumption", "rfl", "contradiction")
        add(1, "intro h", "intro h1", "intros")
        add(2, "constructor", "left", "right")
        add(3, "simp", "simp_all", "subst_vars")
        add(4, "solve_by_elim", "grind", "omega")
        add(5, "apply Classical.byContradiction", "exfalso")
        for name in re.findall(r"\((h\w*) :", self.binders) + ["h", "h1"]:
            add(5, f"apply {name}", f"apply {name}.mp", f"apply {name}.mpr")
            add(6, f"cases {name}")
        for lemma in self.lemmas:
            add(5, f"apply {lemma}")
        for lemma in self.rewrites:
            add(7, f"rw [{lemma}]", f"rw [← {lemma}]")
            add(5, f"apply ({lemma}).mp", f"apply ({lemma}).mpr")
        for name in self.definitions:
            add(7, f"unfold {name}")
        for term in self.terms:
            add(8, f"exists {term}")
        for i, fact in enumerate(self.facts):
            add(6, f"have fact{i} := {fact}", f"obtain ⟨n, hn, hbad⟩ := {fact}")
        if self.rules:
            add(4, "grind [" + ", ".join(self.rules) + "]")
        if self.focused:
            if self.lemmas:
                add(4, "solve_by_elim [" + ", ".join(self.lemmas) + "]")
            for d in self.definitions:
                add(3, f"simp_all only [{d}]")
            for local in ("h", "h1", "fact0", "fact1"):
                add(6, f"obtain ⟨m, hm⟩ := {local}", f"obtain ⟨n, hn, hbad⟩ := {local}")
        return list(dict.fromkeys(moves))


CLASSES = ("P_ne_NP", "P_eq_NP", "EqualRel", "InNP", "InNPRel", "InP", "InPRel")
REL = ("separation_iff O",)
DIAG = ("diagonal O", "L", "m", "0")
BASE = ("p_subset_np_rel", "diagonal_outside", "p_subset_np")
OPEN_TERMS = ("diagonal emptyOracle", "0", "1", "2", "⟨[.stop true], 1⟩", "⟨[.stop false], 1⟩")


def suite() -> list[Problem]:
    return [
        Problem(
            "transfer",
            "(O : Oracle) (L : Language) (he : EqualRel O) (hn : InNPRel O L)",
            "InPRel O L",
            rewrites=("he L",),
            definitions=("EqualRel",),
        ),
        Problem(
            "noDecider",
            "(O : Oracle) (L : Language) (hn : ¬ InNPRel O L)",
            "¬ InPRel O L",
            lemmas=BASE,
        ),
        Problem(
            "relativeCriterion",
            "(O : Oracle) (L : Language) (hn : InNPRel O L) (hp : ¬ InPRel O L)",
            "¬ EqualRel O",
            terms=DIAG,
            lemmas=BASE,
            rewrites=REL,
            budget=160,
        ),
        Problem("specialize", "(hAll : ∀ O, EqualRel O)", "P_eq_NP", definitions=CLASSES),
        Problem(
            "diagonalExclusion",
            "(O : Oracle) (he : EqualRel O)",
            "¬ InNPRel O (diagonal O)",
            lemmas=BASE,
            rewrites=("he (diagonal O)",),
            budget=140,
        ),
        Problem(
            "outsideAtEmpty", "", "¬ InP (diagonal emptyOracle)", lemmas=BASE, definitions=CLASSES
        ),
        Problem(
            "diagonalSuffices",
            "(hn : InNP (diagonal emptyOracle))",
            "P_ne_NP",
            terms=OPEN_TERMS,
            lemmas=BASE,
            rewrites=("target_iff",),
            definitions=CLASSES,
            budget=240,
        ),
        Problem(
            "certifiedLowerBound",
            "(O : Oracle) (L : Language) (m : Machine) (hv : Verifies O m 1 L) (hp : ¬ InPRel O L)",
            "¬ EqualRel O",
            terms=(*DIAG, "1"),
            lemmas=BASE,
            rewrites=REL,
            definitions=("InNPRel",),
            budget=260,
        ),
        Problem(
            "diagonalMembership",
            "",
            "InNP (diagonal emptyOracle)",
            terms=OPEN_TERMS,
            lemmas=BASE,
            rewrites=("target_iff",),
            definitions=(*CLASSES, "Verifies", "diagonal"),
            budget=280,
            frontier=True,
        ),
        Problem(
            "separate",
            "",
            "P_ne_NP",
            terms=OPEN_TERMS,
            lemmas=BASE,
            rewrites=("target_iff", "separation_iff emptyOracle"),
            definitions=(*CLASSES, "Verifies", "Decides"),
            budget=360,
            frontier=True,
        ),
        Problem(
            "collapse",
            "",
            "P_eq_NP",
            terms=OPEN_TERMS,
            lemmas=BASE,
            rewrites=("target_iff", "separation_iff emptyOracle"),
            definitions=(*CLASSES, "Verifies", "Decides"),
            budget=240,
            frontier=True,
        ),
    ]
