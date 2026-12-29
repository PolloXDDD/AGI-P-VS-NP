import Complexity.Machine

namespace Complexity

theorem zero_witness (w : Word) (n : Nat) : w.length < fuel 0 n ↔ w = [] := by
  simp [fuel]

theorem Decides.as_verifier {O : Oracle} {m : Machine} {L : Language}
    (h : Decides O m L) : Verifies O m 0 L := by
  intro x
  obtain ⟨b, hb, iff⟩ := h x
  simp only [zero_witness]
  constructor
  · intro w hw
    exact hw.symm ▸ (show ∃ b, m.eval O x [] = some b from ⟨b, hb⟩)
  · simp [hb, iff]

theorem p_subset_np_rel {O : Oracle} {L : Language}
    (p : InPRel O L) : InNPRel O L := by
  obtain ⟨m, hm⟩ := p
  exact ⟨m, 0, hm.as_verifier⟩

theorem p_subset_np {L : Language} (p : InP L) : InNP L := p_subset_np_rel p

theorem separation_iff (O : Oracle) :
    ¬ EqualRel O ↔ ∃ L, InNPRel O L ∧ ¬ InPRel O L := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro none
    apply h
    intro L
    refine ⟨p_subset_np_rel, ?_⟩
    intro np
    exact Classical.byContradiction fun p => none ⟨L, np, p⟩
  · rintro ⟨L, np, p⟩ h
    exact p ((h L).mpr np)

theorem target_iff : P_ne_NP ↔ ∃ L, InNP L ∧ ¬ InP L :=
  separation_iff emptyOracle

end Complexity
