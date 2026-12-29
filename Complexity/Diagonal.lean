import Complexity.Basic

/-! A finite-program diagonal language. No complexity upper bound is claimed. -/
namespace Complexity

private def pair (a b : Nat) := (a + b) * (a + b) + a

private theorem pair_lt {a b c d : Nat} (h : a + b < c + d) : pair a b < pair c d := by
  have hsq := Nat.mul_le_mul h h
  change (a + b + 1) * (a + b + 1) ≤ (c + d) * (c + d) at hsq
  rw [Nat.succ_mul, Nat.mul_succ] at hsq
  unfold pair
  omega

@[simp] private theorem pair_eq {a b c d : Nat} : pair a b = pair c d ↔ a = c ∧ b = d := by
  constructor
  · intro h
    have n : a + b = c + d := by
      rcases Nat.lt_trichotomy (a + b) (c + d) with hlt | he | hgt
      · exact False.elim (Nat.ne_of_lt (pair_lt hlt) h)
      · exact he
      · exact False.elim (Nat.ne_of_lt (pair_lt hgt) h.symm)
    unfold pair at h
    rw [n] at h
    omega
  · rintro ⟨rfl, rfl⟩
    rfl

private def tag : Instr → Nat
  | .stop b => pair 0 b.toNat
  | .push i b pc => pair 1 (pair i (pair b.toNat pc))
  | .pop i e z o => pair 2 (pair i (pair e (pair z o)))
  | .ask i y n => pair 3 (pair i (pair y n))

@[simp] private theorem bit_eq {a b : Bool} : a.toNat = b.toNat ↔ a = b := by
  cases a <;> cases b <;> decide

@[simp] private theorem tag_eq {i j : Instr} : tag i = tag j ↔ i = j := by
  cases i <;> cases j <;> simp [tag]

private def pack : Program → Nat
  | [] => 0
  | i :: rest => pair (tag i) (pack rest) + 1

@[simp] private theorem pack_eq {p q : Program} : pack p = pack q ↔ p = q := by
  induction p generalizing q with
  | nil => cases q <;> simp [pack]
  | cons i p ih => cases q <;> simp [pack, ih]

def Machine.code (m : Machine) : Nat := pair (pack m.program) m.degree

theorem Machine.code_injective {a b : Machine} (e : a.code = b.code) : a = b := by
  cases a
  cases b
  simpa [Machine.code] using e

/-- Infinitely many disjoint schedule slots for each machine. -/
def Machine.visit (m : Machine) (i : Nat) := pair m.code i

theorem Machine.visit_inj {a b : Machine} {i j : Nat} (h : a.visit i = b.visit j) :
    a = b ∧ i = j := by
  obtain ⟨e, f⟩ := pair_eq.mp h
  exact ⟨code_injective e, f⟩

theorem Machine.visit_ge (m : Machine) (i : Nat) : i ≤ m.visit i := by
  have h : (m.code + i) ≤ (m.code + i)^2 := Nat.le_self_pow (by decide) _
  rw [Nat.pow_two] at h
  unfold Machine.visit pair
  omega

def unary (n : Nat) : Word := List.replicate n true

@[simp] theorem unary_length (n : Nat) : (unary n).length = n := by simp [unary]

/-- At its own index the evaluator's acceptance bit is inverted. -/
def diagonal (O : Oracle) : Language := fun x =>
  ∃ m : Machine, x = unary m.code ∧ m.eval O x [] ≠ some true

theorem diagonal_spec (O : Oracle) (m : Machine) :
    diagonal O (unary m.code) ↔ m.eval O (unary m.code) [] ≠ some true := by
  constructor
  · rintro ⟨k, eq, h⟩
    have same : m = k := Machine.code_injective (by simpa using congrArg List.length eq)
    exact same.symm ▸ h
  · exact fun h => ⟨m, rfl, h⟩

theorem Decides.accepts {O : Oracle} {m : Machine} {L : Language} (h : Decides O m L)
    (x : Word) : L x ↔ m.eval O x [] = some true := by
  obtain ⟨b, hb, iff⟩ := h x
  simp [hb, iff]

theorem diagonal_outside (O : Oracle) : ¬ InPRel O (diagonal O) := by
  rintro ⟨m, h⟩
  have iff := (h.accepts (unary m.code)).symm.trans (diagonal_spec O m)
  have hneg := fun p => iff.mp p p
  exact hneg (iff.mpr hneg)

end Complexity
