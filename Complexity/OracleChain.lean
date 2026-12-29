import Complexity.Extension

/-!
An increasing chain of finite patches and its pointwise limit. Each clocked
program occurs infinitely often. This is the separation direction of the
classical oracle method, not a result about the unrelativized problem.
-/
namespace Complexity

open Classical in
noncomputable def schedule (i : Nat) : Machine :=
  if h : ∃ m : Machine, ∃ j, m.visit j = i then h.choose else ⟨[], 0⟩

theorem at_visit (m : Machine) (i : Nat) : schedule (m.visit i) = m := by
  have h : ∃ a : Machine, ∃ j, a.visit j = m.visit i := ⟨m, i, rfl⟩
  unfold schedule
  rw [dite_eq_left h]
  obtain ⟨j, hj⟩ := h.choose_spec
  exact (Machine.visit_inj hj).1

noncomputable def chain : Nat → Patch
  | 0 => ⟨0, emptyOracle, fun _ _ => rfl⟩
  | i+1 => (extend_against (chain i) (schedule i) i).choose

theorem stage (i : Nat) : Defeats (chain i) (chain (i+1)) (schedule i) i := by
  rw [chain]
  exact (extend_against (chain i) (schedule i) i).choose_spec

theorem chain_extends {i j : Nat} (le : i ≤ j) : (chain i).Extends (chain j) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le le
  clear le
  induction k with
  | zero => exact ⟨Nat.le_refl _, fun _ _ => rfl⟩
  | succ k ih => exact ih.trans (stage (i+k)).1

theorem chain_bound (i : Nat) : i ≤ (chain i).bound := by
  induction i with
  | zero => exact Nat.zero_le _
  | succ i ih => exact Nat.lt_of_le_of_lt ih (stage i).2.1

noncomputable def separatingOracle : Oracle := fun w => (chain (w.length + 1)).answer w

theorem limit_agrees (i : Nat) : (chain i).Agrees separatingOracle := by
  intro w hw
  rcases Nat.le_total i (w.length + 1) with le | le
  · exact (chain_extends le).2 w hw
  · exact ((chain_extends le).2 w (chain_bound (w.length+1))).symm

/-- Every deterministic polynomial clock is wrong on arbitrarily long unary inputs. -/
theorem arbitrarily_late (m : Machine) (lo : Nat) :
    ∃ n, lo < n ∧ Mismatch m separatingOracle n := by
  have h := (stage (m.visit lo)).2.2
  rw [at_visit] at h
  obtain ⟨n, lt, forced⟩ := h
  exact ⟨n, Nat.lt_of_le_of_lt (m.visit_ge lo) lt, forced _ (limit_agrees _)⟩

end Complexity
