import Complexity.Machine

/-! A finite run only depends on the oracle at the words it actually queries. -/
namespace Complexity

def queries (O : Oracle) (p : Program) : Nat → State → List Word
  | 0, _ => []
  | t+1, s =>
    match step p s with
    | .halt _ => []
    | .move r => queries O p t r
    | .query q y n => q :: queries O p t (if O q then y else n)

theorem query_bound (O : Oracle) (p : Program) (t : Nat) (s : State) :
    (queries O p t s).length ≤ t := by
  induction t generalizing s with
  | zero => exact Nat.le_refl _
  | succ t ih =>
    rw [queries]
    cases step p s with
    | halt b => exact Nat.zero_le _
    | move r => exact Nat.le_succ_of_le (ih r)
    | query q y n => exact Nat.succ_le_succ (ih _)

theorem transcript (O B : Oracle) (p : Program) (t : Nat) (s : State)
    (agree : ∀ q ∈ queries O p t s, B q = O q) : run B p t s = run O p t s := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih =>
    rw [queries] at agree
    rw [run, run]
    cases he : step p s <;> rw [he] at agree
    · exact ih _ agree
    · rename_i q y n
      have first : B q = O q := agree q List.mem_cons_self
      simp only [first]
      exact ih _ fun w hw => agree w (List.mem_cons_of_mem q hw)

end Complexity
