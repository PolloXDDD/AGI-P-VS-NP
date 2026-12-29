import Complexity.Machine

/-!
The oracle slice language. For a string of length n, ask if the oracle accepts
any n-bit word. A verifier queries the witness once, then pops the two stacks in
lockstep. The length check is executed by the program, not by a semantic shortcut.
-/
namespace Complexity

def slice (O : Oracle) : Language :=
  fun x => ∃ w : Word, w.length = x.length ∧ O w = true

def sliceVerifier : Machine := ⟨[
    .ask 1 1 5,
    .pop 0 2 3 3,
    .pop 1 4 5 5,
    .pop 1 5 1 1,
    .stop true,
    .stop false
  ], 2⟩

private def atPC (i : Nat) (x w : Word) : State := {start x w with pc := i}

private theorem popX (b : Bool) (x w : Word) :
    step sliceVerifier.program (atPC 1 (b :: x) w) = .move (atPC 3 x w) := by
  change Step.move ((atPC 1 (b :: x) w).put 0 x (if b then 3 else 3)) = _
  simp only [ite_self, atPC, State.put, start]
  congr 2
  funext i
  by_cases h : i = 0 <;> simp [h]

private theorem popW (b : Bool) (x w : Word) :
    step sliceVerifier.program (atPC 3 x (b :: w)) = .move (atPC 1 x w) := by
  change Step.move ((atPC 3 x (b :: w)).put 1 w (if b then 1 else 1)) = _
  simp only [ite_self, atPC, State.put, start]
  congr 2
  funext i
  by_cases h : i = 1 <;> simp [h]

private theorem check_lengths (O : Oracle) (x w : Word) :
    run O sliceVerifier.program (2 * x.length + 3) (atPC 1 x w) =
      some (decide (w.length = x.length)) := by
  induction x generalizing w with
  | nil =>
    cases w with
    | nil => rfl
    | cons b w => cases b <;> rfl
  | cons b x ih =>
    rw [List.length_cons, show 2 * (x.length + 1) + 3 = 2 * x.length + 3 + 1 + 1 by omega]
    rw [run, popX]
    change run O sliceVerifier.program (2 * x.length + 3 + 1) (atPC 3 x w) = _
    cases w with
    | nil => rfl
    | cons a w =>
      rw [run, popW]
      simp only [List.length_cons, Nat.succ.injEq]
      exact ih w

theorem slice_eval (O : Oracle) (x w : Word) :
    sliceVerifier.eval O x w = some (O w && decide (w.length = x.length)) := by
  unfold Machine.eval
  apply run_more (t := 2 * x.length + 3 + 1)
  · rw [run]
    change run O sliceVerifier.program (2 * x.length + 3)
      (if O w then atPC 1 x w else atPC 5 x w) = _
    cases h : O w
    · rfl
    · exact check_lengths O x w
  · change 2 * x.length + 3 + 1 ≤ (x.length + 2) ^ 2
    rw [Nat.pow_two, Nat.add_mul, Nat.mul_add]
    omega

theorem slice_verifies (O : Oracle) : Verifies O sliceVerifier 1 (slice O) := by
  intro x
  constructor
  · exact fun w _ => ⟨_, slice_eval O x w⟩
  · simp only [slice, slice_eval, Option.some.injEq, Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨w, len, hw⟩
      exact ⟨w, by simp [fuel, len], hw, len⟩
    · rintro ⟨w, _, hw, len⟩
      exact ⟨w, len, hw⟩

theorem slice_in_np (O : Oracle) : InNPRel O (slice O) :=
  ⟨sliceVerifier, 1, slice_verifies O⟩

end Complexity
