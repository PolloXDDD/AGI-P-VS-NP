import Complexity.Machine

/-! There are arbitrarily long inputs at which a fixed polynomial clock cannot
inspect every word of that length. This is a counting fact, not a lower bound
on unrestricted algorithms for an explicit language. -/
namespace Complexity

private theorem square_vs_pow (k : Nat) (h : 4 ≤ k) : k * k ≤ 2^k := by
  induction k with
  | zero => omega
  | succ k ih =>
    by_cases e : k = 3
    · subst k
      decide
    have lower := ih (by omega)
    have aux := Nat.mul_le_mul_left k (show 4 ≤ k by omega)
    rw [Nat.pow_succ, Nat.succ_mul, Nat.mul_succ]
    omega

theorem large_length (d bound : Nat) : ∃ n, bound < n ∧ fuel d n < 2^n := by
  let k := bound + d + 4
  have hk : 4 ≤ k := by unfold k; omega
  have lt : k < 2^k := Nat.lt_two_pow_self
  have kbig : bound ≤ k := by unfold k; omega
  have dk : d + 2 ≤ k := by unfold k; omega
  have ex : (k+1)*d < 2^k := by
    have b := Nat.mul_le_mul_left k dk
    rw [Nat.mul_add] at b
    rw [Nat.succ_mul]
    have sq := square_vs_pow k hk
    omega
  refine ⟨2^k, by omega, ?_⟩
  have step : 2^k + 2 ≤ 2^(k+1) := by rw [Nat.pow_succ 2 k]; omega
  have p := Nat.pow_le_pow_left step d
  rw [← Nat.pow_mul] at p
  exact Nat.lt_of_le_of_lt p (Nat.pow_lt_pow_right (by decide) ex)

def words : Nat → List Word
  | 0 => [[]]
  | k+1 => (words k).map (false :: ·) ++ (words k).map (true :: ·)

theorem words_count (n : Nat) : (words n).length = 2 ^ n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [words, ih, Nat.pow_succ, Nat.mul_two]

theorem words_nodup (n : Nat) : (words n).Nodup := by
  induction n with
  | zero => simp [words]
  | succ n ih =>
    rw [words, List.nodup_append]
    constructor
    · simpa [List.Nodup, List.pairwise_map] using ih
    constructor
    · simpa [List.Nodup, List.pairwise_map] using ih
    · intro x hx y hy
      obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
      obtain ⟨v, _, rfl⟩ := List.mem_map.mp hy
      simp

theorem words_spec (n : Nat) (x : Word) : x ∈ words n ↔ x.length = n := by
  induction n generalizing x with
  | zero => simp [words]
  | succ n ih =>
    cases x with
    | nil => simp [words]
    | cons b xs => cases b <;> simp [words, ih]

theorem unqueried (n : Nat) (qs : List Word) (few : qs.length < 2^n) :
    ∃ w : Word, w.length = n ∧ w ∉ qs := by
  apply Classical.byContradiction
  intro no
  have subset : words n ⊆ qs := by
    intro w hw
    exact Classical.byContradiction fun absent => no ⟨w, (words_spec n w).mp hw, absent⟩
  have bound := (words_nodup n).length_le_of_subset subset
  rw [words_count] at bound
  omega

end Complexity
