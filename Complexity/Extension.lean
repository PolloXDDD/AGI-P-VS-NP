import Complexity.Counting
import Complexity.Diagonal
import Complexity.OracleLanguage
import Complexity.Trace

/-!
A finite partial oracle settles a finite set of lengths. For each program and
lower bound we extend it to force a wrong answer at a fresh length, preserving
all observations the machine made. Later extensions cannot undo this failure.
-/
namespace Complexity

structure Patch where
  bound : Nat
  answer : Oracle
  blank : ∀ w : Word, bound ≤ w.length → answer w = false

def Patch.Agrees (p : Patch) (B : Oracle) : Prop :=
  ∀ w : Word, w.length < p.bound → B w = p.answer w

def Patch.Extends (p q : Patch) : Prop :=
  p.bound ≤ q.bound ∧ p.Agrees q.answer

theorem Patch.Extends.trans {p q r : Patch} (h : p.Extends q) (g : q.Extends r) :
    p.Extends r := by
  refine ⟨Nat.le_trans h.1 g.1, ?_⟩
  intro w hw
  rw [g.2 w (Nat.lt_of_lt_of_le hw h.1), h.2 w hw]

private def width : List Word → Nat
  | [] => 0
  | w :: rest => max (w.length + 1) (width rest)

private theorem width_mem {qs : List Word} {w : Word} (mem : w ∈ qs) : w.length < width qs := by
  induction qs with
  | nil => contradiction
  | cons v vs ih =>
    rw [width]
    rcases List.mem_cons.mp mem with rfl | rest
    · omega
    · have := ih rest
      omega

def Mismatch (m : Machine) (B : Oracle) (n : Nat) : Prop :=
  slice B (unary n) ↔ m.eval B (unary n) [] ≠ some true

def Defeats (p q : Patch) (m : Machine) (lo : Nat) : Prop :=
  p.Extends q ∧ p.bound < q.bound ∧
    ∃ n, lo < n ∧ ∀ B, q.Agrees B → Mismatch m B n

theorem extend_against (p : Patch) (m : Machine) (lo : Nat) :
    ∃ q, Defeats p q m lo := by
  obtain ⟨n, hn, few⟩ := large_length m.degree (p.bound + lo)
  let x := unary n
  let qs := queries p.answer m.program (fuel m.degree x.length) (start x [])
  have size : qs.length < 2^n := by
    apply Nat.lt_of_le_of_lt (query_bound _ _ _ _)
    simpa [x] using few
  obtain ⟨w, len, unseen⟩ := unqueried n qs size
  let bit := decide (m.eval p.answer x [] ≠ some true)
  let update : Oracle := fun u => if u = w then bit else p.answer u
  let k := max (n+1) (width qs)
  have nk : n < k := by unfold k; omega
  have blank : ∀ u : Word, k ≤ u.length → update u = false := by
    intro u hu
    have diff : u ≠ w := by intro e; subst u; omega
    simp [update, diff, p.blank u (by omega)]
  let q : Patch := ⟨k, update, blank⟩
  have old : p.Agrees q.answer := by
    intro u hu
    have diff : u ≠ w := by intro e; subst u; omega
    change update u = _
    simp [update, diff]
  refine ⟨q, ⟨show p.bound ≤ k by omega, old⟩, show p.bound < k by omega, n, by omega, ?_⟩
  intro B keep
  have frozen : ∀ u ∈ qs, B u = p.answer u := by
    intro u hu
    have small := width_mem hu
    have diff : u ≠ w := by intro e; subst u; contradiction
    have eq : B u = update u := keep u (show u.length < k by unfold k; omega)
    simpa [update, diff] using eq
  have same : m.eval B x [] = m.eval p.answer x [] := transcript _ _ _ _ _ frozen
  have fresh : slice B x ↔ bit = true := by
    constructor
    · rintro ⟨v, hv, yes⟩
      have vn : v.length = n := by simpa [x] using hv
      have eq : B v = update v := keep v (show v.length < k by omega)
      rw [eq] at yes
      by_cases vw : v = w
      · simpa [update, vw] using yes
      · simp [update, vw, p.blank v (by omega)] at yes
    · intro yes
      have eq : B w = update w := keep w (show w.length < k by omega)
      exact ⟨w, by simpa [x] using len, by simp [eq, update, yes]⟩
  change slice B x ↔ m.eval B x [] ≠ some true
  rw [fresh, same]
  exact decide_eq_true_iff

end Complexity
