import Std

/-!
A finite program on a finite number of binary stacks. Initially stacks 0 and 1
contain the input and witness, respectively. No instruction computes on a
whole stack, except for the optional oracle query. Each instruction costs one
step. Stack indices, branch targets and literals are constants of the program.
-/
namespace Complexity

abbrev Word := List Bool
abbrev Language := Word → Prop
abbrev Oracle := Word → Bool

def emptyOracle : Oracle := fun _ => false

inductive Instr where
  | stop (answer : Bool)
  | push (stack : Nat) (bit : Bool) (next : Nat)
  | pop (stack empty onZero onOne : Nat)
  | ask (stack yes no : Nat)
  deriving DecidableEq, Repr

abbrev Program := List Instr

structure State where
  pc : Nat
  tape : Nat → Word

def start (input witness : Word) : State :=
  ⟨0, fun i => if i = 0 then input else if i = 1 then witness else []⟩

def State.put (s : State) (i : Nat) (w : Word) (pc : Nat) : State :=
  ⟨pc, fun j => if j = i then w else s.tape j⟩

inductive Step where
  | halt (answer : Bool)
  | move (s : State)
  | query (word : Word) (yes no : State)

def step (p : Program) (s : State) : Step :=
  match p[s.pc]?.getD (.stop false) with
  | .stop b => .halt b
  | .push i b pc => .move (s.put i (b :: s.tape i) pc)
  | .pop i e z o =>
    match s.tape i with
    | [] => .move {s with pc := e}
    | b :: l => .move (s.put i l (if b then o else z))
  | .ask i y n => .query (s.tape i) {s with pc := y} {s with pc := n}

/-- Timeout is distinct from rejection. -/
def run (O : Oracle) (p : Program) : Nat → State → Option Bool
  | 0, _ => none
  | t + 1, s =>
    match step p s with
    | .halt b => some b
    | .move s' => run O p t s'
    | .query q y n => run O p t (if O q then y else n)

theorem run_more (O : Oracle) (p : Program) {t u : Nat} {s : State} {b : Bool}
    (halt : run O p t s = some b) (le : t ≤ u) : run O p u s = some b := by
  induction t generalizing u s with
  | zero => contradiction
  | succ t ih =>
    cases u with
    | zero => omega
    | succ u =>
      simp only [run] at halt ⊢
      cases he : step p s <;> rw [he] at halt
      · exact halt
      · exact ih halt (by omega)
      · exact ih halt (by omega)

structure Machine where
  program : Program
  degree : Nat
  deriving DecidableEq, Repr

/-- Increasing the exponent absorbs arbitrary constant factors for n ≥ 0. -/
def fuel (k n : Nat) : Nat := (n + 2)^k

def Machine.eval (m : Machine) (O : Oracle) (x w : Word) : Option Bool :=
  run O m.program (fuel m.degree x.length) (start x w)

/-- A decider has to halt on every input. -/
def Decides (O : Oracle) (m : Machine) (L : Language) : Prop :=
  ∀ x, ∃ b, m.eval O x [] = some b ∧ (L x ↔ b = true)

def InPRel (O : Oracle) (L : Language) : Prop := ∃ m, Decides O m L

/-- Degree 0 permits exactly the empty witness. The clock depends only on
the instance size. The verifier must halt for every admissible witness. -/
def Verifies (O : Oracle) (v : Machine) (k : Nat) (L : Language) : Prop :=
  ∀ x, (∀ w : Word, w.length < fuel k x.length → ∃ b, v.eval O x w = some b) ∧
    (L x ↔ ∃ w : Word, w.length < fuel k x.length ∧ v.eval O x w = some true)

def InNPRel (O : Oracle) (L : Language) : Prop := ∃ v k, Verifies O v k L

def InP := InPRel emptyOracle
def InNP := InNPRel emptyOracle

def EqualRel (O : Oracle) : Prop := ∀ L, InPRel O L ↔ InNPRel O L

def P_eq_NP : Prop := EqualRel emptyOracle
def P_ne_NP : Prop := ¬ P_eq_NP

end Complexity
