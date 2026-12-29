import Lean

/-!
Interactive tactic experiment. A problem supplies a fixed menu of syntax trees.
The client can send a saved-state index and a menu index, never tactic source.
An unsolved session ends in an error. This module is not imported by proofs.
-/

open Lean Meta Elab Tactic

namespace Noema.Probe

private def report (payload : Json) : TacticM Unit := do
  let out ← IO.FS.Handle.mk "/dev/stdout" .append
  out.putStrLn ("NOEMA " ++ payload.compress)
  out.flush

private def snapshot (id : Nat) : TacticM Unit := do
  let goals ← getUnsolvedGoals
  let lines ← goals.mapM fun g => do pure (← Meta.ppGoal g).pretty
  report <| Json.mkObj [("state", toJson id), ("goals", toJson lines)]

private def experiment (menu : Array Syntax) : TacticM Unit := do
  let input ← IO.FS.Handle.mk "/dev/stdin" .read
  let mut states := #[← Tactic.saveState]
  snapshot 0
  for _ in [:4096] do
    let cmd := (← input.getLine).trimAscii.toString
    if cmd.isEmpty || cmd == "stop" then
      throwError "search stopped with an open goal"
    let [a,b] := cmd.splitOn " " | throwError "malformed request"
    let some i := a.toNat? | throwError "invalid state index"
    let some j := b.toNat? | throwError "invalid tactic index"
    let some parent := states[i]? | throwError "unknown state"
    let some tactic := menu[j]? | throwError "unknown tactic"
    parent.restore
    try
      withoutRecover (evalTactic tactic)
      if (← getThe Core.State).messages.hasErrors then
        throwError "tactic produced a diagnostic"
      let goals ← getUnsolvedGoals
      snapshot states.size
      if goals.isEmpty then return
      states := states.push (← Tactic.saveState)
    catch e =>
      let msg ← e.toMessageData.toString
      parent.restore
      report <| Json.mkObj [("error", toJson msg)]
  throwError "experiment budget reached"

elab "noema_probe" count:num "[" tactics:tactic,* "]" : tactic => do
  unless tactics.getElems.size == count.getNat do
    throwError "unexpected tactic menu length"
  experiment (tactics.getElems.map (·.raw))

end Noema.Probe
