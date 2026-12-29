import Complexity

open Complexity

example : run emptyOracle [.stop true] 0 (start [] []) = none := rfl
example : run emptyOracle [.stop true] 1 (start [] []) = some true := rfl
example : run emptyOracle [.ask 1 1 2, .stop true, .stop false]
    2 (start [] [true]) = some false := rfl
example : run (fun q => q == [true]) [.ask 1 1 2, .stop true, .stop false]
    2 (start [] [true]) = some true := rfl

#print axioms Complexity.run_more
#print axioms Complexity.p_subset_np
#print axioms Complexity.target_iff
#print axioms Complexity.Machine.code_injective
#print axioms Complexity.diagonal_outside
#print axioms Complexity.query_bound
#print axioms Complexity.transcript
#print axioms Complexity.large_length
#print axioms Complexity.unqueried
#print axioms Complexity.slice_eval
#print axioms Complexity.slice_in_np
#print axioms Complexity.extend_against
#print axioms Complexity.limit_agrees
#print axioms Complexity.arbitrarily_late
#print axioms Complexity.Bridges.sliceDefeats
#print axioms Complexity.Bridges.diagonalSuffices
