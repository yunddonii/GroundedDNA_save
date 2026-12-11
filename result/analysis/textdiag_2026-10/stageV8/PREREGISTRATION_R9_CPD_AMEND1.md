# PREREGISTRATION_R9_CPD — Amendment 1 (2026-11-24 17:38 KST; before any R9 smoke or cell; wording of §1 only, nothing else changed)

Source: supervision audit_R9_CPD_scoped_clearance_20261124.txt item 3. The original file (7469262f) is kept unchanged.

§1 said the plan "is trained by the Wasserstein term alone". Narrowed statement:
- The flag cuts the gradient through the plan P where the local pooling uses it (numerator and denominator of the pooled token).
- The pooled visual values keep their gradient. The original local_routing_matrix, ot_cost and the Wasserstein path are kept, and so are the
  student's plan / anchor distillation terms. The shared adapter also receives gradient through its other paths.
- So the plan is not frozen, and it is not true that every routing-related parameter is trained by the Wasserstein term only.
- With the same parameter state the forward is the same; after training, parameters and plans can differ from CURRENT's.
