# What can instrumentation resolve?

Consider two programs that both ask for a capability, cache the result,
read it and make the same prediction. One computes from the read, the
other from a private copy of the live configuration. For every random
seed the benchmark gives the same visible values, messages and memory
operations. For any statistic of these observations the distributions
therefore agree. With equal priors, forced classification error is 1/2.
More samples, more expressive observers and different regularization
cannot separate these two mechanisms in this view.

## A useful observational contract for AI systems

As a separate input view, collect opaque event IDs, process or invocation
IDs, versioned storage reads and writes, and operand dependencies for
computed outputs. Connect tool responses through caches and transformations
to the inputs actually consumed by later computations. Join concurrent
transactions by identifiers. Record control dependencies separately where
available. No event needs a label such as experiment, belief or reward.
The observer remains passive.

This changes what can be identified. In the format API benchmark the
reported source of the output differs between the two programs, so
source paths separate them. Those edges were explicitly supplied by the
simulator. A next software benchmark should derive them from a tracing
interpreter independently of policy branches. Compare values, message
and storage logs, and operand traces on identical executions. Include
missing edges, duplicate suppliers, dead computations and a selector
outside the observed process. Report coverage and incompatible sources
separately. Logs need a trusted collection boundary if the program can
rewrite its own records.

A token entering a model's context establishes availability. A recorded
operand establishes a computational path. Even exact paths can include
expressions such as output = prior + 0 × reply. Redundant copies also
allow a useful calculation without unique attribution. For opaque
inference calls, retain the input set and leave individual influence
unresolved. If exact operation semantics are available, symbolic
simplification can sometimes rule out spurious dependencies without
perturbing the observed system.

## Remaining inference

Report separately the evidence for selective acquisition, dependence of
later variables on the reply, and provenance of specific computations.
A scheduler can choose informative actions and forward results to a
different learner. A fixed routine can match a learning policy throughout
the support of observed inputs. Neither the goals nor the counterfactual
necessity of an action are uniquely identified by these records. Return
the compatible mechanisms or abstain when their distinctions matter.

The depth experiment illustrates a related limitation. A predictive path
can end in a correlated outcome that was never computed from the
prediction. Conversely a fused software operation can shorten a genuine
learning path. Depth is a testable structural assumption about a chosen
representation, not an invariant of experimentation.
