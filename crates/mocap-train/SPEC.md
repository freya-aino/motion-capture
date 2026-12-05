# mocap-train

Status: draft · Owner: freya · Last revised: 2026-11-06

## Training infrastructure
- Training loop in `mocap-train` using Burn's learner abstractions where suitable, otherwise a custom loop (needed for SAM's two-step closure).
- Checkpointing: best-by-validation-metric plus last; resumable runs (the prototype had this commented out).
- Experiment tracking: structured `tracing` logs plus metrics written to disk (and optionally MLflow-compatible output, since the prototype used MLflow).
- CLI: `mocap train <config.toml>`, `mocap eval`, `mocap export`.


## Distillation
Live student models are trained against Transfer teachers (soft targets, feature matching) with the same loop and checkpoint format. The evaluation harness reports the **Live gap** (student vs teacher on the same data) next to the usual metrics.

## Open questions
- MLflow compatibility worth the effort, or plain metric files only?
