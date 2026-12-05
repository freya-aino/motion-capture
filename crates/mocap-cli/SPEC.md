# mocap-cli

Status: draft · Owner: freya · Last revised: 2026-11-06

Developer CLI over all crates: `train`, `eval`, `export`, `record`, `replay`, `bench` (including `bench --mode live`, the budget benchmark), `check-config`. Subcommands land with their milestones ([roadmap](../../docs/roadmap.md)). No logic beyond argument parsing and wiring; training behaviour is specified in [mocap-train](../mocap-train/SPEC.md) and [mocap-burn](../mocap-burn/SPEC.md).
