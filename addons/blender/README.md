# Blender addon

Thin, pure-Python Blender addon for `mocap-daemon`. Design and scope: [SPEC.md](SPEC.md).

Standard library only. No pip dependencies, no native code; everything it needs is what Blender
bundles.

## Tests

One command, plain CPython, stdlib `unittest`, no Blender and no pytest:

```
python3 addons/blender/tests/run_tests.py
```

Add `-v` for per-test output, or name a module or test to narrow it:

```
python3 addons/blender/tests/run_tests.py -v
python3 addons/blender/tests/run_tests.py test_cbor
python3 addons/blender/tests/run_tests.py test_client.Handshake
```

The runner puts `addons/blender` (for `mocap_blender`), `tests` (for the mock daemon) and
`tests/stubs` (for the `bpy` stand-in) on `sys.path`.

Four of the test modules want a real Blender rather than the `bpy` stub, and find it the way
`crates/mocap-io/tests/blender_gltf.rs` does: `MOCAP_BLENDER` names a specific binary,
`MOCAP_BLENDER=skip` disables them, and an absent Blender **skips with a printed reason** so CI
without Blender stays green (`tests/blender_env.py`).

| Test | What it needs Blender for |
| --- | --- |
| `test_headless_blender.py` | The SPEC's scripted `blender -b` session: registers the addon, replays a take fixture through the in-process mock daemon and asserts the poses that land on a real Rigify meta-rig and the Actions, layer partition, shape-key keys, confidence channel and reduced key set a bake writes. Two of its classes also need the built `mocap` binary (`MOCAP_BIN`): one bakes a real `mocap rollout` take through a real `mocap serve`, the other sends that meta-rig's own bones -- rolled -- as the session's character and reads them back out of `DescribeRig`. Skips as well when the installed Blender is older than `blender_manifest.toml`'s `blender_version_min`. |
| `test_rig_baseline.py` | Re-runs `tools/extract_rigify_rest.py` and compares it with the shipped `crates/mocap-rig/data/` baseline, bone by bone. This is the measurement the version pin rests on; it costs a `rigify_generate`, so it is the slow test here. |
| `test_headless_ui.py` | The UI session: registers the addon, runs **every operator** on its refusal and its success path, and calls **every panel's `draw`** with a recording layout checked against real RNA. It also drives the deformation-channel declaration and the proportion fit onto a real armature, converts a real scene camera into `Style::view`, and installs the overlays' draw handlers on the real `SpaceView3D`. `MOCAP_OT_stream`'s modal path, Blender's layout engine and `GPUBatch.draw` stay uncovered -- see `SPEC.md`, "The UI, and what a headless run cannot see". |
| `test_packaging.py` | Builds the extension zip, has Blender validate it, installs it into a throwaway `BLENDER_USER_RESOURCES` directory and checks that it came up enabled, with its operators, its scene properties and its preferences. |

## Layout

| Module | `bpy`? | What it is |
| --- | --- | --- |
| `cbor.py` | no | Minimal RFC 8949 codec for the protocol's subset |
| `wire.py` | no | The 4-byte little-endian length framing from `mocap-core` |
| `protocol.py` | no | The message vocabulary, in serde's externally tagged shapes |
| `client.py` | no | Socket transport, handshake, worker thread, queue |
| `convert.py` | no | The single home of the Y-up/Z-up and unit conversion, of the two camera conventions that cross the same boundary, and of the rest-frame conversion a bone's roll depends on |
| `faceit.py` | no | ARKit-52 / Faceit shape-key name matching |
| `clip.py` | no | The curve set, the four-layer partition and the reduced-key vocabulary, mirroring `mocap-core`'s and `mocap-retarget`'s `clip.rs` |
| `proportions.py` | no | The proportion fit: a ratio per bone group, the character's measured bones against the rest geometry the daemon described |
| `armature.py` | no | The character's own armature, read onto `SessionOptions::target`: every bone's head, rest frame including roll, length, parent index and canonical `like` hint |
| `rigmap.py` | no | Canonical-joint / bone name matching for non-baseline rigs, and the conformance report |
| `calibration.py` | no | The capture system's calibration file, validated, as `PushCalibration` carries it |
| `daemon.py` | no | Launching the daemon as a subprocess: bounded waits, failures as messages |
| `runtime.py` | no | Process-wide connection state and the main-thread pump |
| `ui/` | yes | Properties, preferences, operators and the SPEC's eleven panels plus the conformance report, the proportion fit and the deformation-channel declaration |
| `ui/bake.py` | yes | The bake writer: one Action per layer, each on its own NLA track, keyed on the daemon's reduced key set where it sent one |
| `ui/overlay.py` | yes | The debug overlays: the fused skeleton and the confidence points, their draw handlers, and the one toggle no stream can feed |

`mocap_blender/__init__.py` imports `ui` only inside `register()`, so every other module is
importable — and testable — without Blender.

## Building the extension

```
python3 addons/blender/tools/build_extension.py --output-dir addons/blender/dist --validate
```

Plain CPython; `--validate` is the only part that needs Blender. The manifest's version is the
protocol version it speaks (`<protocol major>.<protocol minor>.<addon revision>`), and the build
refuses to run when the two disagree — see `SPEC.md`, "Packaging and install".
