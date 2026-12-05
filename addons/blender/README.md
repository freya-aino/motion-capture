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

`tests/test_headless_blender.py` holds the SPEC's scripted `blender -b` session. It **skips**
unless a Blender satisfying `blender_manifest.toml`'s `blender_version_min` is available along
with `MOCAP_DAEMON_BIN` and `MOCAP_TEST_TAKE`; the skip prints its reason.

## Layout

| Module | `bpy`? | What it is |
| --- | --- | --- |
| `cbor.py` | no | Minimal RFC 8949 codec for the protocol's subset |
| `wire.py` | no | The 4-byte little-endian length framing from `mocap-core` |
| `protocol.py` | no | The message vocabulary, in serde's externally tagged shapes |
| `client.py` | no | Socket transport, handshake, worker thread, queue |
| `convert.py` | no | The single home of the Y-up/Z-up and unit conversion |
| `faceit.py` | no | ARKit-52 / Faceit shape-key name matching |
| `runtime.py` | no | Process-wide connection state and the main-thread pump |
| `ui/` | yes | Properties, operators and the SPEC's eleven panels |

`mocap_blender/__init__.py` imports `ui` only inside `register()`, so every other module is
importable — and testable — without Blender.
