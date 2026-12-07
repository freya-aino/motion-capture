"""Wiring checks for the UI layer, against the `bpy` stub.

These prove only that `mocap_blender.ui` imports, that `register()`/`unregister()` are balanced,
and that the panel and operator lists are the SPEC's. **No UI behaviour is tested here**: the
stub draws nothing and runs no operator, and Blender's UI cannot be exercised outside Blender.
What each panel draws and what each operator does is `tests/test_headless_ui.py`'s, in a real
`blender -b`.
"""

from __future__ import annotations

import sys
import unittest


def _fresh_import():
    """Import the addon with the stubbed `bpy`, dropping any previously imported ui modules."""
    for name in list(sys.modules):
        if name == "bpy" or name.startswith("mocap_blender"):
            del sys.modules[name]
    import bpy  # the stub, from tests/stubs on sys.path

    bpy.utils.registered.clear()
    import mocap_blender

    return bpy, mocap_blender


class BpyFreeCore(unittest.TestCase):
    def test_the_core_modules_import_without_bpy(self):
        """The whole point of the split: everything but `ui` works outside Blender."""
        saved = sys.modules.pop("bpy", None)
        try:
            for name in list(sys.modules):
                if name.startswith("mocap_blender"):
                    del sys.modules[name]
            sys.modules["bpy"] = None  # any import of bpy now raises
            import mocap_blender
            from mocap_blender import (
                calibration,
                cbor,
                clip,
                client,
                convert,
                daemon,
                faceit,
                protocol,
                rigmap,
                runtime,
                wire,
            )

            self.assertEqual(mocap_blender.PROTOCOL_VERSION, (0, 2))
            for module in (
                cbor,
                wire,
                protocol,
                client,
                convert,
                faceit,
                runtime,
                clip,
                rigmap,
                calibration,
                daemon,
            ):
                self.assertIsNotNone(module)
            with self.assertRaises(ImportError):
                import mocap_blender.ui  # noqa: F401
        finally:
            sys.modules.pop("bpy", None)
            if saved is not None:
                sys.modules["bpy"] = saved
            for name in list(sys.modules):
                if name.startswith("mocap_blender"):
                    del sys.modules[name]


class Registration(unittest.TestCase):
    def setUp(self):
        self.bpy, self.addon = _fresh_import()

    def tearDown(self):
        self.bpy.utils.registered.clear()

    def test_register_then_unregister_is_balanced(self):
        self.addon.register()
        self.assertTrue(self.bpy.utils.registered)
        self.assertTrue(hasattr(self.bpy.types.Scene, "mocap"))
        self.addon.unregister()
        self.assertEqual(self.bpy.utils.registered, [])
        self.assertFalse(hasattr(self.bpy.types.Scene, "mocap"))

    def test_register_registers_properties_operators_and_panels(self):
        from mocap_blender import ui

        self.addon.register()
        self.assertEqual(self.bpy.utils.registered, list(ui.CLASSES))
        names = [c.__name__ for c in ui.CLASSES]
        self.assertIn("MocapSettings", names)
        self.assertEqual(sum(1 for n in names if n.startswith("MOCAP_OT_")), 20)
        self.assertEqual(sum(1 for n in names if n.startswith("MOCAP_PT_")), 14)
        self.assertIn("MocapPreferences", names)
        self.addon.unregister()

    def test_every_panel_has_a_draw_and_a_unique_idname(self):
        """Registration can only check the declarations; `test_headless_ui.py` runs the draws."""
        from mocap_blender.ui import panels

        idnames = [p.bl_idname for p in panels.CLASSES]
        self.assertEqual(len(set(idnames)), len(idnames))
        for panel in panels.CLASSES:
            self.assertTrue(callable(panel.draw), panel.bl_idname)
            parent = getattr(panel, "bl_parent_id", None)
            if parent is not None:
                self.assertIn(parent, idnames, f"{panel.bl_idname} has no parent panel")

    def test_the_panel_list_is_the_spec_list(self):
        from mocap_blender.ui import panels

        self.assertEqual(
            [p.bl_label for p in panels.CLASSES],
            [
                "Connection",
                "Camera setup",
                "Mode",
                "Live capture",
                "Transfer",
                "Takes",
                "Import",
                "Character setup",
                "Conformance",
                "Proportions",
                "Deformation channels",
                "Style",
                "Bake",
                "Debug",
            ],
        )

    def test_every_operator_has_an_idname_and_label(self):
        from mocap_blender.ui import operators

        for op in operators.CLASSES:
            self.assertTrue(op.bl_idname.startswith("mocap."), op.bl_idname)
            self.assertTrue(op.bl_label)

    def test_operator_idnames_are_unique(self):
        from mocap_blender.ui import operators

        idnames = [op.bl_idname for op in operators.CLASSES]
        self.assertEqual(len(set(idnames)), len(idnames))

    def test_registering_twice_is_an_error_the_stub_catches(self):
        self.addon.register()
        with self.assertRaises(RuntimeError):
            self.addon.register()
        self.addon.unregister()


if __name__ == "__main__":
    unittest.main()
