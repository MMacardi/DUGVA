"""Scene geometry and asset conversion tests; no Gazebo/network required."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_tracking_scene.py"
spec = importlib.util.spec_from_file_location("prepare_tracking_scene", SCRIPT)
scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene)


class TrackingSceneTests(unittest.TestCase):
    def test_world_layout_preserves_px4_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "default.sdf"
            base.write_text('<sdf version="1.9"><world name="default">'
                            '<gravity>0 0 -9.8</gravity><spherical_coordinates>'
                            '<latitude_deg>47.397</latitude_deg></spherical_coordinates>'
                            '<plugin name="physics" filename="physics"/>'
                            '<model name="old_ground"/></world></sdf>')
            model = ET.fromstring('<model name="original"><link name="body"/></model>')
            actor = ET.fromstring('<actor name="original"><animation name="walking"/>'
                                  '<script><trajectory id="0" type="old"/></script></actor>')
            world = scene.build_world(base, {
                "prius": model, "evata": model, "walker": actor,
            }).getroot().find("world")
        self.assertEqual(world.get("name"), scene.WORLD_NAME)
        self.assertEqual(world.findtext("gravity"), "0 0 -9.8")
        self.assertIsNotNone(world.find("spherical_coordinates"))
        self.assertIsNotNone(world.find("plugin"))
        names = [item.get("name") for item in world if item.tag in {"model", "actor"}]
        self.assertEqual(len(names), len(set(names)))
        self.assertNotIn("old_ground", names)
        for prefix, expected in [("car_", 6), ("woman_", 0), ("walker_", 2), ("building_", 6)]:
            self.assertEqual(sum(name.startswith(prefix) for name in names), expected)
        self.assertEqual(model.get("name"), "original")
        for item in world.findall("model"):
            self.assertEqual(item.findtext("static"), "true")
        for actor in world.findall("actor"):
            points = actor.findall("script/trajectory/waypoint")
            times = [float(point.findtext("time")) for point in points]
            self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
            start = [float(v) for v in points[0].findtext("pose").split()]
            end = [float(v) for v in points[-1].findtext("pose").split()]
            for a, b in zip(start[:3], end[:3]):
                self.assertAlmostEqual(a, b, places=4)
            for point in points:
                x, y, *_ = map(float, point.findtext("pose").split())
                self.assertTrue(-30 <= x <= 14 and 16.5 <= y <= 21.5)

    def test_asset_cleanup_preserves_source_and_resolves_meshes(self):
        with tempfile.TemporaryDirectory(prefix="scene with spaces ") as folder:
            path = Path(folder)
            (path / "meshes").mkdir()
            (path / "meshes/body.dae").touch()
            original = '<sdf><model name="car"><plugin name="old" filename="legacy"/>'
            original += '<link name="body"><sensor name="camera" type="camera"/>'
            original += '<visual name="v"><geometry><mesh>'
            original += '<uri>model://Car/meshes/body.dae</uri>'
            original += '</mesh></geometry></visual></link></model></sdf>'
            sdf = path / "model.sdf"
            sdf.write_text(original)
            model = scene.load_asset(sdf)
            self.assertIsNone(model.find(".//plugin"))
            self.assertIsNone(model.find(".//sensor"))
            self.assertEqual(Path(model.findtext(".//uri")), path / "meshes/body.dae")
            self.assertEqual(sdf.read_text(), original)

    def test_cache_lookup_matches_owner_and_latest_numeric_version(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            for owner, version in [("OpenRobotics", "2"), ("openrobotics", "10"), ("other", "99")]:
                directory = cache / "fuel.gazebosim.org" / owner / "models" / "prius hybrid" / version
                directory.mkdir(parents=True)
                (directory / "model.config").write_text('<model><sdf>model.sdf</sdf></model>')
                (directory / "model.sdf").touch()
            result = scene.find_cached_model([cache], "OpenRobotics", "Prius Hybrid")
            self.assertEqual(result.parent.name, "10")
            self.assertIsNone(scene.find_cached_model([cache], "akf", "Evata"))

    def test_missing_mesh_is_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.sdf"
            path.write_text('<sdf><model name="broken"><link name="l"><visual name="v">'
                            '<geometry><mesh><uri>meshes/missing.dae</uri></mesh></geometry>'
                            '</visual></link></model></sdf>')
            with self.assertRaises(FileNotFoundError):
                scene.load_asset(path)

    def test_local_archive_nested_directory_and_custom_sdf_name(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "evata" / "archive" / "1"
            model.mkdir(parents=True)
            (model / "model.config").write_text('<model><sdf>vehicle.sdf</sdf></model>')
            (model / "vehicle.sdf").touch()
            self.assertEqual(scene.find_local_model(root, "Evata"), (model / "vehicle.sdf").resolve())
            with self.assertRaises(FileNotFoundError):
                scene.find_local_model(root, "Walking actor")

    def test_local_models_reject_ambiguous_versions_and_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for version in ("1", "2"):
                directory = root / "Evata" / version
                directory.mkdir(parents=True)
                (directory / "model.sdf").touch()
            with self.assertRaises(ValueError):
                scene.find_local_model(root, "Evata")
            (root / "Evata/model.config").write_text('<model><sdf>../outside.sdf</sdf></model>')
            with self.assertRaises(ValueError):
                scene.find_local_model(root, "Evata")

    def test_classic_grey_material_is_converted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.sdf"
            path.write_text('<sdf><model name="car"><link name="body"><visual name="v">'
                            '<material><script><name>Gazebo/Grey</name>'
                            '<uri>file://media/materials/scripts/gazebo.material</uri>'
                            '</script></material></visual></link></model></sdf>')
            model = scene.load_asset(path)
            self.assertIsNone(model.find(".//material/script"))
            self.assertEqual(model.findtext(".//material/diffuse"), "0.5 0.5 0.5 1")
            self.assertIn("Gazebo/Grey", path.read_text())

    def test_local_mode_builds_without_network_and_keeps_existing_world(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            px4 = root / "PX4"
            worlds = px4 / "Tools/simulation/gz/worlds"
            worlds.mkdir(parents=True)
            (worlds / "default.sdf").write_text('<sdf version="1.9"><world name="default"/></sdf>')
            for key, (_, name) in scene.ASSETS.items():
                directory = root / "Models" / name
                directory.mkdir(parents=True)
                xml = ('<actor name="actor"><animation name="walking"/></actor>' if key == "walker"
                       else '<model name="car"><link name="body"/></model>')
                (directory / "model.sdf").write_text(f'<sdf version="1.6">{xml}</sdf>')
            args = ["--px4", str(px4), "--models-dir", str(root / "Models")]
            with patch.object(scene.sys, "platform", "linux"), patch.object(scene.subprocess, "run") as run:
                self.assertEqual(scene.main(args), 0)
                run.assert_not_called()
                output = worlds / f"{scene.WORLD_NAME}.sdf"
                original = output.read_bytes()
                with self.assertRaises(SystemExit):
                    scene.main(args)
                self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
