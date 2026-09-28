"""Prepare a Gazebo town using local extracted models or Fuel (run in WSL).

Only generated files are written. PX4's existing worlds and Fuel assets are
never modified. No flight commands are sent; control stays in QGroundControl.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote
import xml.etree.ElementTree as ET


WORLD_NAME = "uav_tracking_city"
# The requested "Prius Hybrid with sensors" includes this exact body model.
# Its additional cameras / sonars are unnecessary for a visual tracking target.
ASSETS = {
    "prius": ("OpenRobotics", "Prius Hybrid"),
    "evata": ("akf", "Evata"),
    "walker": ("chapulina", "Walking actor"),
}


def element(parent, tag, text=None, **attributes):
    result = ET.SubElement(parent, tag, attributes)
    if text is not None:
        result.text = str(text)
    return result


def numbers(values):
    return " ".join(f"{v:g}" for v in values)


def box(world, name, position, size, color, *, collision=False):
    model = element(world, "model", name=name)
    element(model, "static", "true")
    element(model, "pose", numbers((*position, 0, 0, 0)))
    link = element(model, "link", name="body")
    visual = element(link, "visual", name="visual")
    element(element(element(visual, "geometry"), "box"), "size", numbers(size))
    material = element(visual, "material")
    element(material, "ambient", color)
    element(material, "diffuse", color)
    if collision:
        shape = element(link, "collision", name="collision")
        element(element(element(shape, "geometry"), "box"), "size", numbers(size))
    return model


def find_cached_model(cache_roots, owner, name):
    """Fuel layout: cache / server / owner / models / model / version."""
    candidates = []
    for root in cache_roots:
        if not root.is_dir():
            continue
        configs = list(root.glob("*/*/models/*/*/model.config"))
        configs.extend(root.glob("*/*/*/*/model.config"))
        for config in configs:
            version = config.parent
            owner_dir = version.parent.parent
            if owner_dir.name == "models":
                owner_dir = owner_dir.parent
            if (version.parent.name.casefold() == name.casefold()
                    and owner_dir.name.casefold() == owner.casefold()
                    and version.name.isdigit()):
                sdf_name = ET.parse(config).getroot().findtext("sdf", "model.sdf")
                sdf = (version / sdf_name).resolve()
                if not sdf.is_relative_to(version.resolve()):
                    raise ValueError(f"Unsafe model.config path: {config}")
                if sdf.is_file():
                    candidates.append((int(version.name), sdf))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def find_local_model(models_dir, name):
    """Find an extracted archive; reject ambiguous or escaping SDF paths."""
    root = models_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Local models directory does not exist: {root}")
    folders = [p for p in root.iterdir() if p.is_dir() and p.name.casefold() == name.casefold()]
    if len(folders) != 1:
        raise FileNotFoundError(f"Expected one extracted folder {root / name}; no download attempted")
    folder = folders[0].resolve()
    if not folder.is_relative_to(root):
        raise ValueError(f"Model folder escapes models directory: {folder}")
    configs = list(folder.rglob("model.config"))
    candidates = set()
    for config in configs:
        sdf_name = ET.parse(config).getroot().findtext("sdf", "model.sdf").strip()
        sdf = (config.parent / sdf_name).resolve()
        if not sdf.is_relative_to(folder):
            raise ValueError(f"Unsafe model.config path: {config}")
        if not sdf.is_file():
            raise FileNotFoundError(f"SDF referenced by {config} is missing: {sdf}")
        candidates.add(sdf)
    if not configs:
        candidates = {p.resolve() for p in folder.rglob("model.sdf")}
    if len(candidates) != 1:
        raise ValueError(f"Expected one SDF in {folder}, found {len(candidates)}; extract a single model version")
    result = candidates.pop()
    if not result.is_relative_to(folder):
        raise ValueError(f"SDF escapes model directory: {result}")
    return result


def load_asset(path):
    """Inline a visual target, without changing the original cached asset."""
    root = ET.parse(path).getroot()
    source = root.find("model")
    if source is None:
        source = root.find("actor")
    if source is None:
        raise ValueError(f"No model or actor in {path}")
    source = copy.deepcopy(source)
    # Remove controllers and sensors, including legacy Ignition / Classic ones.
    for parent in source.iter():
        for child in list(parent):
            if child.tag in {"plugin", "sensor"}:
                parent.remove(child)
    if source.find(".//include") is not None:
        raise ValueError(f"Unexpected nested include in {path}; resolve it first")
    # These older car models use a Classic material for the steering wheel.
    # Replace the known material in the generated copy, not in the source file.
    for material in source.findall(".//material"):
        script = material.find("script")
        if script is not None and script.findtext("name") == "Gazebo/Grey":
            material.remove(script)
            for tag in ("ambient", "diffuse"):
                if material.find(tag) is None:
                    element(material, tag, "0.5 0.5 0.5 1")
    for node in source.iter():
        if node.tag not in {"uri", "filename"} or not node.text:
            continue
        value = node.text.strip()
        if value.startswith("model://"):
            # These assets refer to resources within their own directory.
            value = value[len("model://"):].split("/", 1)[-1]
        elif "://" in value:
            raise ValueError(f"Unexpected external asset reference: {value}")
        resource = (path.parent / value).resolve()
        if not resource.is_relative_to(path.parent.resolve()):
            raise ValueError(f"Asset resource escapes model directory: {value}")
        if not resource.exists():
            raise FileNotFoundError(f"Missing model resource: {resource}")
        # Absolute filesystem paths work with spaces and keep mesh-relative
        # material/texture resolution in the original Fuel directory.
        node.text = str(resource)
    return source


def place_model(world, source, name, x, y, yaw=0.0):
    model = copy.deepcopy(source)
    model.set("name", name)
    for tag in ("pose", "static"):
        for old in model.findall(tag):
            model.remove(old)
    element(model, "static", "true")
    element(model, "pose", numbers((x, y, 0.03, 0, 0, yaw)))
    world.append(model)


def place_walker(world, source, name, x, y, phase=0.0):
    actor = copy.deepcopy(source)
    actor.set("name", name)
    for tag in ("pose", "script"):
        for old in actor.findall(tag):
            actor.remove(old)
    element(actor, "pose", "0 0 0 0 0 0")
    animation = actor.find("animation")
    if animation is None:
        raise ValueError("Walking actor has no animation")
    script = element(actor, "script")
    element(script, "loop", "true")
    element(script, "auto_start", "true")
    element(script, "delay_start", "0")
    trajectory = element(script, "trajectory", id="0", type=animation.get("name"))
    # Closed, smooth loop entirely on a wide pavement; ~0.8 m/s.
    # The provided walk mesh faces -Y at yaw=0.
    for index in range(33):
        angle = phase + 2 * math.pi * index / 32
        waypoint = element(trajectory, "waypoint")
        element(waypoint, "time", index * 0.75)
        pose = (x + 2.5 * math.cos(angle), y + 1.0 * math.sin(angle), 0.04,
                0, 0, math.atan2(math.cos(angle), -2.5 * math.sin(angle)) + math.pi / 2)
        element(waypoint, "pose", numbers(pose))
    world.append(actor)


def build_world(base_world, assets):
    """Keep PX4 environment settings; replace only scene entities."""
    tree = ET.parse(base_world)
    world = tree.getroot().find("world")
    if world is None:
        raise ValueError("PX4 default.sdf has no world")
    world.set("name", WORLD_NAME)
    for child in list(world):
        if child.tag in {"model", "actor", "include"}:
            world.remove(child)
    # All target surfaces lie at z=0; decorations have no collisions.
    box(world, "ground", (0, 0, -0.1), (120, 120, 0.2), "0.30 0.43 0.26 1", collision=True)
    box(world, "road_east_west", (0, 12, 0.005), (76, 8, 0.01), "0.13 0.14 0.16 1")
    box(world, "road_north_south", (18, 12, 0.011), (8, 76, 0.01), "0.13 0.14 0.16 1")
    for y in (5, 19):
        box(world, f"pavement_{y}", (-8, y, 0.009), (44, 5, 0.01), "0.65 0.63 0.59 1")
    box(world, "parking", (-16, -10, 0.009), (25, 14, 0.01), "0.22 0.24 0.26 1")
    for i, x in enumerate(range(-32, 37, 6)):
        if 12 < x < 24:
            continue
        box(world, f"lane_dash_{i}", (x, 12, 0.025), (2.8, 0.13, 0.01), "0.96 0.88 0.3 1")
    for i, x in enumerate(range(-28, -3, 4)):
        box(world, f"parking_line_{i}", (x, -10, 0.025), (0.1, 6, 0.01), "0.95 0.95 0.95 1")
    for i in range(6):
        box(world, f"crosswalk_{i}", (8, 8.8 + i * 1.25, 0.025), (3, 0.65, 0.01), "0.95 0.95 0.95 1")
    box(world, "landing_pad", (0, 0, 0.015), (5, 5, 0.01), "0.15 0.26 0.35 1")
    for name, x, y, sx, sy in (("h_left", -0.8, 0, 0.2, 2.4),
                                ("h_right", 0.8, 0, 0.2, 2.4),
                                ("h_middle", 0, 0, 1.6, 0.2)):
        box(world, name, (x, y, 0.028), (sx, sy, 0.01), "0.96 0.96 0.96 1")
    buildings = [(-24, 30, 10, 12, 7), (-8, 31, 12, 10, 10),
                 (33, 29, 12, 14, 8), (33, -9, 10, 12, 6),
                 (-23, -26, 12, 10, 5), (-6, -27, 10, 12, 8)]
    for i, (x, y, sx, sy, h) in enumerate(buildings):
        color = ("0.65 0.52 0.39 1", "0.62 0.67 0.73 1", "0.74 0.69 0.58 1")[i % 3]
        box(world, f"building_{i + 1}", (x, y, h / 2), (sx, sy, h), color, collision=True)
    for i, (key, x, y, yaw) in enumerate([
        ("prius", -17, 10, math.pi / 2), ("evata", -5, 14, -math.pi / 2),
        ("prius", 20, 27, 0), ("evata", 16, -7, math.pi),
        ("prius", -22, -10, 0), ("evata", -14, -10, 0),
    ]):
        place_model(world, assets[key], f"car_{i + 1}_{key}", x, y, yaw)
    place_walker(world, assets["walker"], "walker_1", -20, 19)
    place_walker(world, assets["walker"], "walker_2", -5, 19, math.pi)
    ET.indent(tree, space="  ")
    return tree


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--px4", type=Path, default=Path.home() / "PX4-Autopilot")
    parser.add_argument("--models-dir", type=Path,
                        help="Extracted model folders; strictly offline, no Fuel fallback")
    parser.add_argument("--download-timeout", type=float, default=180)
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("Run this command inside Ubuntu/WSL, where PX4 and Gazebo are installed")
    if args.download_timeout <= 0:
        parser.error("--download-timeout must be positive")
    worlds = args.px4.expanduser().resolve() / "Tools/simulation/gz/worlds"
    base = worlds / "default.sdf"
    destination = worlds / f"{WORLD_NAME}.sdf"
    if not base.is_file():
        parser.error(f"PX4 world not found: {base}")
    if destination.exists():
        parser.error(f"Will not overwrite {destination}. Rename it to keep a backup before regenerating.")
    if args.models_dir is None and shutil.which("gz") is None:
        parser.error("gz not found; install Gazebo Harmonic first")
    cache_roots = [Path.home() / ".gz/fuel", Path.home() / ".ignition/fuel"]
    if os.environ.get("GZ_FUEL_CACHE_PATH"):
        cache_roots.insert(0, Path(os.environ["GZ_FUEL_CACHE_PATH"]).expanduser())
    assets = {}
    for key, (owner, name) in ASSETS.items():
        path = (find_local_model(args.models_dir, name) if args.models_dir is not None
                else find_cached_model(cache_roots, owner, name))
        if path is None:
            url = f"https://fuel.gazebosim.org/1.0/{owner}/models/{quote(name, safe='')}"
            print(f"Downloading {name} (timeout {args.download_timeout:g}s)...", flush=True)
            subprocess.run(["gz", "fuel", "download", "-u", url], check=True,
                           timeout=args.download_timeout)
            path = find_cached_model(cache_roots, owner, name)
        if path is None:
            raise FileNotFoundError(f"Downloaded asset not found in Fuel cache: {owner}/{name}")
        print(f"Using {path}", flush=True)
        assets[key] = load_asset(path)
    tree = build_world(base, assets)
    # Exclusive creation protects user worlds even if another process races us.
    with destination.open("xb") as handle:
        tree.write(handle, encoding="utf-8", xml_declaration=True)
    print(f"Created {destination}\n6 cars, 2 walkers, 6 buildings.")
    print("Stop any previous Gazebo/PX4 instance, then run:")
    print(f"cd '{args.px4.expanduser().resolve()}'")
    print(f"PX4_GZ_WORLD={WORLD_NAME} make px4_sitl gz_x500_mono_cam_down")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError) as exc:
        print(f"Scene preparation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
