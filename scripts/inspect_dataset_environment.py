"""Read-only inspection of local simulator dependencies."""
from pathlib import Path
import importlib
import subprocess
import zipfile

for name in ('cv2', 'numpy', 'pymavlink', 'gz.transport13', 'gz.msgs10.image_pb2', 'yaml'):
    try:
        m = importlib.import_module(name)
        print(name, getattr(m, '__version__', 'available'))
    except Exception as e:
        print(name, str(e))
root = Path('/home/dias/PX4-Autopilot')
for path, needles in [
    (root/'src/modules/simulation/gz_bridge/GZBridge.cpp', ('clock', 'time_usec', 'set_absolute')),
    (Path.home()/'.gz/rendering/ogre2.log', ('GL_RENDERER', 'GL_VENDOR', 'llvmpipe')),
]:
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if any(n in line for n in needles):
            print(path.name, i, line)
asset = Path.home()/'.gz/fuel/fuel.gazebosim.org/openrobotics/models/prius%20hybrid'
for path in asset.rglob('*'):
    if path.is_file() and path.suffix in ('.config', '.sdf', '.txt'):
        print(path, path.read_text()[:14000])
print(subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout)
