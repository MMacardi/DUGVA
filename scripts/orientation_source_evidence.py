"""Snapshot installed sources and independently evaluate PX4 WMM tables."""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil


def run(output):
    output.mkdir(exist_ok=False)
    px4 = Path('/home/dias/PX4-Autopilot')
    sources = {
        'GZBridge.cpp': px4/'src/modules/simulation/gz_bridge/GZBridge.cpp',
        'geo_mag_declination.cpp': px4/'src/lib/world_magnetic_model/geo_mag_declination.cpp',
        'geo_magnetic_tables.hpp': px4/'src/lib/world_magnetic_model/geo_magnetic_tables.hpp',
        'px4_default_world.sdf': px4/'Tools/simulation/gz/worlds/default.sdf',
        'sdf_world_schema.sdf': Path('/usr/share/sdformat14/1.9/world.sdf'),
        'ODOMETRY.hpp': px4/'src/modules/mavlink/streams/ODOMETRY.hpp',
        'EKF2.cpp': px4/'src/modules/ekf2/EKF2.cpp',
        'scene.py': Path('src/dataset_generator/scene.py'),
        'flight.py': Path('src/dataset_generator/flight.py'),
        'alignment.py': Path('src/dataset_generator/alignment.py'),
        'geolocation_experiment.py': Path('src/dataset_generator/geolocation_experiment.py'),
    }
    hashes = {}
    for name, source in sources.items():
        shutil.copyfile(source, output/name)
        hashes[name] = dict(source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    text = sources['geo_magnetic_tables.hpp'].read_text()
    lat, lon = 47.397742, 8.545594
    def lookup(name, scale_name):
        section = text.split(name+'[19][37]')[1].split('};')[0]
        rows = re.findall(r'/\* LAT:.*?\*/\s*\{([^}]+)\}', section)
        table = [[int(v) for v in re.findall(r'-?\d+', row)] for row in rows]
        if len(table) != 19 or any(len(row) != 37 for row in table):
            raise ValueError('Unexpected WMM table layout')
        i, j = math.floor((lat+90)/10), math.floor((lon+180)/10)
        a, b = (lat+90)/10-i, (lon+180)/10-j
        value = ((1-a)*((1-b)*table[i][j]+b*table[i][j+1])
                 + a*((1-b)*table[i+1][j]+b*table[i+1][j+1]))
        scale = float(re.search(scale_name+r'\s*=\s*([\d.eE+-]+)', text).group(1))
        return value*scale
    decl = lookup('declination_table','WMM_DECLINATION_SCALE_TO_DEGREES')
    incl = lookup('inclination_table','WMM_INCLINATION_SCALE_TO_DEGREES')
    strength = lookup('totalintensity_table','WMM_TOTALINTENSITY_SCALE_TO_NANOTESLA')*1e-9
    # Physical ENU vector at the declared geographic origin; not fitted to target errors.
    d, inc = math.radians(decl), math.radians(incl)
    field = [strength*math.cos(inc)*math.sin(d),
             strength*math.cos(inc)*math.cos(d), -strength*math.sin(inc)]
    result = dict(sources=hashes, latitude=lat, longitude=lon,
                  px4_wmm_declination_deg=decl, px4_wmm_inclination_deg=incl,
                  px4_wmm_strength_tesla=strength, physical_enu_field_tesla=field,
                  sdf_default_field_tesla=[5.5645e-6,22.8758e-6,-42.3884e-6],
                  sdf_default_declination_deg=math.degrees(math.atan2(5.5645,22.8758)),
                  note='Magnetic sensor/bridge conventions must be checked before interpreting the physical vector as a correction.')
    (output/'evidence.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    import sys
    run(Path(sys.argv[1]))
