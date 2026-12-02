"""Archive version-matched upstream sources and evaluate the Gazebo magnetic tables."""
import hashlib
import json
from pathlib import Path
import re
import urllib.request


def main(root):
    output = root/'gazebo_magnetometer_sources'
    output.mkdir(exist_ok=False)
    urls = {
      'Magnetometer.cc': 'https://raw.githubusercontent.com/gazebosim/gz-sim/gz-sim8_8.15.0/src/systems/magnetometer/Magnetometer.cc',
      'MagnetometerSensor.cc': 'https://raw.githubusercontent.com/gazebosim/gz-sensors/gz-sensors8_8.2.2/src/MagnetometerSensor.cc'}
    sources = {}
    for name,url in urls.items():
        data = urllib.request.urlopen(url,timeout=30).read()
        (output/name).write_bytes(data)
        sources[name] = dict(url=url,sha256=hashlib.sha256(data).hexdigest())
    text = (output/'Magnetometer.cc').read_text()
    lat,lon = 47.397742,8.545594
    def lookup(name):
        section = text.split(name+'[13][37]')[1].split('};')[0]
        rows = re.findall(r'\{\s*((?:-?\d+\s*,?\s*)+)\}',section)
        table = [[int(v) for v in re.findall(r'-?\d+',r)] for r in rows]
        if len(table)!=13 or any(len(r)!=37 for r in table): raise ValueError('Unexpected Gazebo table layout')
        i,j = int(lat/10)+6,int(lon/10)+18
        a,b = lat/10-int(lat/10),lon/10-int(lon/10)
        return (1-a)*((1-b)*table[i][j]+b*table[i][j+1])+a*((1-b)*table[i+1][j]+b*table[i+1][j+1])
    decl=lookup('declination_table')
    evidence=json.loads((root/'source_evidence/evidence.json').read_text())
    report=dict(sources=sources, installed_package_versions=dict(libgz_sim8='8.15.0-1~noble',libgz_sensors8='8.2.2-1~noble'),
                gz_declination_deg=decl,gz_inclination_deg=lookup('inclination_table'),
                gz_strength_gauss=.01*lookup('strength_table'),
                px4_wmm_declination_deg=evidence['px4_wmm_declination_deg'],
                predicted_level_heading_discrepancy_magnitude_deg=decl+evidence['px4_wmm_declination_deg'],
                observations=['Version-matched source overwrites world magnetic field on every update using its own geographic tables.',
                              'Default plugin uses gauss and numerical NED world field; installed PX4 bridge applies [-y,-x,z].',
                              'For level north-facing body this composition reverses declination sign relative to a physical ENU field.',
                              'Source-based prediction agrees approximately with live residuals; full fix and independent validation remain pending.'])
    (output/'model_comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    import sys
    main(Path(sys.argv[1]))
