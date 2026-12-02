"""Controlled world-field intervention; leaves shared PX4 and generator unchanged."""
import json
import math
from pathlib import Path
import types
import xml.etree.ElementTree as ET
import yaml

from dataset_generator import runner, scene, flight
from scripts.diagnose_gazebo_orientation import analyze


class MagneticRecorder(runner.Recorder):
    def subscribe(self, timeout=90):
        super().subscribe(timeout)
        from gz.msgs10.magnetometer_pb2 import Magnetometer
        topics = [t for t in self.topics['discovered'] if t.endswith('/magnetometer')]
        if len(topics) != 1: raise RuntimeError('Expected exactly one magnetometer topic')
        self.mag_topic = topics[0]
        self.mag_handle = (self.folder/'magnetometer_raw.jsonl').open('w')
        def callback(msg):
            with self.lock:
                if not self.mag_handle.closed:
                    self.mag_handle.write(json.dumps(dict(timestamp=self.stamp(msg.header.stamp),
                         field_tesla_named_values=[msg.field_tesla.x,msg.field_tesla.y,msg.field_tesla.z]))+'\n')
        self.mag_callback = callback
        if not self.node.subscribe(Magnetometer, self.mag_topic, callback):
            raise RuntimeError('Magnetometer subscription failed')

    def close(self):
        if hasattr(self, 'mag_topic'):
            self.node.unsubscribe(self.mag_topic)
            with self.lock: self.mag_handle.close()
        super().close()


def main(root):
    field = json.loads((root/'source_evidence/evidence.json').read_text())['physical_enu_field_tesla']
    original_build = runner.build
    def build(*args, **kwargs):
        path = original_build(*args, **kwargs)
        tree = ET.parse(path)
        world = tree.getroot().find('world')
        ET.SubElement(world, 'magnetic_field').text = ' '.join(map(str, field))
        tree.write(path, encoding='utf-8', xml_declaration=True)
        return path
    runner.build = build
    runner.Recorder = MagneticRecorder
    (root/'magnetic_intervention_script.py').write_bytes(Path(__file__).read_bytes())
    for mode in ('hover', 'yaw'):
        def route(scenario, t, duration, mode=mode):
            return (0, 0, scenario['altitude_m'],
                    35*math.sin(2*math.pi*t/10) if mode == 'yaw' else 0)
        scene.route = flight.route = route
        suite = yaml.safe_load((root/(mode+'_suite.yaml')).read_text())
        config = root/('wmm_'+mode+'_suite.yaml')
        config.write_text(yaml.safe_dump(suite))
        output = root/('wmm_'+mode)
        result = runner.run(types.SimpleNamespace(suite=config, seed=None, smoke=False,
                            wall_timeout=None, px4_root=None, profile='low', scenario=None,
                            output=output, resume=False))
        if result == 0:
            analyze(output/'01/attempt_001', root/('wmm_'+mode+'_analysis'))
        print('WMM '+mode+' result '+str(result), flush=True)


if __name__ == '__main__':
    import sys
    main(Path(sys.argv[1]))
