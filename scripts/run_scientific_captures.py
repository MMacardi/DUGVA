"""Predeclared paired legacy/physical magnetic sensor captures, no PX4 edits."""
import json
from pathlib import Path
import types
import yaml
from dataset_generator import runner
from scripts.test_orientation_magnetic_field import MagneticRecorder
from scripts.diagnose_gazebo_orientation import analyze


def main(root):
    root.mkdir(parents=True,exist_ok=False)
    (root/'capture_script.py').write_bytes(Path(__file__).read_bytes())
    runner.Recorder=MagneticRecorder
    results=[]
    for seed,mode in ((101,'px4_wmm_physical'),(101,'legacy'),(202,'legacy'),(202,'px4_wmm_physical')):
        label=f'{mode}_{seed}'
        suite=yaml.safe_load(Path('configs/dataset_suite.yaml').read_text())
        suite.update(seed=seed,duration_s=20,wall_timeout_s=600,magnetic_model=mode)
        suite['scenarios']=[s for s in suite['scenarios'] if s['id']=='06']
        path=root/(label+'.yaml'); path.write_text(yaml.safe_dump(suite))
        print('START '+label,flush=True)
        result=runner.run(types.SimpleNamespace(suite=path,seed=None,smoke=False,
             wall_timeout=None,px4_root=None,profile='low',scenario=None,output=root/label,resume=False))
        entry=dict(seed=seed,magnetic_model=mode,result=result)
        if result==0:
            entry['orientation']=analyze(root/label/'06/attempt_001',root/(label+'_analysis'))
        results.append(entry); (root/'capture_results.json').write_text(json.dumps(results,indent=2))
        if result: raise RuntimeError('Invalid capture retained; inspect before continuing')


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
