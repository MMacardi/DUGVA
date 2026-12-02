"""Build a fresh scene for the static renderer diagnostic."""
import argparse
from pathlib import Path
import yaml
from dataset_generator.scene import build
p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--scenario',default='04'); p.add_argument('--plugin',type=Path,required=True); args=p.parse_args()
suite=yaml.safe_load(Path('configs/dataset_suite.yaml').read_text())
scenario=next(s for s in suite['scenarios'] if s['id']==args.scenario)
args.output.mkdir(parents=True,exist_ok=False)
print(build(args.output,scenario,suite['profiles']['low'],suite,args.plugin.resolve()))
