"""Render a static preview using an owned Gazebo process, without flight control."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid
import xml.etree.ElementTree as E
import cv2
import numpy as np

p=argparse.ArgumentParser(); p.add_argument('--world',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--renderer',default='ogre2'); p.add_argument('--d3d12',action='store_true'); p.add_argument('--altitude',type=float,default=30); p.add_argument('--primitive',action='store_true'); p.add_argument('--flat-material',action='store_true'); p.add_argument('--import-material',action='store_true'); args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
os.environ['GZ_PARTITION']='probe_'+uuid.uuid4().hex
os.environ['GZ_SIM_RESOURCE_PATH']='/home/dias/PX4-Autopilot/Tools/simulation/gz/models'
if args.d3d12:
    os.environ['GALLIUM_DRIVER']='d3d12'; os.environ['MESA_D3D12_DEFAULT_ADAPTER_NAME']='NVIDIA'
    os.environ['LD_LIBRARY_PATH']='/usr/lib/wsl/lib:'+os.environ.get('LD_LIBRARY_PATH','')
tree=E.parse(args.world); world=tree.getroot().find('world')
for plugin in list(world.findall('plugin')):
    if plugin.get('name')=='DatasetSystem': world.remove(plugin)
    elif plugin.get('name')=='gz::sim::systems::Sensors': plugin.find('render_engine').text=args.renderer
uav=world.find("model[@name='dataset_uav']"); uav.find('pose').text=f'0 0 {args.altitude} 0 0 1.5707963267948966'; E.SubElement(uav,'static').text='true'
if args.primitive or args.flat_material:
    for model in world.findall('model'):
        if not model.get('name','').startswith('car_'): continue
        visual=model.find('link/visual'); visual.remove(visual.find('material'))
        if args.primitive:
            visual.remove(visual.find('geometry'))
            E.SubElement(E.SubElement(E.SubElement(visual,'geometry'),'box'),'size').text='4.4 1.8 1.45'
            E.SubElement(visual,'pose').text='0 0 .75 0 0 0'
        material=E.SubElement(visual,'material'); E.SubElement(material,'diffuse').text='1 0 0 1'; E.SubElement(material,'ambient').text='1 0 0 1'
if args.import_material:
    for model in world.findall('model'):
        if model.get('name','').startswith('car_'):
            visual=model.find('link/visual'); visual.remove(visual.find('material'))
world_path=args.output.resolve()/'world.sdf'; tree.write(world_path)
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image,PixelFormatType
node=Node(); images=[]
def on_image(msg):
    channels=3; step=msg.step or msg.width*channels
    raw=np.frombuffer(msg.data,np.uint8).reshape(msg.height,step)[:,:msg.width*channels].reshape(msg.height,msg.width,3)
    images.append(cv2.cvtColor(raw,cv2.COLOR_RGB2BGR).copy())
log=(args.output/'gazebo.log').open('w')
proc=subprocess.Popen(['gz','sim','-r','-s',str(world_path)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
try:
    deadline=time.monotonic()+90; subscribed=False
    while time.monotonic()<deadline and proc.poll() is None:
        if not subscribed:
            topics=[t for t in node.topic_list() if t.endswith('/image')]
            if len(topics)==1: subscribed=node.subscribe(Image,topics[0],on_image)
        if len(images)>=3:
            cv2.imwrite(str(args.output/'preview.png'),images[-1]); print('Preview saved',args.output,flush=True); break
        time.sleep(.1)
    else: print('No image received',flush=True)
finally:
    try: os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError: pass
    try: proc.wait(timeout=8)
    except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
    log.close()
    render=Path.home()/f'.gz/rendering/{args.renderer}.log'
    if render.exists():
        (args.output/'renderer.log').write_text(render.read_text(errors='replace'))
        print('\n'.join(s for s in render.read_text(errors='replace').splitlines() if 'GL_RENDERER' in s or 'GL_VENDOR' in s))
