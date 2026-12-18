"""Build and exercise the standalone Gen 4 runtime in an empty directory."""
from pathlib import Path
import sys,subprocess,tempfile,zipfile

demo = """import argparse,numpy as np
from pathlib import Path
from motionforge.gen4 import Gen4
from motionforge.skeleton import CANONICAL_JOINTS
parser=argparse.ArgumentParser()
parser.add_argument("prompt",nargs="?",default="walk for 2 seconds then wave for 3 seconds")
parser.add_argument("--duration",type=float,default=5)
parser.add_argument("--seed",type=int,default=0)
args=parser.parse_args()
model=Gen4(Path(__file__).with_name("gen4.npz"))
body,root,plan=model.generate(args.prompt,args.duration,30,args.seed)
np.savez_compressed("motion.npz",body_rotations=body,root_translation=root,canonical_joints=CANONICAL_JOINTS,fps=30)
print(plan,body.shape)
"""
check = """import sys,numpy as np
from motionforge.gen4 import Gen4
def guard(event,args):
    if event=='open' and str(args[0]).endswith(('.db','.npz','.glb','.fbx','.onnx')) and str(args[0])!='gen4.npz':
        raise RuntimeError(args[0])
sys.addaudithook(guard)
m=Gen4('gen4.npz')
assert len(m.catalog)==2318
for i in range(len(m.catalog)):
    b,r=m.decode(i)
    assert b.shape==(64,55,3) and np.isfinite(b).all() and np.isfinite(r).all()
for prompt in ('walk','wave','jump','walk for 2 seconds then wave for 3 seconds'):
    b,r,p=m.generate(prompt,5,30)
    assert len(b)==len(r)==150 and np.isfinite(b).all() and np.ptp(b,axis=0).max()>.1
    print(p)
print('OK',len(m.catalog),len(m.groups))
"""
out=Path('storage/Gen4-Standalone.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    z.write('storage/local_model/gen4.npz','gen4.npz')
    for name in ('core','skeleton','gen4'):
        z.write('motionforge/'+name+'.py')
    z.writestr('motionforge/__init__.py','')
    z.writestr('generate.py',demo)
    z.writestr('requirements.txt','numpy>=1.26\nscipy>=1.13\n')
    z.writestr('README.txt','Install with python -m pip install -r requirements.txt\nRun python generate.py "walk then wave" --duration 5\nOutput motion.npz contains bind-relative XYZ radians for 55 joints and root positions in metres at 30 fps. A rig is needed for 3D playback.\n')
with tempfile.TemporaryDirectory() as temp:
    with zipfile.ZipFile(out) as z:z.extractall(temp)
    subprocess.run([sys.executable,'-I','-c','import sys;sys.path.insert(0,".");'+check],cwd=temp,check=True)
    subprocess.run([sys.executable,'generate.py'],cwd=temp,check=True)
