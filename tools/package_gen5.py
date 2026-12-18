import tempfile,zipfile,subprocess,sys
from pathlib import Path
demo="""import argparse
from pathlib import Path
import numpy as np
from gen5 import Gen5,Gen5Library
from skeleton import CANONICAL_JOINTS
p=argparse.ArgumentParser()
p.add_argument('text',nargs='?',default='walk while waving')
p.add_argument('--seed',type=int,default=5)
p.add_argument('--seconds',type=float,default=4)
a=p.parse_args()
weights=Path(__file__).with_name('gen5.npz')
net=Gen5(weights)
try:
    b,r,plan=net.generate(a.text,a.seconds,30,a.seed)
except ValueError:
    adapter=Path(__file__).with_name('gen5_library.npz')
    if not adapter.is_file(): raise
    b,r,plan=Gen5Library(adapter).generate(a.text,a.seconds,30,a.seed)
np.savez_compressed('motion.npz',body_rotations=b,root_translation=r,fps=30,canonical_joints=CANONICAL_JOINTS)
print(plan,b.shape)
"""
check="""from gen5 import Gen5,BASE,GEST,parse
from pathlib import Path
import numpy as np,sys
def guard(event,args):
    if event=='open' and str(args[0]).endswith(('.npz','.db','.fbx','.glb')) and Path(args[0]).name not in ('gen5.npz','gen5_library.npz'):
        raise RuntimeError(args[0])
sys.addaudithook(guard)
net=Gen5('gen5.npz')
for a,text in zip(BASE,['stand','walk','walk backward','walk left','walk right','crouch','run','jump']):
    for g,gesture in zip(GEST,['','waving','saluting','cheering','clapping','waving with both hands']):
        prompt=text+' while '+gesture
        assert parse(prompt)[:2]==(a,g),prompt
        b,r,_=net.generate(prompt,4,30,5)
        assert b.shape==(120,55,3) and np.isfinite(b).all() and np.isfinite(r).all()
assert parse('عقب برو و سلام نظامی بده')[:2]==('backward','salute')
print('48 combinations OK')
"""
out=Path('storage/Gen5-Standalone.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    z.write('storage/local_model/gen5.npz','gen5.npz')
    adapter=Path('storage/local_model/gen5_library.npz')
    if adapter.is_file():z.write(adapter,'gen5_library.npz')
    for s in ('gen5','skeleton'):z.write('motionforge/'+s+'.py',s+'.py')
    z.writestr('generate.py',demo)
    z.writestr('requirements.txt','numpy>=1.26\nscipy>=1.13\n')
    z.write('docs/gen5.md','README.md')
with tempfile.TemporaryDirectory() as temp:
    with zipfile.ZipFile(out) as z:z.extractall(temp)
    subprocess.run([sys.executable,'-I','-c','import sys;sys.path.insert(0,".");'+check],cwd=temp,check=True)
    subprocess.run([sys.executable,'generate.py'],cwd=temp,check=True)
