"""Export both text-only refinement passes, including motion-token selection."""
import json
from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort
from backend.services.train_gen2 import make_network
from motionforge.gen2 import Gen2, STEPS, ANCHORS
from motionforge import CANONICAL_JOINTS


class Generator(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.k=len(net.weights["centres"])
        self.model=make_network(len(net.vocab),self.k)
        self.model.load_state_dict({k:torch.from_numpy(net.weights[k]) for k in self.model.state_dict()})
        for name in ("scale","mean","bounds"):
            self.register_buffer(name,torch.from_numpy(net.weights[name]))

    def forward(self,text):
        ids=torch.full((1,STEPS),self.k,dtype=torch.long)
        logits,coarse=self.model(text,ids)
        confidence,tokens=torch.softmax(logits,-1).max(dim=-1)
        anchors=confidence.topk(ANCHORS,dim=-1).indices
        hints=ids.scatter(1,anchors,tokens.gather(1,anchors))
        _,fine=self.model(text,hints)
        y=(coarse*.4+fine*.6)*self.scale+self.mean
        angles=y[:,:,:-3].clamp(self.bounds[:,0],self.bounds[:,1])
        return angles.reshape(STEPS,-1,3),y[0,:,-3:]-y[0,0,-3:]


def export():
    torch.set_num_threads(2)
    folder=Path("storage/gen2")
    folder.mkdir(exist_ok=True,parents=True)
    net=Gen2("storage/local_model/gen2.npz")
    output=folder/"gen2.onnx"
    model=Generator(net).eval()
    x=torch.from_numpy(net.text("walk")[None])
    torch.onnx.export(model,x,str(output),opset_version=17,input_names=["text"],output_names=["rotations_xyz","root_translation"],dynamo=False)
    check=onnx.load(output)
    onnx.helper.set_model_props(check,dict(schema="motionforge.masked.v2.2",signature=net.signature,
         vocabulary=json.dumps(net.vocab),joints=json.dumps(CANONICAL_JOINTS),units="XYZ radians, metres"))
    onnx.checker.check_model(check)
    onnx.save(check,output)
    session=ort.InferenceSession(str(output),providers=["CPUExecutionProvider"])
    worst=0.
    for prompt in ["walk","run","dance","jump","walk forward","wave","sit down"]:
        outputs=session.run(None,{"text":net.text(prompt)[None]})
        for a,b in zip(outputs,net.predict(prompt,STEPS)):
            worst=max(worst,float(np.max(np.abs(a-b))))
            np.testing.assert_allclose(a,b,rtol=1e-4,atol=2e-5)
    print("Maximum absolute deviation",worst)
    (folder/"vocabulary.json").write_text(json.dumps(net.vocab,indent=2),encoding="utf-8")


if __name__=="__main__":
    export()

