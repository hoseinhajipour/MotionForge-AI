"""Export dynamic-length CPU inference and check numerical parity."""
from pathlib import Path
import json
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper
import onnxruntime as ort

from motionforge import CANONICAL_JOINTS, MotionModel, features


def export(folder):
    net = MotionModel(folder/"motion_model.npz")
    tensors = [numpy_helper.from_array(a, name) for name,a in net.weights.items()]
    tensors.extend([numpy_helper.from_array(np.array(x,np.float32),k)
                    for k,x in [("low",-np.pi),("high",np.pi)]])
    tensors.append(numpy_helper.from_array(np.array([165,3],np.int64), "sizes"))
    tensors.append(numpy_helper.from_array(np.array([-1,55,3],np.int64), "shape"))
    nodes = [
        h.make_node("Gemm",["features","w1","b1"],["z"]),
        h.make_node("Tanh",["z"],["hidden"]),
        h.make_node("Gemm",["hidden","w2","b2"],["out"]),
        h.make_node("Mul",["out","target_scale"],["scaled"]),
        h.make_node("Add",["scaled","target_mean"],["values"]),
        h.make_node("Split",["values","sizes"],["angles","root_translation"],axis=1),
        h.make_node("Clip",["angles","low","high"],["bounded"]),
        h.make_node("Reshape",["bounded","shape"],["rotations_xyz"]),
    ]
    info = h.make_tensor_value_info
    graph = h.make_graph(nodes,"MotionForge",
        [info("features",T.FLOAT,["frames",105])],
        [info("rotations_xyz",T.FLOAT,["frames",55,3]),info("root_translation",T.FLOAT,["frames",3])],
        initializer=tensors)
    model = h.make_model(graph, producer_name="MotionForge", opset_imports=[h.make_opsetid("",17)])
    model.ir_version = 8
    h.set_model_props(model, {"skeleton":json.dumps(CANONICAL_JOINTS), "root_units":"meters",
                               "rotation":"local intrinsic XYZ radians", "tokenizer":str(net.version)})
    onnx.checker.check_model(model)
    path = folder/"motion.onnx"
    onnx.save(model,path)
    session = ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    worst = 0.
    for prompt,n in [("walk",1),("jump",64),("sit down",120),("dance",301),("run fast",7200)]:
        x = features(prompt,n,net.version)
        pred = session.run(None,{"features":x})
        ref = net.generate(prompt,n/120,120)
        for actual,key in zip(pred,["rotations_xyz","root_translation"]):
            worst = max(worst,float(np.max(np.abs(actual-ref[key]))))
            np.testing.assert_allclose(actual,ref[key],atol=2e-5,rtol=1e-5)
    print("Maximum absolute deviation",worst)
    np.savez(folder/"example.npz", features=features("walk",120,net.version),
             **net.generate("walk"))
    return worst


if __name__ == "__main__":
    export(Path("storage/portable"))

