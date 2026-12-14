import onnxruntime as ort
import torch

reference = torch.load("artifacts/reference.pt", weights_only=True)
session = ort.InferenceSession("artifacts/model.onnx", providers=["CPUExecutionProvider"])
result = session.run(None, {"features": reference["example"].numpy()})[0]
torch.testing.assert_close(torch.from_numpy(result), reference["expected"], rtol=1e-4, atol=1e-5)
print("ONNX output совпадает с PyTorch в заданном допуске")
