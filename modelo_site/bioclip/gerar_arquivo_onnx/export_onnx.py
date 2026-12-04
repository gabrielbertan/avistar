# Exporta o BioCLIP fine-tuned para ONNX (+ quantização int8) para rodar no navegador.
# Rode no PC onde você treinou/serve_birds.py funciona, na pasta com:
#   bioclip_birds_trainable.pt  classes.json
# pip install torch open_clip_torch onnx onnxruntime pillow numpy
# IMPORTANTE: precisa de internet na 1ª vez. O .pt guarda só parte dos pesos (os treinados);
# o resto do BioCLIP é baixado do Hugging Face pelo open_clip, igual no serve_birds.py.

import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, open_clip

MODEL_NAME = "hf-hub:imageomics/bioclip"
WEIGHTS = "bioclip_birds_trainable.pt"
CLASSES = json.load(open("classes.json", encoding="utf-8"))
LOGIT_SCALE = 30.0
OUT_FP32, OUT_INT8 = "bioclip_birds.onnx", "bioclip_birds.int8.onnx"

clip_model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME)
SIZE = clip_model.visual.image_size
SIZE = SIZE if isinstance(SIZE, int) else SIZE[0]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = clip_model.visual
        self.head = nn.Linear(clip_model.visual.output_dim, len(CLASSES))
    def forward(self, x):
        f = F.normalize(self.visual(x).float(), dim=-1)
        return self.head(f) * LOGIT_SCALE

net = Net()
sd = torch.load(WEIGHTS, map_location="cpu")
missing, unexpected = net.load_state_dict(sd, strict=False)
assert not unexpected, unexpected
assert any(k.startswith("head") for k in sd), "head weights missing"
net.eval()

dummy = torch.randn(1, 3, SIZE, SIZE)
try:
    torch.onnx.export(net, dummy, OUT_FP32, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
except TypeError:  # torch < 2.5 não tem o argumento dynamo
    torch.onnx.export(net, dummy, OUT_FP32, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)

# int8 só nos MatMul (a maior parte dos pesos). Evita ConvInteger, que o onnxruntime-web não suporta bem.
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(OUT_FP32, OUT_INT8, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])

# Confere: PyTorch vs ONNX fp32 vs ONNX int8 na mesma entrada aleatória
import onnxruntime as ort
x = torch.randn(4, 3, SIZE, SIZE)
with torch.no_grad():
    ref = net(x).softmax(-1).numpy()
for path in (OUT_FP32, OUT_INT8):
    out = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    p = np.exp(out - out.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    print(f"{path}: top-1 igual ao PyTorch em {(p.argmax(-1) == ref.argmax(-1)).sum()}/4 | max |dp| = {np.abs(p - ref).max():.4f}")

print(f"\nSIZE = {SIZE}  (se não for 224, ajuste BIO_SIZE em js/app.js)")
print("Copie", OUT_INT8, "para modelo_site/bioclip/")
