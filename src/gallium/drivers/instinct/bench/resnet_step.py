# SPDX-License-Identifier: MIT
"""Standard torchvision ResNet18 training-compute callback for native B5.

Usage from bench/ in a ROCm environment with torchvision already installed:
  bash run.sh rocprof -- python3 native.py --asset /external/scene.glb \
      --library /installed/libgallium.so --envs 2 --size 128 --frames 1 \
      --warmup 0 --model-step resnet_step:step

Model: torchvision.models.resnet18(weights=None), train mode, fixed seed 0,
1000-class cross-entropy with deterministic synthetic class labels, SGD update.
No weights download or task-quality claim: this measures standard training
compute, not pretrained inference or a robotics policy. Inputs are native padded
bottom-up NHWC RGBA8; preprocessing drops alpha, flips rows to top-down, converts
NCHW float32, and applies ImageNet mean/std. Depth and instance IDs are available
but not consumed by this RGB model. Preprocessing copies are model inputs, not
claims that the native DLPack mapping itself copied. Calls remain on the explicit
consumer stream. Only model/optimizer state persists; render tensors, outputs,
loss and graphs are not retained after each call.
"""
import torch
from torchvision.models import resnet18

_model = None
_optimizer = None
_device = None


def step(color, depth, segmentation):
    global _model, _optimizer, _device
    if color.dtype != torch.uint8 or color.ndim != 4 or color.shape[-1] != 4:
        raise ValueError('RGBA8 [N,H,W,4] native color required')
    if depth.device != color.device or segmentation.device != color.device:
        raise ValueError('native planes must share one device')
    if _model is None:
        # Limit seed changes to the model initialization, not application RNGs.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = resnet18(weights=None)
        _model = model.to(color.device).train()
        _optimizer = torch.optim.SGD(_model.parameters(), lr=0.01, momentum=0.9)
        _device = color.device
    elif color.device != _device:
        raise ValueError('one device per callback model instance required')
    inputs = color[..., :3].flip(1).permute(0, 3, 1, 2).contiguous().to(torch.float32).div_(255)
    mean = inputs.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = inputs.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    inputs.sub_(mean).div_(std)
    labels = torch.arange(inputs.shape[0], device=inputs.device, dtype=torch.int64).remainder_(1000)
    _optimizer.zero_grad(set_to_none=True)
    logits = _model(inputs)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    _optimizer.step()
    # No .item()/CPU wait: native.py orders the next render with acquire and
    # performs its single terminal synchronization before reporting success.
