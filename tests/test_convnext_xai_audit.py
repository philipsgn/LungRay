"""ConvNeXt multi-scale gradient contracts; synthetic inputs, no clinical claims."""
import numpy as np
import torch

from src.explainability.grad_cam import MultiScaleGradCAMPlusPlus
from src.models.multi_task_net import MultiTaskChestXrayNet


def test_convnext_eval_frozen_batch_one_512_has_both_spatial_gradients(monkeypatch):
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = MultiTaskChestXrayNet(backbone_name="convnext_tiny", pretrained=False,
                                      img_size=512, head_norm="layernorm").eval()
        model.requires_grad_(False)
        inputs = torch.randn(1, 3, 512, 512)
    layers = [model.backbone.stages[-2].blocks[-1], model.backbone.stages[-1].blocks[-1]]
    hooks_before = [len(layer._forward_hooks) for layer in layers]
    observed = []
    with MultiScaleGradCAMPlusPlus(model) as explainer:
        assert explainer.target_layers == layers
        original = explainer._cam_from_activation_and_grad
        def record(activation, gradient):
            assert activation.requires_grad
            assert gradient is not None and torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient) > 0
            observed.append(tuple(activation.shape))
            return original(activation, gradient)
        monkeypatch.setattr(explainer, "_cam_from_activation_and_grad", record)
        heatmap = explainer.generate(inputs, head_name="head_c", target_class_idx=0)
        assert all(value is None for value in explainer._activations.values())
    assert observed == [(1, 384, 32, 32), (1, 768, 16, 16)]
    assert heatmap.shape == (512, 512) and np.isfinite(heatmap).all()
    assert 0 <= heatmap.min() <= heatmap.max() <= 1
    assert not model.training and all(parameter.grad is None for parameter in model.parameters())
    assert [len(layer._forward_hooks) for layer in layers] == hooks_before
