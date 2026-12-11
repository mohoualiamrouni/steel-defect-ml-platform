"""The model loader: a dropout head that keeps the parameter names, and strict loading."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from steeldefect_active_learning.active_learning.uncertainty import dropout_layers
from steeldefect_active_learning.models import model_loader
from steeldefect_active_learning.models.model_loader import load_model


@pytest.mark.parametrize("arch", ["resnet18", "densenet121"])
def test_the_dropout_head_keeps_the_parameter_names_and_the_initial_weights(arch):
    torch.manual_seed(0)
    plain = load_model(arch, None, 3)
    torch.manual_seed(0)
    with_dropout = load_model(arch, None, 3, dropout=0.4)
    assert list(plain.state_dict()) == list(with_dropout.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(),
                                                 with_dropout.state_dict().values()))
    assert dropout_layers(plain) == []
    assert [layer.p for layer in dropout_layers(with_dropout)] == [0.4]
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(plain(x), with_dropout(x))          # in eval mode, the identity


def test_dropout_is_checked_and_refused_for_segmentation():
    with pytest.raises(ValueError, match=r"dropout must be in \[0, 1\)"):
        load_model("resnet18", None, 3, dropout=1.0)
    with pytest.raises(ValueError, match="classification architectures only"):
        load_model("unet", None, 2, task="segmentation", dropout=0.2)


def test_a_checkpoint_that_does_not_fit_the_architecture_is_refused(tmp_path):
    torch.manual_seed(0)
    model = load_model("resnet18", None, 3)
    state = model.state_dict()

    torch.save(state, tmp_path / "fits.pt")
    loaded = load_model("resnet18", str(tmp_path / "fits.pt"), 3, dropout=0.3)   # same names
    assert torch.equal(loaded.fc.weight, model.fc.weight)

    lacking = {k: v for k, v in state.items() if k != "fc.bias"}
    torch.save(lacking, tmp_path / "lacking.pt")
    with pytest.raises(RuntimeError, match=r"1 parameters that the checkpoint lacks "
                                           r"\(first: \['fc\.bias'\]\)"):
        load_model("resnet18", str(tmp_path / "lacking.pt"), 3)

    # The head of a model built as nn.Sequential(nn.Dropout, nn.Linear): fc.1.weight.
    renamed = {("fc.1." + k[3:] if k.startswith("fc.") else k): v for k, v in state.items()}
    torch.save(renamed, tmp_path / "renamed.pt")
    with pytest.raises(RuntimeError, match="does not fit the architecture"):
        load_model("resnet18", str(tmp_path / "renamed.pt"), 3)

    torch.save({"state_dict": {"module." + k: v for k, v in state.items()}},
               tmp_path / "parallel.pt")
    loaded = load_model("resnet18", str(tmp_path / "parallel.pt"), 3)
    assert torch.equal(loaded.fc.weight, model.fc.weight)


def test_only_the_prefix_of_a_dataparallel_checkpoint_is_stripped(tmp_path):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.submodule = nn.Linear(2, 2)

    source, target = Net(), Net()
    torch.save(source.state_dict(), tmp_path / "net.pt")
    model_loader._load_weights(target, str(tmp_path / "net.pt"), "cpu")
    assert torch.equal(target.submodule.weight, source.submodule.weight)
