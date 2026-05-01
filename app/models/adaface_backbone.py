from collections import namedtuple

import torch
import torch.nn as nn
from torch.nn import BatchNorm1d
from torch.nn import BatchNorm2d
from torch.nn import Conv2d
from torch.nn import Dropout
from torch.nn import Linear
from torch.nn import MaxPool2d
from torch.nn import Module
from torch.nn import PReLU
from torch.nn import Sequential


def build_model(model_name="ir_50"):
    if model_name == "ir_50":
        return Backbone(input_size=(112, 112), num_layers=50)
    if model_name == "ir_100":
        return Backbone(input_size=(112, 112), num_layers=100)
    raise ValueError(f"Unsupported AdaFace architecture: {model_name}")


def initialize_weights(modules):
    for module in modules:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.BatchNorm2d):
            module.weight.data.fill_(1)
            module.bias.data.zero_()
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                module.bias.data.zero_()


class Flatten(Module):
    def forward(self, value):
        return value.view(value.size(0), -1)


class BasicBlockIR(Module):
    def __init__(self, in_channel, depth, stride):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth),
            )
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(depth),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth),
        )

    def forward(self, value):
        shortcut = self.shortcut_layer(value)
        residual = self.res_layer(value)
        return residual + shortcut


class Bottleneck(namedtuple("Block", ["in_channel", "depth", "stride"])):
    """A named tuple describing one IR block."""


def get_block(in_channel, depth, num_units, stride=2):
    return [Bottleneck(in_channel, depth, stride)] + [
        Bottleneck(depth, depth, 1) for _ in range(num_units - 1)
    ]


def get_blocks(num_layers):
    if num_layers == 50:
        return [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=4),
            get_block(in_channel=128, depth=256, num_units=14),
            get_block(in_channel=256, depth=512, num_units=3),
        ]
    if num_layers == 100:
        return [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=13),
            get_block(in_channel=128, depth=256, num_units=30),
            get_block(in_channel=256, depth=512, num_units=3),
        ]
    raise ValueError(f"Unsupported AdaFace depth: {num_layers}")


class Backbone(Module):
    def __init__(self, input_size, num_layers):
        super().__init__()
        assert input_size[0] == 112 and input_size[1] == 112
        assert num_layers in [50, 100]

        self.input_layer = Sequential(
            Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            BatchNorm2d(64),
            PReLU(64),
        )

        modules = []
        for block in get_blocks(num_layers):
            for bottleneck in block:
                modules.append(
                    BasicBlockIR(
                        bottleneck.in_channel,
                        bottleneck.depth,
                        bottleneck.stride,
                    )
                )
        self.body = Sequential(*modules)
        self.output_layer = Sequential(
            BatchNorm2d(512),
            Dropout(0.4),
            Flatten(),
            Linear(512 * 7 * 7, 512),
            BatchNorm1d(512, affine=False),
        )
        initialize_weights(self.modules())

    def forward(self, value):
        value = self.input_layer(value)
        value = self.body(value)
        value = self.output_layer(value)
        norm = torch.norm(value, 2, 1, keepdim=True)
        embedding = torch.div(value, norm)
        return embedding, norm
