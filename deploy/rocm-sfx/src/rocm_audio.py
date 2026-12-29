"""Native torch matrix operations for the fixed mono MOSS decoder on gfx1100."""

import torch
import torch.nn.functional as F
from torch import nn


class Conv(nn.Module):
    """Time-major convolution. Limit temporary storage even for 30 seconds."""

    def __init__(self, layer):
        super().__init__()
        (width,) = layer.kernel_size
        (self.dilation,) = layer.dilation
        (self.padding,) = layer.padding
        self.span = 1 + (width - 1) * self.dilation
        if (
            layer.stride != (1,)
            or layer.groups != 1
            or self.span != 2 * self.padding + 1
        ):
            raise ValueError("Unexpected decoder convolution")
        self.register_buffer(
            "weight", layer.weight.transpose(1, 2).flatten(1).contiguous()
        )
        self.register_buffer("bias", layer.bias)
        self.rows = max(1, (32 * 1024 * 1024) // self.weight.size(1))

    def forward(self, x):
        if self.span == 1:
            return F.linear(x, self.weight, self.bias)
        padded = F.pad(x, (0, 0, self.padding, self.padding))
        windows = padded.unfold(0, self.span, 1)[:, :, :: self.dilation].transpose(1, 2)
        y = x.new_empty((x.size(0), self.weight.size(0)))
        for i in range(0, x.size(0), self.rows):
            inputs = windows[i : i + self.rows].flatten(1)
            torch.addmm(self.bias, inputs, self.weight.T, out=y[i : i + self.rows])
        return y


class Upsample(nn.Module):
    def __init__(self, layer):
        super().__init__()
        (self.stride,) = layer.stride
        (self.padding,) = layer.padding
        if (
            layer.kernel_size != (2 * self.stride,)
            or layer.groups != 1
            or layer.dilation != (1,)
            or 2 * self.padding - layer.output_padding[0] != self.stride
        ):
            raise ValueError("Unexpected decoder upsampling")
        self.register_buffer(
            "weight", layer.weight.transpose(1, 2).flatten(1).contiguous()
        )
        self.register_buffer("bias", layer.bias)

    def forward(self, x):
        # The kernel is twice the stride. Exactly two adjacent frames overlap.
        columns = (x @ self.weight).view(len(x), 2, self.stride, -1)
        y = columns[:, 0].contiguous()
        y[1:].add_(columns[:-1, 1])
        y = torch.cat((y, columns[-1:, 1])).flatten(0, 1)
        return y[self.padding : self.padding + self.stride * len(x)].add_(self.bias)


class Snake(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.register_buffer("alpha", layer.alpha.flatten())
        self.register_buffer("scale", (self.alpha + 1e-9).reciprocal())

    def forward(self, x):
        return x + self.scale * (x * self.alpha).sin_().square_()


class Residual(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.block = convert(layer.block)

    def forward(self, x):
        return x + self.block(x)


def convert(layer):
    if isinstance(layer, nn.Sequential):
        return nn.Sequential(*(convert(child) for child in layer))
    if isinstance(layer, nn.Conv1d):
        return Conv(layer)
    if isinstance(layer, nn.ConvTranspose1d):
        return Upsample(layer)
    if isinstance(layer, nn.Tanh):
        return layer
    if type(layer).__name__ == "Snake1d":
        return Snake(layer)
    if type(layer).__name__ == "ResidualUnit":
        return Residual(layer)
    if type(layer).__name__ == "DecoderBlock":
        return convert(layer.block)
    raise ValueError(f"Unexpected decoder layer {type(layer).__name__}")


class RadeonDecoder(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.hop_length = original.hop_length
        self.net = nn.Sequential(
            convert(original.post_quant_conv), convert(original.decoder.model)
        )

    @torch.no_grad()
    def decode(self, z):
        if z.size(0) != 1:
            raise ValueError("VoiceStudio generates one sound at a time")
        return self.net(z[0].T.contiguous()).T.unsqueeze(0)
