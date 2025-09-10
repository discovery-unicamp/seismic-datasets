from torch import Tensor, nn
from transformers import ViTConfig, ViTModel
from typing import Literal


class ViTBackbone(nn.Module):

    def __init__(self, config: ViTConfig, return_tensor: Literal["all", "only_pixel_tokens", "only_class_token"] = "only_pixel_tokens"):
        super().__init__()
        self.vit = ViTModel(config, False)
        self.return_tensor = return_tensor
    
    def forward(self, inputs: Tensor) -> Tensor:
        if self.return_tensor == "all":
            return self.vit(inputs).last_hidden_state
        elif self.return_tensor == "only_pixel_tokens":
            return self.vit(inputs).last_hidden_state[:, 1:]
        else:
            return self.vit(inputs).last_hidden_state[:, 0]