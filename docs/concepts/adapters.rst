Backbone Adapters
=================

Backbone adapters bridge architectural differences between neural network backbones and downstream prediction heads.

Why Are Adapters Needed?
------------------------

Standard Convolutional Neural Networks (CNNs) naturally output 4-dimensional spatial tensors:

.. math::

   \mathbf{x} \in \mathbb{R}^{B \times C \times H_{\text{feat}} \times W_{\text{feat}}}

In contrast, Vision Transformers (ViTs) and masked autoencoder foundation models represent images as flattened 1D sequences of patch tokens plus optional class tokens:

.. math::

   \mathbf{z} \in \mathbb{R}^{B \times N_{\text{patches}} \times D}

A downstream spatial prediction head (e.g., ASPP or Convolutional Segmenter) expects a 4D spatial feature grid. An adapter extracts the appropriate token embeddings and reshapes them back to 2D spatial dimensions :math:`(H_p, W_p)`.

The Built-in ViT Adapter
------------------------

DeepRock provides :func:`~deeprock.adapters.vit.vit_adapter` for Vision Transformer backbones (such as DINOv2, SFM, or standard ViTs implementing ``forward_features``).

.. code-block:: python

   from deeprock.adapters.vit import vit_adapter

   # ViT backbone evaluation
   benchmark(
       backbone=vit_model,
       task="salt:tgs",
       backbone_adapter=vit_adapter,
       model_resolution=16, # Patch size
       ...
   )

How ``vit_adapter`` Operates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Calls ``backbone.forward_features(input_data)``.
2. If ``task_type == "classification"``, selects the normalized CLS token ``x["x_norm_clstoken"]``.
3. For dense spatial tasks (``segmentation``, ``binary``, ``regression``):
   * Extracts patch tokens: ``x["x_norm_patchtokens"]`` with shape ``[B, N, D]``.
   * Computes spatial grid dimensions: :math:`H_p = H / \text{patch\_size}`, :math:`W_p = W / \text{patch\_size}`.
   * Transposes and reshapes to ``[B, D, H_p, W_p]``.

Writing a Custom Adapter
------------------------

Any callable matching the signature:

.. code-block:: python

   def my_custom_adapter(
       backbone: torch.nn.Module,
       input_data: torch.Tensor,
       task_type: str
   ) -> torch.Tensor:
       # Custom extraction logic
       ...
       return spatial_features # [B, C, H_p, W_p]

can be passed to :func:`~deeprock.benchmark` via ``backbone_adapter=my_custom_adapter``.

Example: Multi-Layer ViT Feature Fusion Adapter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If your backbone provides intermediate Transformer layer features, an adapter can concatenate or pool them:

.. code-block:: python

   def multi_layer_vit_adapter(backbone, x, task_type):
       # Extract intermediate layer features (e.g., blocks 4, 8, 12)
       layer_outputs = backbone.get_intermediate_layers(x, n=[4, 8, 12])
       # Concatenate token representations along channel dimension
       combined = torch.cat(layer_outputs, dim=-1) # [B, N, 3*D]
       
       H, W = x.shape[-2:]
       Hp, Wp = H // backbone.patch_size, W // backbone.patch_size
       
       # Reshape to [B, 3*D, Hp, Wp]
       out = torch.transpose(combined, -2, -1).view(x.shape[0], -1, Hp, Wp).contiguous()
       return out
