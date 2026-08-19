Prediction Heads
================

DeepRock provides four standard prediction heads mapping backbone representations to task outputs. Users can select heads via string identifiers in :func:`~deeprock.benchmark` or provide custom :class:`torch.nn.Module` instances.

.. list-table:: Summary of Prediction Heads
   :widths: 18 22 25 35
   :header-rows: 1

   * - Head Key
     - Class
     - Operations
     - Recommended For
   * - ``"linear"``
     - :class:`~deeprock.prediction_heads.linear.LinearSegmentationHead`
     - 1x1 Conv + Bilinear/PixelShuffle
     - Pure linear probing of pre-trained feature quality
   * - ``"mlp"``
     - :class:`~deeprock.prediction_heads.mlp.MLPSegmentationHead`
     - 2-layer MLP (LayerNorm, GELU) + Upsample
     - Non-linear probing without spatial convolution
   * - ``"aspp"``
     - :class:`~deeprock.prediction_heads.aspp.DeepLabV3ASPP`
     - Multi-rate dilated convolutions + 1x1 Conv
     - Multi-scale context aggregation (salt, facies, channels)
   * - ``"pup"``
     - :class:`~deeprock.prediction_heads.setr_pup.SETR_PUP`
     - 4x Progressive Conv-BN-ReLU-Upsample
     - Vision Transformers requiring gradual spatial restoration

Detailed Architecture Details
-----------------------------

1. Linear Segmentation Head (``linear``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Linear Head applies a single :math:`1 \times 1` convolutional kernel to project the backbone embedding dimension :math:`D` to the target channel count :math:`C`.

* When ``model_resolution=None`` or ``enforce_interpolation=True``, output logits are upsampled to the target resolution using bilinear interpolation.
* When ``model_resolution=R`` and ``enforce_interpolation=False``, the head projects to :math:`C \cdot R^2` channels and performs sub-pixel convolution (pixel shuffle).

.. code-block:: python

   # Usage in benchmark
   benchmark(..., prediction_head="linear")

2. Multi-Layer Perceptron Head (``mlp``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The MLP head processes each spatial token independently through a 2-layer perceptron:

.. math::

   \mathbf{h} = \text{GELU}(\text{LayerNorm}(\mathbf{x} \mathbf{W}_1 + \mathbf{b}_1))

.. math::

   \mathbf{z} = \mathbf{h} \mathbf{W}_2 + \mathbf{b}_2

This allows non-linear feature transformation without introducing cross-spatial convolutional biases.

3. DeepLabV3 ASPP Head (``aspp``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Atrous Spatial Pyramid Pooling (ASPP) samples the backbone feature map in parallel with multiple dilation rates:

* :math:`1 \times 1` convolution
* :math:`3 \times 3` atrous convolution with rate 12
* :math:`3 \times 3` atrous convolution with rate 24
* :math:`3 \times 3` atrous convolution with rate 36

Outputs from all branches are concatenated, passed through a :math:`256`-channel projection with BatchNorm and ReLU, and mapped to the target channel dimension. This is ideal for seismic structures spanning multiple scales (such as extensive facies tracts or varying salt dome geometries).

4. SETR Progressive Upsampling Head (``pup``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Designed specifically for Vision Transformers following the SETR architecture, the PUP head gradually doubles the feature resolution across 4 cascading blocks:

* Block 1: :math:`(H/16, W/16) \to (H/8, W/8)`
* Block 2: :math:`(H/8, W/8) \to (H/4, W/4)`
* Block 3: :math:`(H/4, W/4) \to (H/2, W/2)`
* Block 4: :math:`(H/2, W/2) \to (H, W)`

Using Custom Prediction Heads
-----------------------------

You can pass any custom :class:`torch.nn.Module` to :func:`~deeprock.benchmark`. The module's ``forward`` method must accept two arguments: ``(x, dims)``, where ``x`` is the backbone feature tensor and ``dims`` is the original image spatial shape ``(H, W)``.

.. code-block:: python

   import torch
   import torch.nn as nn

   class MyCustomHead(nn.Module):
       def __init__(self, in_channels, out_channels):
           super().__init__()
           self.conv = nn.Sequential(
               nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
               nn.ReLU(),
               nn.Conv2d(128, out_channels, kernel_size=1),
           )

       def forward(self, x, dims):
           H, W = dims[-2:]
           out = self.conv(x)
           return nn.functional.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)

   head = MyCustomHead(in_channels=768, out_channels=1)
   benchmark(backbone=my_backbone, prediction_head=head, ...)
