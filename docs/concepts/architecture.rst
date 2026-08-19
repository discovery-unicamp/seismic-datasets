Architecture Overview
=====================

DeepRock decouples representation learning from task-specific prediction through a modular four-stage design:

1. **Backbone Feature Extractor**: Encodes 2D/3D seismic data into latent representation spaces.
2. **Backbone Adapter**: Transforms backbone-specific representations (such as 1D sequence tokens from Vision Transformers) into standard 4D spatial feature maps ``[B, C, H_p, W_p]``.
3. **Prediction Head**: Maps spatial feature representations to task target channels and dimensions.
4. **Task & Evaluation Pipeline**: Automates loss computation, validation threshold tuning, sliding-window spatial reconstruction, and multi-metric benchmarking.

Pipeline Diagram
----------------

.. code-block:: text

   Input Seismic Data [B, C_in, H, W]
                 │
                 ▼
   ┌───────────────────────────┐
   │    Backbone Feature       │  (e.g., ResNet, ViT, ConvNeXt, DINOv2, SFM)
   │        Extractor          │
   └─────────────┬─────────────┘
                 │
                 ▼ (if adapter specified)
   ┌───────────────────────────┐
   │     Backbone Adapter      │  e.g., vit_adapter: [B, N_patches, D] -> [B, D, H_p, W_p]
   └─────────────┬─────────────┘
                 │
                 ▼
   ┌───────────────────────────┐
   │      Prediction Head      │  Linear, MLP, ASPP, or SETR-PUP
   └─────────────┬─────────────┘
                 │
                 ▼
   Task Predictions [B, C_out, H, W]
                 │
                 ▼
   ┌───────────────────────────┐
   │  Loss & Evaluation Suite  │  BCEDice, CrossEntropy, MSE, MS-SSIM
   │ (Validation Tuning & BSDS)│  ODS, OIS, TGS-IoU, mIoU, PSNR, SSIM
   └───────────────────────────┘

Forward Pass Formulation
------------------------

During training and inference, the forward computation executed by :class:`~deeprock.model.DeepRockModel` is:

.. math::

   \mathbf{z} = \begin{cases}
   f_{\text{backbone}}(\mathbf{x}) & \text{if } g_{\text{adapter}} \text{ is None} \\
   g_{\text{adapter}}(f_{\text{backbone}}, \mathbf{x}, \text{task\_type}) & \text{otherwise}
   \end{cases}

.. math::

   \hat{\mathbf{y}} = h_{\text{head}}(\mathbf{z}, \text{dims})

Linear Probing vs. Full Fine-Tuning
-----------------------------------

DeepRock natively supports both evaluation paradigms:

* **Linear Probing / Frozen Backbone** (``freeze_backbone=True``):
  Backbone weights are frozen (:math:`\nabla_{\theta_{\text{backbone}}} = 0`). Only the prediction head parameters are trained. This assesses the raw transferability of frozen pre-trained representations.

* **Full Fine-Tuning** (``freeze_backbone=False``):
  Both the backbone and prediction head are optimized simultaneously. You can provide distinct learning rates via ``learning_rate=(lr_backbone, lr_head)`` (for instance, using a lower learning rate on the pre-trained backbone and a higher rate on the randomly initialized head).

Multi-Run Reproducibility
-------------------------

Every execution is indexed by ``execution_id``, which controls:
* Random seeding via ``lightning.seed_everything(execution_id, workers=True)``.
* Isolated logging subdirectories: ``logs_dir / task / str(execution_id)``.
* Independent checkpoint directories and progress tracking.
