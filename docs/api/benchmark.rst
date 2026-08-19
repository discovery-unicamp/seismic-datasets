Benchmark Entrypoint
====================

The :func:`deeprock.benchmark` function is the primary entrypoint to the DeepRock library.

.. autofunction:: deeprock.benchmark

Registered Tasks & Prediction Heads
-----------------------------------

.. list-table:: Available Tasks in ``deeprock.main.TASKS``
   :widths: 35 25 40
   :header-rows: 1

   * - Task Key
     - Task Class
     - Default Config
   * - ``"binary_channel_identification:cigChannel"``
     - :class:`~deeprock.tasks.channel_identification.BinaryChannelIdentificationTask`
     - ``batch_size=128, eval_batch_size=256``
   * - ``"channel_identification:cigChannel"``
     - :class:`~deeprock.tasks.channel_identification.ChannelIdentificationTask`
     - ``batch_size=128, eval_batch_size=256``
   * - ``"facies:aicrowd_seamai"``
     - :class:`~deeprock.tasks.facies.FaciesTask`
     - ``dataset="aicrowd_seamai"``
   * - ``"faults:thebe"``
     - :class:`~deeprock.tasks.faults.FaultsTask`
     - ``batch_size=1024, crop_size=(96, 96)``
   * - ``"salt:tgs"``
     - :class:`~deeprock.tasks.salt.SaltTask`
     - ``dataset="tgs"``
   * - ``"seismic_attribute_computation:F3:envelope"``
     - :class:`~deeprock.tasks.seismic_attribute_calculation.SeismicAttributeTask`
     - ``attribute="envelope"``
   * - ``"seismic_attribute_computation:F3:semblance"``
     - :class:`~deeprock.tasks.seismic_attribute_calculation.SeismicAttributeTask`
     - ``attribute="semblance"``
   * - ``"super_resolution:seismic_super_resolution"``
     - :class:`~deeprock.tasks.super_resolution.SuperResolutionTask`
     - ``dataset="seismic_super_resolution"``

.. list-table:: Available Prediction Heads in ``deeprock.main.PREDICTION_HEADS``
   :widths: 20 40 40
   :header-rows: 1

   * - Key
     - Head Class
     - Architecture
   * - ``"linear"``
     - :class:`~deeprock.prediction_heads.linear.LinearSegmentationHead`
     - 1x1 Conv + Bilinear Interpolation
   * - ``"mlp"``
     - :class:`~deeprock.prediction_heads.mlp.MLPSegmentationHead`
     - 2-Layer MLP (LayerNorm, GELU) + Upsample
   * - ``"aspp"``
     - :class:`~deeprock.prediction_heads.aspp.DeepLabV3ASPP`
     - DeepLabV3 ASPP with multi-rate dilations
   * - ``"pup"``
     - :class:`~deeprock.prediction_heads.setr_pup.SETR_PUP`
     - SETR Progressive Upsampling (4x conv-upsample blocks)

Helper Functions
----------------

.. autofunction:: deeprock.main.checkpointing_callbacks

.. autofunction:: deeprock.main.locate_checkpoints

.. autofunction:: deeprock.main.mark_done

.. autofunction:: deeprock.main.train

.. autofunction:: deeprock.main.evaluate
