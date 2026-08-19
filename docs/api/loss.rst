Loss Functions
==============

Loss Modules
------------

.. autoclass:: deeprock.loss.BCEDiceLoss
   :members:
   :show-inheritance:

.. autoclass:: deeprock.loss.DiceLoss
   :members:
   :show-inheritance:

.. autoclass:: deeprock.loss.CrossEntropy
   :members:
   :show-inheritance:

.. autoclass:: deeprock.loss.MSEWithSqueeze
   :members:
   :show-inheritance:

.. autoclass:: deeprock.loss.SRCombinedLoss
   :members:
   :show-inheritance:

Loss Utility Functions
----------------------

.. autofunction:: deeprock.loss.ssim_score

.. autofunction:: deeprock.loss.msssim_score

.. autofunction:: deeprock.loss.calc_psnr_like_reference

.. autofunction:: deeprock.loss.normalize_pair_per_sample

.. autofunction:: deeprock.loss.squeeze_single_channel
