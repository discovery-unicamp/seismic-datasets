Benchmark Tasks
===============

DeepRock provides 8 benchmark tasks covering the spectrum of seismic interpretation, structural analysis, stratigraphic classification, and image processing.

.. list-table:: DeepRock Benchmark Tasks Overview
   :widths: 30 18 18 16 18
   :header-rows: 1

   * - Task Key
     - Domain
     - Task Type
     - Dataset
     - Loss Function
   * - ``"salt:tgs"``
     - Structural
     - Binary
     - TGS Salt
     - BCEDiceLoss
   * - ``"faults:thebe"``
     - Structural
     - Binary (BSDS)
     - Thebe
     - BCEDiceLoss
   * - ``"facies:aicrowd_seamai"``
     - Stratigraphic
     - Multi-class (6)
     - SEAM AI
     - CrossEntropy
   * - ``"binary_channel_identification:cigChannel"``
     - Stratigraphic
     - Binary
     - CIG Channel
     - BCEDiceLoss
   * - ``"channel_identification:cigChannel"``
     - Stratigraphic
     - Multi-class
     - CIG Channel
     - CrossEntropy
   * - ``"seismic_attribute_computation:F3:envelope"``
     - Attributes
     - Regression
     - F3 Netherlands
     - MSE Loss
   * - ``"seismic_attribute_computation:F3:semblance"``
     - Attributes
     - Regression
     - F3 Netherlands
     - MSE Loss
   * - ``"super_resolution:seismic_super_resolution"``
     - Image Processing
     - Regression
     - Super Res 2x
     - L1 + MS-SSIM

Task Breakdown
--------------

1. Salt Dome Segmentation (``salt:tgs``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Geophysical Goal**: Accurately delineate salt dome boundaries in post-stack seismic reflection data.
* **Dataset**: TGS Salt Identification Challenge dataset (random split).
* **Task Type**: Binary segmentation (salt vs. non-salt sediment).
* **Loss**: :class:`~deeprock.loss.BCEDiceLoss` (:math:`0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}`).
* **Evaluation Metrics**:
  * Validation decision-threshold sweep across :math:`\theta \in [0.05, 0.95]`.
  * **TGS Mean IoU**: Mean precision averaged across 10 IoU thresholds from 0.50 to 0.95 with step 0.05.
  * Binary F1-score, standard IoU (Jaccard), Matthews Correlation Coefficient (MCC), and Precision-Recall AUPRC.

2. Seismic Fault Detection (``faults:thebe``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Geophysical Goal**: Detect continuous and subtle fault fracture traces in large 2D/3D seismic survey panels.
* **Dataset**: Thebe 2D seismic survey panel dataset (predefined split).
* **Inference Strategy**: High-resolution sliding-window patch evaluation with (96, 96) crops and overlapping window reconstruction.
* **Evaluation Metrics**:
  * **BSDS Boundary Protocol**: Scores predicted fault lines against ground truth traces with spatial distance tolerance (:math:`d_{\text{max}} = 0.0075 \times \text{diagonal}`).
  * **ODS (Optimal Dataset Scale)**: Dataset-wide optimal F1 threshold.
  * **OIS (Optimal Image Scale)**: Per-image best-threshold F1 score.
  * **AP (Average Precision)**: Area under the Precision-Recall curve.

3. Facies Classification (``facies:aicrowd_seamai``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Geophysical Goal**: Categorize distinct rock units, lithologies, and acoustic impedance zones into 6 facies classes.
* **Dataset**: AI Crowd SEAM AI 3D volume slices (test-first partition). Target size (1006, 590).
* **Classes**: 6 geological facies categories.
* **Loss**: Multi-class :class:`~deeprock.loss.CrossEntropy` (ignoring index -1 padding).
* **Evaluation Metrics**:
  * Mean IoU (macro, micro, weighted).
  * F1-score (macro, micro, weighted).

4. Channel Identification (``binary_channel_identification:cigChannel`` & ``channel_identification:cigChannel``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Geophysical Goal**: Identify fluvial and distributary channel bodies within seismic amplitude slices.
* **Dataset**: CIG Channel dataset (random partition).
* **Configurations**:
  * Binary identification (channel vs. background).
  * Multi-class identification across distinct channel morphologies.

5. Seismic Attribute Computation (``seismic_attribute_computation:F3:envelope`` & ``...semblance``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Geophysical Goal**: Compute complex seismic instantaneous attributes directly from amplitude data:
  * **Instantaneous Envelope**: Reflection strength / energy magnitude.
  * **Semblance**: Multi-trace coherence quantifying discontinuity and bedding disruption.
* **Dataset**: F3 Netherlands North Sea block (test-predefined validation-last split).
* **Loss**: Mean Squared Error (:class:`~deeprock.loss.MSEWithSqueeze`).
* **Evaluation Metrics**: MSE, Mean Absolute Error (MAE), Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index Measure (SSIM).

6. Seismic Super-Resolution (``super_resolution:seismic_super_resolution``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Geophysical Goal**: Reconstruct high-frequency details and fine stratigraphy from 2x downsampled seismic images.
* **Dataset**: Seismic Super Resolution benchmark dataset. Output shape (256, 256).
* **Loss**: Combined Multi-Scale SSIM + L1 Loss (:class:`~deeprock.loss.SRCombinedLoss`):
  
  .. math::

     \mathcal{L} = 0.4 \cdot \mathcal{L}_{L_1}(\hat{\mathbf{y}}, \mathbf{y}) + 0.6 \cdot (1 - \text{MS-SSIM}(\hat{\mathbf{y}}, \mathbf{y}))

* **Evaluation Metrics**: PSNR with border shave matching reference implementations, SSIM, MSE, MAE.
