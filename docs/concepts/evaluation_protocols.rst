Evaluation Protocols & Metrics
==============================

DeepRock implements rigorous, paper-aligned evaluation protocols tailored to the characteristics of geophysical interpretations.

1. Fault Boundary Benchmarking (BSDS Protocol)
----------------------------------------------

In seismic fault detection, labeled fault lines are typically single-pixel or very thin traces. Standard pixelwise metrics (like strict Dice or pixel accuracy) heavily penalize predictions that are offset by even 1-2 pixels due to human label noise or seismic resolution limits.

To address this, DeepRock adapts the **Berkeley Segmentation Dataset (BSDS)** boundary evaluation benchmark:

* **Boundary Matching with Tolerance**: A predicted fault pixel counts as a True Positive if it falls within a distance tolerance :math:`d_{\text{max}}` (set to :math:`0.0075 \times \text{diagonal}`) of a ground-truth fault pixel.
* **Three Standard Metrics**:
  * **ODS (Optimal Dataset Scale)**: Precision and recall counts are accumulated across all test panels for 100 confidence thresholds :math:`\theta \in [0.01, 0.99]`. The global threshold maximizing dataset-wide :math:`F_1` is reported.
  * **OIS (Optimal Image Scale)**: Each test image independently chooses its own best threshold :math:`\theta_i^*`; the resulting counts are aggregated across the dataset into a single :math:`F_1` score.
  * **AP (Average Precision)**: Area under the Precision-Recall curve across all 100 operating points.

2. Validation Decision-Threshold Search
---------------------------------------

For binary segmentation tasks (such as TGS Salt and CIG Channel):

1. **Validation Sweep**: During the evaluation stage, the model is evaluated on the validation split across 19 candidate thresholds :math:`\theta \in [0.05, 0.10, \dots, 0.95]`.
2. **Metric Optimization**: The threshold maximizing validation IoU (:math:`\theta^*`) is automatically selected.
3. **Artifact Persistence**: Complete sweep curves are saved as ``th_search.json`` in the run directory.
4. **Test Evaluation**: The test set is evaluated using the selected optimal threshold :math:`\theta^*`.

3. TGS Mean IoU Metric
----------------------

The TGS Salt challenge metric measures segmentation robustness across varying overlap thresholds:

.. math::

   \text{Score} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \mathbb{I}(\text{IoU} > t)

where :math:`\mathcal{T} = \{0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95\}`. If both prediction and ground truth are empty (no salt present), the IoU is defined as 1.0.

4. Multi-Scale SSIM & Border Shaving (Super-Resolution)
-------------------------------------------------------

For super-resolution, DeepRock computes:

* **MS-SSIM**: Multi-scale structural similarity using 5 resolution levels with weights :math:`[0.0448, 0.2856, 0.3001, 0.2363, 0.1333]`.
* **Shaved PSNR**: To eliminate edge boundary artifacts from 2x upsampling filters, a margin of :math:`\text{scale} + 6 = 8` pixels is shaved from image borders before computing MSE and PSNR, matching reference seismic super-resolution literature.
