# Licences and intended use

This Space is a **non-commercial research demo** of ALCE (Auto-Label Correction Estimator).

- **Code:** ALCE, AGPL-3.0-only. Source:
  https://github.com/Cheese1501/Auto-Label-Correction-Estimator-sandbox
- **Detector:** fine-tuned from Ultralytics YOLO26s (AGPL-3.0); the fine-tuned weights are
  distributed under the same licence, with the source above.
- **Training data:** BDD100K (Berkeley DeepDrive), whose licence allows non-commercial use only.
  The models in this Space (YOLO weights, LightGBM estimator) are trained on BDD100K and are
  shared for non-commercial research only. No BDD100K images are included in this Space.
- **Uploads:** an uploaded image is analysed in a temporary folder and deleted; nothing is kept.
- **Numbers:** every time is simulated from ground truth with a cost table, not measured on people.
