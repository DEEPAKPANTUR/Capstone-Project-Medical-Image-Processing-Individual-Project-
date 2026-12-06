# Capstone-Project-Medical-Image-Processing-Individual-Project-
This Capstone Project is designed to provide hands-on experience in developing an AI-based solution for Medical Image Processing using publicly available datasets. 


# Pneumonia Detection from Chest X-Rays

**Capstone Project: Medical Image Processing (Individual) | Skillit Academy**
**Author:** [Your Name] | **Date:** November 2026

A deep-learning classifier that labels frontal chest X-rays as **NORMAL** or **PNEUMONIA**, built with transfer learning (DenseNet121), CLAHE contrast enhancement and Grad-CAM explanations, plus a Streamlit demo app. It runs end to end on the free Google Colab T4 GPU.

> **Disclaimer:** educational project only. It is not a medical device and must not be used for clinical diagnosis.

---

## Results

Held-out test set (624 images). Replace the placeholders with the values from `outputs/test_metrics.csv`.

| Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Threshold 0.5 | [RESULT] | [RESULT] | [RESULT] | [RESULT] | [RESULT] |
| Tuned threshold | [RESULT] | [RESULT] | [RESULT] | [RESULT] | [RESULT] |

Add `outputs/evaluation.png` (confusion matrix + ROC) and `outputs/gradcam_examples.png` here:

```
![Evaluation](outputs/evaluation.png)
![Grad-CAM](outputs/gradcam_examples.png)
```

## Dataset

- **Name:** Chest X-Ray Images (Pneumonia)
- **Kaggle:** https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- **Original source:** Kermany, Zhang, Goldbaum (2018), *Mendeley Data*, V3, doi:10.17632/rscbjbr9sj.3, licence CC BY 4.0
- **Citation:** Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning", *Cell* 172(5):1122-1131, 2018

| Split | NORMAL | PNEUMONIA |
|---|---|---|
| Train | 1,341 | 3,875 |
| Validation (official, unused) | 8 | 8 |
| Test | 234 | 390 |

The official validation folder is too small, so training data is re-split 85/15 (seed 42) for validation.

## Method

1. Resize to 224x224, convert to 3 channels
2. CLAHE enhancement (clip limit 2.0, 8x8 tiles); switch `USE_CLAHE` to run the ablation
3. Augmentation during training only: rotation, zoom, translation, contrast (no horizontal flip)
4. DenseNet121 (ImageNet weights) + global average pooling + dropout + dense head with sigmoid output
5. Phase 1: train head (Adam 1e-3). Phase 2: fine-tune last 40 layers, BatchNorm frozen (Adam 1e-5)
6. Class weights for the 3:1 imbalance; checkpoint and early stopping on validation AUC
7. Decision threshold tuned on the validation set, then applied once to the test set
8. Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix; Grad-CAM for explainability

## Repository structure

```
.
├── Pneumonia_Detection_Capstone.ipynb   # full pipeline (Colab)
├── outputs/
│   ├── pneumonia_densenet121.keras      # trained model
│   ├── best_model.keras                 # best checkpoint by validation AUC
│   ├── config.json                      # threshold, image size, CLAHE flag
│   ├── app.py                           # Streamlit demo
│   ├── test_metrics.csv
│   ├── training_curves.png
│   ├── evaluation.png
│   └── gradcam_examples.png
├── report/                              # project report (PDF/DOCX)
├── presentation/                        # PPT
├── demo_video_link.txt                  # link to the demo video
└── README.md
```

## How to run

### Option A: Google Colab (recommended)

1. Open `Pneumonia_Detection_Capstone.ipynb` in Colab.
2. Runtime > Change runtime type > **T4 GPU**.
3. Run all cells. The dataset downloads automatically via `kagglehub`.
4. The last cell downloads `capstone_outputs.zip` with the model, plots and app.

Training takes roughly 15 to 30 minutes on the free tier. Download the zip as soon as training finishes, because free sessions disconnect when idle.

### Option B: Demo app locally

```bash
pip install streamlit tensorflow opencv-python-headless pillow
cd outputs
streamlit run app.py
```

`app.py`, `config.json` and `pneumonia_densenet121.keras` must sit in the same folder.

## Tech stack

Python, TensorFlow/Keras, OpenCV, NumPy, Pandas, Matplotlib, scikit-learn, Streamlit, Google Colab.

## Limitations

- Single-source paediatric data; adult or other-scanner performance is unknown
- Labels not independently audited; binary task only (no bacterial/viral split)
- No external validation set; test class balance differs from training
- Research prototype, not a clinical tool

## Deliverables checklist

- [ ] Report
- [ ] Source code (notebook)
- [ ] Dataset link (above)
- [ ] Trained model (`outputs/pneumonia_densenet121.keras`)
- [ ] PPT
- [ ] Demo video
- [ ] README

## References

1. Kermany et al., *Cell* 172(5), 2018.
2. Wang et al., ChestX-ray8, CVPR 2017.
3. Rajpurkar et al., CheXNet, arXiv:1711.05225, 2017.
4. Huang et al., DenseNet, CVPR 2017.
5. Rahman et al., *Applied Sciences* 10(9):3233, 2020.
6. Selvaraju et al., Grad-CAM, ICCV 2017.
7. Zuiderveld, CLAHE, *Graphics Gems IV*, 1994.

## Contact

Deepak Pantur
