# 🧠 3D Intracranial Aneurysm Segmentation in CTA

A deep learning framework for **3D intracranial aneurysm segmentation** from **Computed Tomography Angiography (CTA)** using an **SE-Res18-UNet** (a 3D U-Net with a ResNet-18 encoder and squeeze-and-excitation blocks). This project investigates how different **HU clipping (windowing) strategies** and **3D patch sizes** influence segmentation performance, with a focus on small aneurysms.

---

## 📖 Overview

Intracranial aneurysm segmentation is a challenging medical image analysis task due to the small size of aneurysms, complex vascular anatomy, and the low contrast of CTA images.

Since the HU range given to the network directly affects the visibility of anatomical structures, this project explores how different HU clipping approaches impact the performance of a 3D segmentation network. We also investigate how the amount of spatial context, controlled through different patch sizes, influences segmentation quality, in addition to the effects of lesion size, shape and location.

All experiments share the same network, loss, training schedule, data split, random seed and volume shuffling order, so differences between runs come from the HU input strategy and the patch size only.

---

## 📂 Dataset Structure

The dataset is organized on a **per-patient** basis. Each patient has a dedicated folder containing the CTA volume and one or more corresponding aneurysm segmentation masks.

```text
Dataset/
├── Patient_001/
│   ├── Patient_001.nii
│   ├── Patient_001_@5_@MCA_@Saccular_label.nii
│   └── Patient_001_@250_@ACOM_@Fusiform_label.nii
│
├── Patient_002/
│   ├── Patient_002.nii
│   └── Patient_002_@60_@ICA_@Saccular_label.nii
│
└── ...
```

### 📄 File Naming Convention

**CTA Volume**

```text
PatientName.nii
```

**Segmentation Label**

```text
PatientName_@<LesionSize>_@<LesionLocation>_@<LesionShape>_label.nii
```

Where:

| Field | Description |
|-------|-------------|
| `PatientName` | Unique patient identifier |
| `LesionSize` | Size of the aneurysm |
| `LesionLocation` | Anatomical location of the aneurysm |
| `LesionShape` | Morphological type of the aneurysm |
| `label` | Binary segmentation mask |

### 📝 Notes

- 📁 Each patient folder contains **one CTA volume**.
- 🧠 A patient may have **one or multiple aneurysms**.
- 🏷️ Each aneurysm is stored as a **separate segmentation label**.
- 📌 Lesion metadata (**size**, **location**, and **shape**) is encoded directly in the label filename, making it easy to filter or analyze specific aneurysm characteristics.
- 🔗 For patients with more than one aneurysm, the labels are merged so that overlaps with other aneurysms in the same patch are covered.
- 🔒 The data are not included in this repository.

---

## 🗂️ Repository Structure

```text
.
├── aneurysm_3Dsegmentation_in_CTA/
│   ├── inputPipeline/
│   │   ├── train_test_split.py   # per-size / per-sample data splitting and tensor loading
│   │   ├── utility.py            # volume reading, cropping, augmentation, normalization
│   │   └── windowing.py          # HU windowing (fixed, random, and other experimental windowing classes)
│   └── model_utility/
│       ├── configuration.py      # weighted sum of losses, layer unfreezing
│       ├── metrics.py            # V-Recall, Dice, Precision, Hausdorff distance, F1
│       └── tuning.py             # Keras Tuner hypermodels
├── run.ipynb                     # data loading, input pipeline, hyperparameter tuning, training
├── evaluate.ipynb                # evaluation per lesion-size group
├── requirement.txt
├── LICENCE
└── README.md
```

---

## 🚀 Pipeline

Every experiment follows the same workflow:

> **Original CTA Volume → ✂️ Crop / Patch Extraction → 🔄 Augmentation → 🪟 HU Clipping → 🧠 SE-Res18-UNet → 🎯 Segmentation**

### 📝 Notes

- The only difference between the pipelines is the HU clipping strategy.
- Patches are extracted with the aneurysm at the patch center.
- Augmentation (random flips on each axis, and rotation in the axial plane) is applied before clipping. Empty corners created by rotation are filled with −1024 HU for images and 0 for labels.

---

### 🔹 1. No Window (Baseline)

The full HU range (0–3071) is normalized and used as input.

### 🔹 2. Fixed Window

A single window is applied to all volumes. Its level and width are computed from the aneurysm voxels of the training volumes (per-lesion interquartile range, then the median across lesions), giving a level of 274 HU and a width of 395 HU.

```text
x' = (clip(x, L - W/2, L + W/2) - (L - W/2)) / W
```

### 🔹 3. Random Windowing 🎲

The window level and width are sampled randomly around the fixed window during training, as intensity augmentation, to make the model robust to variation in contrast enhancement. Two sampling ranges are compared:

- **Random (25–75):** 25th–75th percentile range of the per-lesion levels and widths
- **Random (40–60):** 40th–60th percentile range

---

## 📦 Patch Size Investigation

To evaluate the influence of spatial context, each pipeline is trained using three volumetric patch sizes.

| Patch Size | Description |
|------------|-------------|
| **32 × 32 × 32** | Fine local anatomical details with limited context |
| **64 × 64 × 64** | Balanced local detail and global context |
| **128 × 128 × 128** | Larger anatomical context with higher memory requirements |

This comparison helps analyze the trade-offs between:

- Segmentation accuracy
- Spatial context
- GPU memory consumption
- Computational efficiency

---

## 🏗️ Model and Training

- **Network:** SE-Res18-UNet, a 3D U-Net with a ResNet-18 encoder and squeeze-and-excitation (SE) blocks, built with [segmentation_models_3D](https://github.com/ZFTurbo/segmentation_models_3D)
- **Loss:** weighted binary focal loss + Dice loss
- **Hyperparameter tuning:** Keras Tuner on patch size 128 (number of unfrozen layers, focal foreground coefficient, Dice/focal weights), kept the same for all patch sizes
- **Schedule:** 500 epochs, learning rate 5e-4, reduced to 1e-4 after 167 epochs and to 1e-5 after another 167 epochs
- **Hardware:** NVIDIA RTX 3060, 12 GB

---

## 📏 Evaluation

- **V-Recall** (voxel-level recall), **DSC** (Dice similarity coefficient) and **Precision**
- Reported for all aneurysms and by lesion volume: small (< 50 mm³), medium (50–200 mm³) and large (> 200 mm³)

---

## ✨ Features

- Automatic volume cropping and aneurysm-centered patch extraction
- Baseline, fixed and random HU clipping
- Two random windowing sampling ranges
- Configurable 3D patch sizes (32, 64, 128)
- On-the-fly flip and rotation augmentation
- Comparative experiment framework
- Intracranial aneurysm CTA segmentation

---

## ⚙️ Requirements

Typical dependencies include:

- Python
- TensorFlow
- Keras
- segmentation_models_3D
- Keras Tuner
- NumPy
- nibabel
- SciPy
- surface-distance

Install the required packages using:

```bash
pip install -r requirement.txt
```

---

## ▶️ Usage

1. Clone the repository and install the requirements:

   ```bash
   git clone https://github.com/Amirali-Tj/3D-aneurysm-segmentation-in-CTA.git
   cd 3D-aneurysm-segmentation-in-CTA
   pip install -r requirement.txt
   ```

2. Place your data in the structure described in [Dataset Structure](#-dataset-structure) (the notebooks read it from `data/CTA nii`).
3. Open `run.ipynb` to split the data per lesion size and per sample, build the input pipeline (cropping, augmentation, HU clipping), tune the hyperparameters with Keras Tuner, and train the SE-Res18-UNet.
4. Open `evaluate.ipynb` to evaluate the trained models on the test set for all, small, medium and large aneurysms.

---

## 📚 References

1. Ronneberger, O., Fischer, P., Brox, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
2. He, K., Zhang, X., Ren, S., Sun, J. *Deep Residual Learning for Image Recognition.* CVPR 2016.
3. Hu, J., Shen, L., Sun, G. *Squeeze-and-Excitation Networks.* CVPR 2018.
4. Solovyev, R., Kalinin, A. A., Gabruseva, T. *3D convolutional neural networks for stitching and segmentation of medical images* (segmentation_models_3D). Computers in Biology and Medicine 141:105089, 2022.
5. Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. *Focal Loss for Dense Object Detection.* ICCV 2017.
6. Østmo, E. A., et al. *Random Window Augmentations for Deep Learning Robustness in CT and Liver Tumor Segmentation.* arXiv:2510.08116.
7. Zhu, et al. *Deep learning-based recognition and segmentation of intracranial aneurysms under small sample size.* Frontiers in Physiology, 2022.
8. Chollet, F., et al. *Keras.* 2015. https://keras.io
9. Abadi, M., et al. *TensorFlow: A System for Large-Scale Machine Learning.* OSDI 2016, pp. 265–283.
10. O'Malley, T., et al. *KerasTuner.* 2019. https://github.com/keras-team/keras-tuner

---

## 📄 License

This project is licensed under the MIT License. See the [LICENCE](LICENCE) file for details.
