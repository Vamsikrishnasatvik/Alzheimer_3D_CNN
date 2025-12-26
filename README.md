Alzheimer’s Disease Detection Using 3D Convolutional Neural Networks and Grad-CAM
1. Introduction

Alzheimer’s disease is a progressive neurodegenerative disorder that affects memory, cognition, and daily functioning. Early detection plays a critical role in slowing disease progression and improving patient care. Magnetic Resonance Imaging (MRI) is widely used to analyze structural changes in the brain associated with Alzheimer’s disease.

This project presents an automated framework for Alzheimer’s disease detection using three-dimensional Convolutional Neural Networks (3D CNNs) applied to brain MRI volumes. In addition to classification, the system incorporates Gradient-weighted Class Activation Mapping (Grad-CAM) to provide visual explanations of model predictions, improving interpretability and trustworthiness.

2. Dataset Description

The project uses the OASIS-1 (Open Access Series of Imaging Studies) dataset, which contains cross-sectional T1-weighted brain MRI scans.

Dataset details:

Total subjects: 416

Alzheimer’s Disease (AD): 100 subjects

Cognitively Normal (CN): 336 subjects

Imaging modality: T1-weighted MRI

Data format: NIfTI (.nii.gz)

The dataset is publicly available for academic use. Due to data size and privacy considerations, MRI data are not included in this repository.

3. Project Objectives

The main objectives of this project are:

To develop a 3D CNN-based model for Alzheimer’s disease classification using MRI volumes

To perform standardized preprocessing of MRI data suitable for deep learning

To evaluate model performance using scan-level and subject-level metrics

To apply Grad-CAM to interpret model decisions and identify important brain regions

4. System Overview

The overall workflow of the system consists of the following stages:

Raw MRI data acquisition from the OASIS dataset

Conversion of raw MRI files to NIfTI format

Label assignment based on clinical diagnosis (AD or CN)

MRI preprocessing, including resizing and intensity normalization

Training of a 3D CNN model for binary classification

Model evaluation using standard performance metrics

Explainability using Grad-CAM visualizations

5. Project Structure
Alzheimer_3D_CNN/
│
├── 0_setup_env.txt
├── 1_convert_to_nifti.py
├── 2_create_labelled_dataset.py
├── 3_preprocess_oasis.py
├── 4_make_splits.py
│
├── oasis_dataset.py
├── train_3dcnn.py
├── evaluate_model.py
├── gradcam_3d.py
│
├── test_loader.py
├── inspect_sample.py
├── check_processed_nan.py
├── view_input_mri.py
│
├── README_RUN_ORDER.txt
└── README.md

6. Data Preprocessing

Each MRI volume undergoes the following preprocessing steps:

Resizing to a fixed resolution of 96 × 112 × 96 voxels

Intensity normalization using z-score normalization

Validation to ensure no NaN or infinite values exist in the data

These steps ensure consistent input dimensions and stable model training.

7. Model Architecture

The classification model is a custom 3D CNN consisting of:

Multiple 3D convolutional layers with ReLU activation

Max-pooling layers for spatial downsampling

Fully connected layers for final classification

Binary output representing AD or CN

The model is trained using cross-entropy loss and optimized using the Adam optimizer.

8. Training and Evaluation

The dataset is split at the subject level into:

Training set: 70%

Validation set: 15%

Test set: 15%

Performance is evaluated using:

Accuracy

Precision

Recall

F1-score

Confusion matrix

Both scan-level and subject-level evaluations are reported to ensure robustness.

9. Explainability Using Grad-CAM

Grad-CAM is applied to the final convolutional layer of the trained 3D CNN. It produces heatmaps that highlight regions of the brain contributing most to the model’s prediction.

The Grad-CAM outputs are overlaid on central MRI slices and saved as image files for visualization. This step improves interpretability and provides insight into the learned features.

10. Results Summary

The trained model achieves:

Scan-level accuracy of approximately 80%

Subject-level accuracy of approximately 81%

The model demonstrates strong performance in identifying cognitively normal subjects, while recall for Alzheimer’s disease is lower due to class imbalance.

11. Utility Scripts

Additional scripts are included to ensure data quality and debugging:

inspect_sample.py for inspecting MRI volume statistics

check_processed_nan.py for detecting corrupted MRI data

view_input_mri.py for visualizing input MRI slices

These scripts support reliable and reproducible experimentation.

12. How to Run the Project

Scripts should be executed in the following order:

1_convert_to_nifti.py
2_create_labelled_dataset.py
3_preprocess_oasis.py
4_make_splits.py
test_loader.py
train_3dcnn.py
evaluate_model.py
gradcam_3d.py

13. Limitations and Future Work

Class imbalance affects Alzheimer’s disease recall

Only binary classification is performed

Computational cost is high due to 3D data

Future improvements include:

Multi-class classification (CN, MCI, AD)

Attention-based 3D CNNs

Improved imbalance handling

Full 3D Grad-CAM visualization

Cross-dataset validation

14. Disclaimer

This project is intended strictly for academic and research purposes. It is not designed for clinical diagnosis or medical decision-making.