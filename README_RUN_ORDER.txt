README_RUN_ORDER.txt

Step 0:
Set up Python virtual environment and install dependencies.

Step 1:
Run 1_convert_to_nifti.py
Converts OASIS raw MRI files to NIfTI format.

Step 2:
Run 2_create_labelled_dataset.py
Creates AD and CN folders based on clinical labels.

Step 3:
Run 3_preprocess_oasis.py
Resizes and normalizes MRI volumes for 3D CNN input.

Step 4:
Run 4_make_splits.py
Creates train/validation/test splits at subject level.

Step 5:
Run train_3dcnn.py
Trains the 3D CNN model.

Step 6:
Run evaluate_model.py
Evaluates model performance on test data.

Step 7:
Run gradcam_3d.py
Generates Grad-CAM visualizations for explainability.
