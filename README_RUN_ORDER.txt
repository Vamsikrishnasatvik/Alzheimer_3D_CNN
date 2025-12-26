RUN ORDER (DO NOT CHANGE)

1. Setup environment
   Refer: 0_setup_env.txt

2. Convert OASIS RAW (.img/.hdr) to NIfTI
   python 1_convert_to_nifti.py

3. Create labeled dataset (AD vs CN)
   python 2_create_labelled_dataset.py

4. Preprocess MRI volumes (resize + normalize)
   python 3_preprocess_oasis.py

5. Create train/val/test splits
   python 4_make_splits.py

6. Test dataset loader
   python test_loader.py

7. Train 3D CNN
   python train_3dcnn.py

OPTIONAL:
- inspect_sample.py → inspect MRI statistics
- check_processed_nan.py → check NaN/Inf in data
