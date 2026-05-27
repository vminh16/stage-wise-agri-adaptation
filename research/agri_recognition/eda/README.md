# TLU States EDA

This folder contains exploratory data analysis utilities and generated audit
artifacts for `data/tlu-states`.

The current research decision is to treat each image folder as one independent
class for the main recognition task. Product-level grouping is kept as analysis
metadata, not as the primary training label.

Run:

```powershell
python -m unittest tests.test_tlu_states_eda -v
python research/agri_recognition/eda/dataset_audit.py --root data/tlu-states --output-dir research/agri_recognition/eda/outputs
```

Primary notebook:

- `tlu_states_dataset_eda.ipynb`

Expected outputs:

- `audit_summary.md`
- `audit_summary.json`
- `folder_class_counts.csv`
- `product_counts.csv`
- `extension_counts.csv`
