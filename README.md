# IDS-MLP — Classification of Network Attacks (MLP)

Short description: Multiclass classification of network attacks using MLP. This repo is prepared for portfolio/GitHub publication.

## Quick start
1. Clone repository
```bash
git clone <REPO_URL>
cd ids-mlp
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```
2. Place dataset parquet files into `data/raw/` (DO NOT commit raw data to Git)
3. Run a sample training (small sample):
```bash
python scripts/train.py --data-dir data/raw --sample-size 10000 --out models/mlp_sample.joblib
```
4. EDA: open `notebooks/EDA.ipynb` (notebook is for exploration only)

## Results
Add metrics, confusion matrix and sample outputs here after training.

## Structure
See repository tree in the template.

## License
MIT
