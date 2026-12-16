# Phishing URL Detection - model report dashboard
A Streamlit report of the Hannousse notebook: dataset records, data checks, model comparison, final test and feature checks.

    pip install -r requirements.txt
    streamlit run app.py

`results/` holds the numbers saved from the notebook's steps. To rebuild them from the dataset: `python compute_results.py`
(needs scikit-learn; takes a few minutes). The app needs `dataset_B_05_2020.csv` in the same folder.
