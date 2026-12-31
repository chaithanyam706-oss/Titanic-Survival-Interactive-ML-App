# 🚢 Titanic Survival Lab — Project 05

A designed Streamlit web app that loads a saved Decision Tree model and estimates survival probability for an interactive passenger profile.

## Design
- Navy, blue and teal gradient hero banner
- Soft blue/mint background and rounded cards
- Emoji-labelled passenger controls
- Clear prediction metric and probability progress bar
- Responsive Streamlit layout

## Files
- `app.py` — interactive Streamlit application
- `model.joblib` — bundled demonstration model
- `requirements.txt` — required Python packages
- `train_model.py` — retrains and saves the model using the Seaborn Titanic dataset

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important model note
The bundled `model.joblib` is a temporary demonstration model trained on generated practice data because the Titanic dataset could not be downloaded while preparing these files. Before final submission, run `python train_model.py` in an internet-connected environment to replace it with the Titanic Decision Tree model, using the same features and order as Project 04.

## Deploy
Upload all files to a public GitHub repository. In Streamlit Community Cloud, choose the repository and set the main file path to `app.py`.
