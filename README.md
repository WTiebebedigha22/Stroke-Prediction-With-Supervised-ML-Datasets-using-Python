# Stroke Prediction Web Application

A Python web application exploring supervised machine-learning approaches to stroke-risk classification.

## Overview

This project combines a Flask web interface with a supervised machine-learning workflow. Users can enter selected health and demographic variables and receive a model-generated classification.

The application is an educational and research project. **It is not a medical device, diagnostic tool or substitute for professional medical assessment.** Predictions may be inaccurate, biased or unsuitable for individual clinical decisions.

## Technology

- Python 3
- Flask
- Supervised machine learning
- HTML, CSS, Bootstrap and JavaScript

The exact model, preprocessing pipeline and input fields are defined by the source code and project dataset.

## Getting started

### Requirements

- Python 3.x
- pip

### Setup

```bash
git clone https://github.com/WTiebebedigha22/Stroke-Prediction-With-Supervised-ML-Datasets-using-Python.git
cd Stroke-Prediction-With-Supervised-ML-Datasets-using-Python
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the application

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Screenshots

Example screenshots are stored in the `Screenshot/` directory, where available.

## Responsible use

- Do not use model output to diagnose, treat or rule out a stroke.
- Do not enter real patient information into an untrusted or publicly hosted instance.
- Document dataset limitations, class imbalance, evaluation metrics and model assumptions.
- Validate any future model changes on appropriate held-out data.

## License

See the repository's license file, if present, for reuse and distribution terms.