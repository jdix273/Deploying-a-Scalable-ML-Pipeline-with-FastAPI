# Census Income Prediction API

This project trains a classification model on Census income data
and serves predictions through FastAPI. The model predicts whether
a person's annual income is above $50,000 or at most $50,000.

## Repository

https://github.com/jdix273/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

## Setup

The project was developed using Python 3.10.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install flake8
```

## Train the Model

From the project directory, run:

```bash
python train_model.py
```

The script loads and cleans the data, creates an 80/20 stratified
train-test split, and trains a Random Forest classifier.

It saves the compressed model and encoders in the model folder.
Performance results for categorical data slices are saved in
slice_output.txt.

## Model Results

The model achieved the following results on the test set for
the >50K class:

- Precision: 0.7338
- Recall: 0.6365
- F1: 0.6817

See model_card.md for more information about the model, data,
and limitations.

## Run the Tests

```bash
python -m pytest test_ml.py -v
```

The test suite includes nine tests covering model training,
predictions, saving and loading, preprocessing, metrics,
slice evaluation, and income label conversion.

Check code formatting with:

```bash
python -m flake8 . --count --max-complexity=10 --max-line-length=127 --statistics
```

GitHub Actions runs pytest and Flake8 on each push.

## Run the API

Start the API from the project directory:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Keep the server running and open a second terminal in the
project directory. Run:

```bash
python local_api.py
```

The script sends a GET request to / and a POST request to /data/.
It prints the status codes, welcome message, and income prediction.

Interactive API documentation is available at
http://127.0.0.1:8000/docs while the server is running.

## Screenshots

The screenshots folder contains:

- local_api.png: successful GET and POST requests.
- unit_test.png: all nine unit tests passing.
- continuous_integration.png: a successful GitHub Actions run.