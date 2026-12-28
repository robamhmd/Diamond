# Diamond Price Estimator

Professional Training in AI 1: Final Project. A deep learning regression model that estimates the price of a diamond from its physical properties, deployed with Streamlit.

## How to run on Windows

1. Install **Python 3.12 (64-bit)** from https://www.python.org/downloads/windows/ (3.11 and 3.13 also work; newer versions do not).
2. Extract the zip to a short folder such as `C:\diamond`. Do not run it from inside the zip.
3. Double-click **`run_windows.bat`**. The first run installs the libraries; later runs start directly.
4. The app opens in your browser. Keep the black window open while using it.

To run it by hand in Command Prompt, from the project folder:

```
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To retrain, activate the environment and run `python train.py`.

The trained model is included. `python train.py` retrains it from scratch and regenerates all results (about 2 minutes on one CPU core). Numbers can differ very slightly between computers.

## 1. Problem and dataset

Diamond prices depend non-linearly on weight and quality, which makes them hard to judge by eye. The task is **regression**: predict price in US dollars.

- **Source:** the *diamonds* dataset from the R package ggplot2, downloaded from the seaborn data repository (https://github.com/mwaskom/seaborn-data).
- **Size:** 53,940 rows, 9 features and 1 target, no missing values.

| Column | Meaning |
|---|---|
| carat | weight |
| cut | Fair < Good < Very Good < Premium < Ideal |
| color | J (worst) to D (best) |
| clarity | I1 < SI2 < SI1 < VS2 < VS1 < VVS2 < VVS1 < IF |
| depth | total depth percentage, 2z / (x + y) |
| table | width of the top facet relative to the widest point (%) |
| x, y, z | length, width, height (mm) |
| **price** | **target**, US dollars |

![Data exploration (training set)](outputs/data_exploration.png)

Price is strongly right-skewed and rises non-linearly with carat.

**Preprocessing**

1. Removed 146 exact duplicate rows, so copies cannot appear in both training and test data.
2. Removed 22 physically impossible rows (a zero dimension, or y or z of 20 mm or more). 53,772 rows remain.
3. Split 70 / 15 / 15: **37,640 train, 8,066 validation, 8,066 test** (seed 42).
4. Encoded cut, color and clarity as ordered ranks.
5. Standardised all features, and log(price), using the mean and standard deviation of the **training set only**.

## 2. Model

A multilayer perceptron built with TensorFlow/Keras: **9 inputs → 128 → 64 → 32 → 1**, with 11,649 parameters.

- **ReLU** in the hidden layers: adds non-linearity, is cheap, and does not saturate for positive values.
- **Linear** output: regression needs an unbounded value.
- **Loss: mean squared error** on standardised log(price). The log makes errors roughly relative, so expensive stones do not dominate training. Predictions are converted back to dollars with the exponential.

## 3. Optimizer, scheduler and hyperparameters

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 1e-4 |
| Initial learning rate | 3e-3 |
| Scheduler | ReduceLROnPlateau: factor 0.5, patience 6, minimum 1e-5 |
| Batch size | 256 |
| Epochs | 120 |
| Model selection | lowest validation loss |

## 4. Training and validation loss

Both losses are computed after each epoch with the same weights (`outputs/loss_history.csv`).

![Loss curves](outputs/loss_curves.png)

- Both curves fall together, so the model is **not underfitting**.
- The final training loss is 0.0061 and validation loss 0.0078. This is a small generalisation gap. Validation loss never turns upward, so there is **no harmful overfitting**.
- The sharp drops are consistent with the scheduler halving the learning rate. The curves then level off: the model has converged.

## 5. Test results

The test set was not used for training or model selection. All values are in dollars (MSE in dollars squared).

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| **Neural network** | **271** | **297,417** | **545** | **0.981** |
| Random forest | 269 | 313,017 | 559 | 0.980 |
| Linear regression | 461 | 768,616 | 877 | 0.951 |
| Predict the training mean | 3,000 | 15,609,883 | 3,951 | 0.000 |

Half of all predictions are within 4.8% of the true price (median absolute percentage error).

The network clearly beats linear regression. It is **about level with the random forest**: slightly better on RMSE and R², slightly worse on MAE.

![Test predictions](outputs/test_predictions.png)

The task is regression, so the classification metrics and confusion matrix in the requirements do not apply.

## 6. Deployment

`app.py` loads `model/diamond_model.keras` and `model/preprocessing.json`; it never trains. The user enters nine properties and receives a price. It warns about values outside the training range or a depth that contradicts the dimensions, and includes real test-set examples.

## Limitations

- Prices are historical and are not current market values.
- The data lacks certification, fluorescence, shape and seller, which also affect price.
- Errors in dollars are larger for expensive diamonds.
- Results come from one random split.

## Putting the app online (optional)

1. Create a GitHub account and a new repository. Upload the contents of this folder (not the zip, and not `venv`), keeping the `model` and `outputs` folders.
2. Sign in at https://share.streamlit.io with GitHub and click **Create app**.
3. Choose the repository and branch, and set the main file path to `app.py`.
4. Under **Advanced settings**, choose Python 3.12, then click **Deploy**.

Streamlit then shows the public link, ending in `.streamlit.app`.
