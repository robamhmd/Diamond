# Presentation guide (about 5 minutes)

## Live demo (rehearse once)
1. Before class, double-click `run_windows.bat` and wait for the browser to open.
2. Click an example row, press **Estimate price**, and compare with the actual price.
3. Change only clarity (for example to IF) and estimate again to show its effect. Note that the other inputs stay fixed.
4. Set carat to 9 to show the out-of-range warning.

## Likely questions
**Why log(price)?** Price is very skewed. The log stops expensive stones from dominating the loss.

**Why fit the scaler on training data only?** Otherwise information from validation and test data leaks into training.

**Why AdamW and ReduceLROnPlateau?** AdamW adapts step sizes and applies weight decay separately from the gradient. The scheduler lowers the rate when validation loss stops improving.

**Is it overfitting?** There is a small gap between the curves, but validation loss never rises.

**Why not just use a random forest?** It performs about the same here. The project asks for deep learning, and the network is small.

**What does R² = 0.981 mean?** The model explains about 98% of the variance in test-set prices. It is not "98% accuracy".

**Why is the best epoch the last one?** Validation loss had levelled off; extra epochs changed it negligibly.
