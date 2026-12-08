# Methodology and Technical Notes

## Problem
Estimate a property's listed price from area, bedrooms, bathrooms, age, location and property type. This is a supervised regression task.

## Workflow
1. Validate required columns and target values.
2. Exclude `Property_ID` because it is an identifier.
3. Split into 80% training and 20% test partitions before fitting preprocessing.
4. Impute numeric missing values with the training median and scale numeric columns.
5. Impute categorical missing values with the training mode and one-hot encode categories; unknown categories are ignored.
6. Compare Linear Regression, Decision Tree Regressor and Random Forest Regressor.
7. Select the model using mean 5-fold cross-validation R² on training data.
8. Report test MAE, RMSE and R², and save the fitted preprocessing+model pipeline.
9. Calculate permutation importance on the hold-out split.

## Metrics
- MAE: average absolute prediction error, in the target currency units.
- RMSE: square root of mean squared error; penalizes larger errors more.
- R²: proportion of target variance explained relative to a mean baseline. It can be negative.
- CV R²: cross-validation R² mean and standard deviation on training data.

## Limitations
Only 300 observations and six predictors are available. The dataset's sampling method, geographic market, area unit and collection date are not documented. Results are educational and must not be used for lending, property transactions or investment decisions without external validation. The residual range shown by the app is based on empirical hold-out residual quantiles and is not a calibrated confidence interval. Permutation importance is model- and dataset-dependent and does not establish causality.
