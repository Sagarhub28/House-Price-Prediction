# Data Dictionary

The supplied `data/house_prices.csv` contains 300 rows and 8 columns.

| Column | Meaning | Role |
|---|---|---|
| Property_ID | Unique property identifier | Excluded from predictors |
| Area | Property area (source units not specified) | Numeric predictor |
| Bedrooms | Number of bedrooms | Numeric predictor |
| Bathrooms | Number of bathrooms | Numeric predictor |
| Age | Property age in years (assumed from source description) | Numeric predictor |
| Location | Rural, Suburb, City Center | Categorical predictor |
| Property_Type | Apartment, House, Villa | Categorical predictor |
| Price | Observed property price | Regression target |

The source data does not define the unit of `Area`; do not label it as square feet or square metres without confirmation. Prices are presented in rupees in the project interface based on the supplied project brief.
