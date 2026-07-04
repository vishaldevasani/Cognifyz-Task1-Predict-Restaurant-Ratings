# Project Report: Predict Restaurant Ratings

Cognifyz Technologies - Machine Learning Internship, Task 1

## 1. Introduction

Restaurant rating platforms collect a large amount of structured information about each restaurant, such as its location, price range, cuisine, and whether it offers services like table booking or online delivery. This project examines whether that structured information alone is enough to reasonably predict a restaurant's aggregate rating, without using review text or any subjective quality measure.

## 2. Objective

The objective is to build a regression model that takes restaurant attributes as input and outputs a predicted aggregate rating, compare multiple models to identify the one that performs best on unseen data, and understand which features drive the prediction.

## 3. Dataset Description

The dataset used is `Dataset.csv`, containing 9,551 restaurant records across 21 columns. It includes identification fields (`Restaurant ID`, `Restaurant Name`), location fields (`City`, `Address`, `Locality`, `Longitude`, `Latitude`), descriptive fields (`Cuisines`, `Currency`), numeric fields (`Average Cost for two`, `Price range`, `Votes`), service flags (`Has Table booking`, `Has Online delivery`, `Is delivering now`), and the target variable (`Aggregate rating`), along with two derived fields (`Rating color`, `Rating text`).

The data is concentrated in Indian cities, particularly New Delhi and the surrounding NCR region, with a much smaller number of restaurants from other countries.

## 4. Data Cleaning

Two issues were found during cleaning:

1. The `Cuisines` column had 9 missing values, which were filled with the placeholder "Not Specified" rather than dropped, since this affects a very small fraction of the data.
2. 2,148 restaurants (about 22% of the dataset) had an `Aggregate rating` of 0, corresponding to a `Rating text` of "Not rated". These restaurants have not accumulated enough votes to receive a rating and do not represent an actual quality score of 0. These rows were removed before modeling, leaving 7,403 usable records.

No duplicate rows were found. `Price range` and the Yes/No service columns did not contain any inconsistent categories. `Restaurant ID` was converted to a string type, since it is only used as an identifier and should not be treated as a numeric feature.

## 5. Exploratory Data Analysis

Several patterns emerged from the EDA:

- The `Aggregate rating` distribution (after removing unrated restaurants) is centered mostly between 3.0 and 4.0, with a mild left skew.
- New Delhi accounts for the largest share of restaurants by city, and the dataset overall skews strongly toward Indian cities.
- North Indian and Chinese are the most frequently listed cuisines among the top 15.
- `Votes` shows a visible, if somewhat noisy, positive relationship with `Aggregate rating`: restaurants with a very high number of votes are rarely rated below 3.5.
- Restaurants with a higher `Price range` tend to have a higher median rating.
- Both `Has Table booking` and `Has Online delivery` show a positive association with rating, with table booking showing a larger gap between the two categories.
- The correlation heatmap confirmed that `Votes` has the strongest linear correlation with the target among the numeric columns, while `Longitude` and `Latitude` show essentially no correlation.

## 6. Feature Engineering

The following transformations were applied:

- `Has Table booking`, `Has Online delivery`, and `Is delivering now` were mapped from Yes/No text to 1/0 binary values.
- `Cuisines`, which often lists multiple comma-separated values per restaurant, was converted into two new features: `Cuisine Count` (the number of cuisines listed) and `Primary Cuisine` (the first cuisine listed).
- `City` and `Primary Cuisine` were label encoded into numeric form, since one-hot encoding would have created an impractically large number of columns given the number of unique cities and cuisines.
- Identifier and text-heavy columns (`Restaurant ID`, `Restaurant Name`, `Address`, `Locality`, `Locality Verbose`, `Currency`) and columns derived directly from the target (`Rating color`, `Rating text`) were excluded from the feature set.

## 7. Model Building

Four regression models were trained on an 80/20 train-test split (`random_state=42`):

- Linear Regression, as a simple baseline
- Decision Tree Regressor, to capture non-linear splits
- Random Forest Regressor, an ensemble intended to reduce overfitting compared to a single tree
- Gradient Boosting Regressor, which builds trees sequentially to correct prior errors

## 8. Model Evaluation

| Model | MAE | MSE | RMSE | R2 Score |
|---|---|---|---|---|
| Gradient Boosting | 0.2558 | 0.1165 | 0.3414 | 0.6232 |
| Random Forest | 0.2632 | 0.1237 | 0.3516 | 0.6002 |
| Linear Regression | 0.3678 | 0.2148 | 0.4635 | 0.3054 |
| Decision Tree | 0.3448 | 0.2287 | 0.4782 | 0.2606 |

Gradient Boosting Regressor produced the lowest error and highest R2 score and was selected as the final model. The gap between the ensemble models (Random Forest, Gradient Boosting) and the simpler models (Linear Regression, single Decision Tree) suggests that the relationship between the chosen features and rating is meaningfully non-linear.

## 9. Feature Importance

For the Gradient Boosting model, `Votes` was by far the most important feature, followed by `Average Cost for two`, `City Encoded`, and `Primary Cuisine Encoded`. `Cuisine Count`, `Price range`, `Has Online delivery`, and `Has Table booking` contributed comparatively little. This is broadly consistent with the EDA findings, where votes and price-related fields showed the clearest visual relationship with rating.

## 10. Results

The final Gradient Boosting model achieves an R2 score of approximately 0.62 and an RMSE of approximately 0.34 rating points on the held-out test set. Sample predictions on individual restaurants were generally within a few tenths of a point of the actual rating, with larger errors occurring at the extremes of the rating scale.

## 11. Conclusion

The model captures a meaningful portion of what determines a restaurant's aggregate rating using only structured attributes, with the number of votes being the strongest single signal. An R2 of 0.62 also indicates that a substantial share of rating variation is not explained by these features, which is expected, given that the dataset has no direct measure of food quality, service, or customer experience. The results should be read as a reasonable baseline rather than a production-ready rating predictor.

## 12. Future Scope

- Replace label encoding for `City` and `Cuisines` with target or frequency encoding to reduce artificial ordinal assumptions.
- Tune hyperparameters for the Gradient Boosting model (learning rate, number of estimators, tree depth) rather than relying on defaults.
- Incorporate additional data sources, such as customer review text, if available, since this would likely explain more of the remaining rating variation than structured metadata alone.
