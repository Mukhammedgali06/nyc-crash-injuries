# Which New York City crashes injure people?

*Course project: SDS 307 Modern Regression Analysis, Homework 2 · Python · individual work*

**Code:** [`nyc_crash_injury_logistic_regression.ipynb`](nyc_crash_injury_logistic_regression.ipynb) · **Data:** [`data/h9gi-nx95.csv`](data/)

## Question

When the police record a car crash in New York City, can the details in the report (time, place, type of vehicle and the main cause) tell us whether anyone was hurt? And which of these details raise the chance of an injury the most?

## Data

- **Source:** NYC Open Data, [Motor Vehicle Collisions – Crashes](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95), public. The file in `data/` is a CSV export of the 5,000 most recent crashes (29 Oct – 18 Nov 2026), downloaded on 18 Nov 2026.
- **One row** = one police-reported crash.
- **Size:** 5,000 rows and 29 columns before cleaning; **4,839 rows** after removing 161 crashes with a missing location.
- **Target:** injury = 1 if at least one person was injured (48% of crashes), otherwise 0.
- **Features (8):** hour, weekend or not, number of vehicles, latitude, longitude, borough, main cause and vehicle type. Messy free-text vehicle types were grouped into 5 classes, and 30 rare causes were merged into one group. After turning the categories into 0/1 columns there are 31 features.

## Method

- **Logistic regression,** because the answer is yes or no and the model gives a probability between 0 and 1. Each coefficient can also be turned into an *odds ratio* ("how many times higher are the odds of injury"), which is easy to explain.
- A **simple model** with 2 features (two-wheeler, failure to yield), then a **full model** with all 31.
- **No data leakage:** injury and death counts were never used as features. The data were split 70% training / 30% test, keeping the same injury share in both, and the scaling was learned from training data only.
- **Regularization:** the penalty C (= 1/λ) was compared at 0.01, 1 and 100, to see whether shrinking the coefficients helps.

## Main result

The full model is right for **63.6%** of test crashes, against 51.9% for a model that always guesses "no injury". **Failure to yield** (about **11×** the odds of injury) and **two-wheeler crashes** such as bikes, e-bikes and motorcycles (about **9×**) matter most, because these crashes usually involve someone with no protection. But the model finds only 45% of the injury crashes, so it is better at spotting safe crashes than dangerous ones.

![Share of crashes with an injury by vehicle group](figures/fig1_injury_by_vehicle.png)

*87% of crashes involving a two-wheeler injure someone, against 43–49% for cars, SUVs and trucks.*

## What I learned

Beating the baseline is not the same as being useful: the model misses more than half of the injury crashes, so I would next lower the 0.5 decision threshold or add class weights. I also learned to convert odds ratios for standardized 0/1 features back to a plain "yes vs no" comparison.

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook nyc_crash_injury_logistic_regression.ipynb   # then Run All
```
