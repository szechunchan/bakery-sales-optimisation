# Report

## 1. Forecast metric


| **metric**                        | **formula**                                  | **estimated_value** | **unit**                         | reason                                                                                                       |
| --------------------------------- | -------------------------------------------- | ------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Expected demand                   | exp(mu + 0.5 \* sigma^2) - 1                 | 1486987.02          | Buns (total)                     | Provides the central estimate of customer demand for inventory planning.                                     |
| Average expected demand           | Sum of expected demand / number of records   | 44.26               | Buns per outlet-item-day         | Provides the average estimate of customer demand for inventory planning.                                     |
| P10 demand                        | exp(mu + sigma \* Phi^-1(0.10)) - 1          | 24.12               | Average buns per outlet-item-day | Shows a lower-demand scenario and helps assess the risk of over-ordering by looking at the 10th percentile   |
| P90 demand                        | exp(mu + sigma \* Phi^-1(0.90)) - 1          | 68.61               | Average buns per outlet-item-day | Shows a higher-demand scenario and helps assess the risk of under-ordering by looking at the 90th percentile |
| Average prediction interval width | Mean(P90 - P10)                              | 44.49               | Buns                             | Quantifies the absolute uncertainty around each demand forecast                                              |
| Interval width share              | Sum(P90 - P10) / Sum(expected demand) \* 100 | 100.52              | %                                | Normalises forecast uncertainty against expected demand, allowing comparison across items and outlets        |
| Average stockout probability      | Mean(P(D > Q))                               | 18                  | %                                | Estimates the risk that the recommended inventory quantity will be insufficient                              |
| Expected stockout occurrences     | Sum(P(D > Q))                                | 61.08               | Outlet-item-days                 | Translates individual stockout probabilities into an estimated number of affected outlet-item-days           |
| Total recommended trays           | Sum(optimised trays)                         | 148649              | Trays                            | Converts demand forecasts into practical whole-tray ordering quantities                                      |

## 2. Mismatch cost
My estimate of the total mismatch cost of my trays
over the four weeks in `holdout`, all outlets and items: SGD __413323.97__

## 3. Data problems
1) there are 28 outlet closure days. will flag in dataset when forecasting to prevent skewing of demand.
   these are geniune closures as there are no trays ordered on all 30 items for that particular outlet day.
2) There are also 30 cases where sales exceed available stock that was received that day.
   those will be will flagged in dataset when forecasting  as there is no way to tell if the sales/ quantity received was correct
3) there are also significant outliers to trays received and sales for each outlet-item-weekday combination,
   where the data spread is large for these variables. However, they are treated as geninue as there are no further patterns that could explain the large spread.
4) despite not following the offical policy of decreasing orders with repeated leftovers (more than 1 occurence of leftovers in prev 4 weeks),
   there are still cases where leftover is 0 and increasing orders with repeated stockouts (more than 1 occurence of stockout in prev 4 weeks),
   there are still cases where leftover exists.¶records are treated as geninue as policy was not specific as to what constitutes repeatedly sold out
    or leftover. the supervisor may also have the discretion to override store policy in making tray orders
5) sold out rates are unusually high (>30%) this means that demand in historical is censored,
    which means demand may be understatedsince we do not have true demand to train on on those date-outlet-item combinations


## 4. How I got my estimates

1) how the estimates are derived: 
The demand forecasts and mismatch cost estimates are model-based estimates. i trained my model on the 1st 11 months of the historical data
and tested the data on the last month of data (10% of it). i then used a gradient boosting regressor model to forecast demand and using it forecast 
the mismatch cost and the optimal trays to order to get the lowest possible mismatch cost given estimated demand. the model was chosen because 
it can be used as a single global model learning weekday and holiday effects. promo effects were excluded from the main gradient boosting model
but was estimated using beta_promo, using the censored-demand (Tobit-style) likelihood. An estimate was taken of 
the probability distribution of customer demand for each outlet, item and day. i used that distribution to estimate the 
financial consequences of ordering a particular number of buns. some assumptions were made, like the bakery cannot sell more than it receives 
and each tray strictly only can contain 12 items regardless of item code. since the demand was censored in the historical data, (>30% of the time 
had stockouts), i needed a model that can estimate the underlying demand using a log transformed demand: Z=\log(1+D). the model then imputes the 
data for censored demand fitted with a Tobit likelihood. the respective metric formulas are displayed in the table above

mismatch cost is obtained by taking the items' margin if theres a stockout or taking the items' cost if there are leftovers. i then summed all the 
estimated mismatch cost in holdout to obtain 413323.97sgd. 

2) why are the estimates somewhat trustworthy: 
in cell 75, i tested the predicted stockout rate vs the actual historical stockout rate (if no order optimisation was done),
and the difference is 8%. its not too low that may suggest overfitting while not too high that there are significant errors. 
in the following cell, i backtested the p10 and p10-90 and saw that the percentages were similar with 14% and 85% respectively. 
p90 forecast was poor as the model excluded the stockout days as only Observations where all available inventory was sold
were treated as right-censored demand rather than exact sales, since actual customer demand could have exceeded the quantity supplied. 
The initial model was fitted using non-stockout observations, followed by an iterative censored-demand estimation procedure to incorporate 
information from stockout observations.
The P90 estimate represents the modelled demand threshold that is expected to be exceeded in approximately 10% of cases, 
subject to the validity of the distributional assumptions.
The censored demand values are imputed, not observed customer demand. Their reliability is assessed through non-stockout validation, 
censored-likelihood evaluation, chronological backtesting and artificial-censoring experiments.
The approach therefore provides a statistically motivated estimate of otherwise unobserved demand, 
while acknowledging the uncertainty inherent in reconstructing demand beyond available inventory.



## 5. How I used AI tools
<As much detail as possible: which tools you used, for which parts of the work,
and what you checked, changed or rejected. Give specific examples from your 
submission, e.g. the section, question or file, what the tool produced, and 
what you did with it. If you used none, say so.>

I used ChatGPT as an AI-assisted development and review tool, primarily to support Python implementation, 
statistical modelling, debugging and interpretation of results. I treated its outputs as suggestions rather than authoritative answers.
I reviewed the proposed code, checked the underlying statistical assumptions against the bakery dataset and business requirements,
ran the code myself, inspected the results and requested corrections where the outputs were inconsistent or insufficiently justified.

for eg. I used ChatGPT to help structure the exploratory data analysis (EDA) and identify potential data quality issues in the historical 
bakery dataset. i asked for checks on 
- Missing values and duplicate records.
- Uniqueness of the business key (date, outlet_id, item_id).
- Completeness of the outlet-item-date combinations.
- Invalid dates and inconsistent outlet/item names.
- any days that outlets were closed
- impossible business values like more items sold than received
    
i asked for any other business logic/data quality checks that might be useful and included a few:
- Invalid binary indicators for promotions and holidays.
- Price and unit-cost anomalies.
- Impossible sales quantities exceeding available inventory.

i set the data cleaning to just remove the suspicious records from training by a simple filter function. i considered either a simple 60:40 train
test spilt but chatgpt recommended a chronological spilt 90-10 instead. its metric results were better hence i took its recommendation

i asked for these in python and code and reviewed it to see if there any obvious errors/logic errors i rejected certain code suggestions that
were wrong like : 
In the data check section, an initial suggestion to omit the promo price from the model, but i suggested using it then it
auto filtered for when promo price exceeded or or is equal to its regular price.(which is normal business sense)

promo_comparison["promo_price"] >= promo_comparison["regular_median_price"]


but i overided it to check for if its not equal instead according to the rules that was set in the case study: 
promo_price_issues = promo_comparison[
    (promo_comparison["regular_median_price"].notna())
    & (promo_comparison["promo_price"] != promo_comparison["regular_median_price"])
].copy()



i also used it for Demand forecasting methodology and model selection. i asked it for suggestions of models to use,
and picked the gradient boosting model. i used it for inventory tray optimatisation, how to deal with censored data, and the python code 
for all the implementations, only modifying what is obviously wrong ie does not compile properly or the logic is wrong.

