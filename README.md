# Can Prophet Forecast What Iowa Liquor Stores Will Order?

The spirits that Iowa's grocery, liquor and convenience stores (Class E licensees) bought from the state every week, 2012 to 2025: 3,370 stores, 33.3 million invoice lines. Sixty of them are forecast 13 weeks at a time, 32 times, from 2018 to 2025. Five questions:
- how much better than "the same week last year" can a store's weekly purchases be forecast, with Prophet and with a plain regression;
- whether holidays (Thanksgiving, July 4, Christmas ...) are worth a term, and how big their effect is;
- what the spring 2020 break did to the forecasts, and whether leaving it out of training helps;
- how the error depends on a store's size;
- what the raw files get wrong before any forecasting starts.

The questions follow DataCamp's "Store Sales Forecasting with Prophet" (50+ stores, holidays and promotions), answered with a walk-forward test that only ever uses the past. The page with the results and the charts is the build log:

Build log: https://mrrishit909.github.io/projects/iowa-liquor-forecast/

## Data

Iowa Liquor Sales, State of Iowa, Iowa Data Hub (https://data.iowa.gov, files served from idh-be.iowa.gov; the old Socrata resource m3tr-qhgy has moved there and is split into one dataset per year, ids 1249 to 1262 for 2012 to 2025; catalog pages such as https://catalog.data.gov/dataset/iowa-liquor-sales-2024). Publisher: Alcohol Operations Bureau. Each dataset describes itself as "the spirits purchase information of Iowa Class E liquor licensees by product and date of purchase", and its metadata names the licence: Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/). The portal's own terms-of-use page could not be fetched (it returns 404), so CC BY 4.0 as stated in the metadata is the licence relied on. Cite: State of Iowa, Iowa Liquor Sales, Iowa Data Hub, accessed 2026-10-04. The files are 9.4 GB (checksums in `results/pull.json`) and are not committed; `download.py` fetches them (2021 and 2024 through the json endpoint, because the csv endpoint answers with an empty body) and `aggregate.py` reduces them to weekly and monthly sums per store (the aggregates are not committed either; `results/` holds only the small tables below, plus the forecasts of 60 stores).

```
./venv/bin/pip install pandas numpy duckdb prophet matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/raw/*.zip   (about 30 minutes)
./venv/bin/python aggregate.py   # data/agg/*.csv   (about 3 minutes)
./venv/bin/python analyze.py     # results/*        (about 10 minutes, Prophet is the slow part)
./venv/bin/python check.py       # a few minutes, plain Python
./venv/bin/python verify_prophet.py   # refits 16 Prophet forecasts to compare with the stored ones
./venv/bin/python charts.py
```

## Steps

1. **Download** the 14 yearly files with their checksums.
2. **Audit and aggregate.** Whole-row duplicates are removed (see Results), then sums per store and week, store and month, item and month, and day.
3. **Pick the stores.** Of 3,370 stores, 477 bought something in every month from January 2014 to December 2025; 60 are taken at evenly spaced ranks of their 2014-2016 purchases (the top 20 are "large", the next 20 "medium", the bottom 20 "small").
4. **Walk forward.** At 32 origins, every 13 weeks from 1 January 2018, each model is fitted on the weeks before the origin and forecasts the next 13 weeks, so the test weeks tile 2018 to 2025 without a gap. Six models: seasonal naive (the same week 52 weeks earlier); a regression on a trend, 10 yearly Fourier pairs (as many as Prophet's default) and nothing else; the same plus holiday terms (for nine holidays, one indicator for the week before and one for the week of); Prophet; Prophet with the same holidays; and Prophet with holidays trained on the 2020 break weeks too. Nothing is tuned. The 13 weeks of 16 March to 1 June 2020 are left out of training for every later origin.
5. **Score** by WAPE (the sum of absolute errors over the sum of actual purchases), by model, store size, year, holiday week and period, store by store with a sign test, and the in-sample holiday effects.
6. **Check.** `check.py` recomputes everything in plain Python: 728,815 numbers.
7. **Charts.**

## Results

- **The files repeat themselves.** 36,000,732 raw lines, of which 2,742,772 repeat another line exactly (on the twelve columns read), all in the files of 2020 to 2023 and 2025 (2020: 3,360,151 raw lines, 2,614,365 distinct). Taken at face value, the files would put 2020 purchases at 3.36 million lines instead of 2.61. In 2025 an invoice id stops being one line (2,490,613 lines, fewer ids), so the removal is on whole rows, never on the id. 15,097 lines have zero or negative dollars (returns and credits) and are kept.
- **A weekly store series is lumpy.** The 60 stores had no purchase in 7.7% of their store-weeks (1.2% for the large ones, 18.1% for the small). They are 9.0% of all purchases in 2018 to 2025.
- **Weekly: the calendar models cut the error of last year's week by 18%.** The seasonal naive forecast has a weekly WAPE of 43.4%; the regression with calendar terms only, 35.7%; Prophet, 35.7%. The calendar regression and Prophet are level; Prophet beats the seasonal naive in 59 of 60 stores, Prophet with holidays in 59 and the regression with holidays in 60.
- **A quarter's total: hardly.** Summing each store's 13 forecast weeks, the WAPE is 13.9% for the seasonal naive, 13.7% for the calendar regression and 13.0% for Prophet, 6% better than the naive. Most of the weekly error is the timing of orders, not the level. From 2022 on the seasonal naive beats the calendar regression every year (2025: 12.0% against 17.1%), probably because the regression's trend runs on after purchases stop growing (not tested); the four models also over-forecast by 2.0% to 2.6% against −0.6% for the naive.
- **Stores buy ahead of holidays: Thanksgiving, July 4, Memorial Day, Labor Day.** Fitted on all weeks, a store's purchases are +18% in the week before Thanksgiving and −31% in Thanksgiving week, +14% and −14% around July 4, +11% and −17% around Memorial Day, +11% and −11% around Labor Day, and −20% in New Year's week (average over 60 stores, relative to a normal week). The week of Christmas is −13%, just beyond two standard errors, and the week before (+6%) cannot be told from a normal week; Easter, St Patrick's and the Super Bowl are within noise.
- **But holiday terms do not improve the forecasts.** The weekly WAPE rises from 35.7% to 36.2% for the regression and from 35.7% to 36.2% for Prophet; holidays make the regression better in 11 of 60 stores and Prophet in 8. In holiday weeks themselves the WAPE is 37.0% without and 38.7% with the terms (Prophet 37.1% and 39.7%). Seventeen terms per store, each estimated from a few occurrences, are noisy; another reason may be that the week carrying the stock-up shifts with the weekday of the holiday (not tested).
- **The 2020 break.** In the break weeks the weekly WAPE is 80% for the seasonal naive and 72% for Prophet; 2020 is the worst year for every model (41.5% for Prophet with no holidays, against 35.7% in 2019). Leaving the break out of training helps in 2021 (the quarter totals of Prophet with holidays: 13.2% against 16.7% with it kept) but not in 2020, whose origins after the break are the only ones that differ (23.2% against 20.6%); purchases of all stores that year were 14% above 2019.
- **Smaller stores are harder.** The weekly WAPE of Prophet is 32.0% for the large stores, 49.1% for the medium and 56.8% for the small (seasonal naive: 38.4%, 62.3%, 70.2%); for quarter totals 11.6%, 17.9% and 21.9%, where the small stores gain almost nothing over the naive (22.4%).

## Not done, and caveats

- These are purchases by stores from the state, not shoppers' sales, and only of the off-premises (Class E) licensees; the weekly rhythm is the stores' ordering. Dollars are nominal, not adjusted for inflation.
- The 60 stores are picked from the 477 that bought in every month of 2014 to 2025, so closures and openings are not forecast (survivorship), and their size is judged from 2014 to 2016. The large stores are 81% of the test-period purchases of the 60, so they dominate a pooled WAPE; the store-average WAPE is in `accuracy.csv`.
- Nothing is tuned: Prophet runs on its defaults (multiplicative yearly seasonality), and the regression's ten Fourier pairs were fixed to match Prophet after a first run with four, which was too smooth to follow the early-December rise. Holiday terms with a stronger prior, pooled across stores, or a model of ordering rhythm were not tried.
- The break window (16 March to 1 June 2020) is my choice, and is left out of training only for later origins, as it could only be known afterwards.
- The Prophet forecasts cannot be recomputed without the library, so `check.py` takes them as stored, recomputes every score and checks that the two variants coincide before the break; it refits the seasonal naive and both regressions by hand. `verify_prophet.py` refits 16 (store, origin) pairs with Prophet again: the largest relative difference from the stored forecasts is 1.6e-09 (the stored forecasts carry six decimals).
- The DataCamp item also mentions promotions. The Iowa data has no promotion, discount or shelf-price field (only the state's bottle cost and retail price in the older files), so promotions could not be studied.
- The 2021 and 2024 files come from the json endpoint. Whole-row removal also drops a genuine repeat of an identical line (same invoice, item, bottles and dollars), which cannot be told from a copy.
- The sign tests treat stores as independent although stores in one chain or town share shocks. Only a 13-week horizon on one origin grid was tested. The holiday effects are associations with the calendar, not causes.
- Nothing from the data is committed, only summaries; the licence is as stated above.
