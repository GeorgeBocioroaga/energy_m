# Day-ahead power decisions in Germany and Luxembourg

Wind and solar output can push wholesale electricity prices below zero. A battery can charge in those hours and sell power later when demand rises. The system forecasts hourly demand and price to choose a battery schedule and a purchase volume. A larger purchase buffer in high-risk hours can reduce the cost of buying missing power.

**Data** · [EPEX SPOT DE-LU on Kaggle, 2019–2025](https://www.kaggle.com/datasets/williamdennis/de-lu-electricity-market). The open Kaggle dataset contains 61,369 raw rows. The analysis retains 61,368 hourly records in `Europe/Berlin` after removing one boundary row.

## Read the 2025 results

The simulation covers 8,760 hours for a supplier with a 1,000 MW portfolio and a 100 MW / 400 MWh battery.

| Decision | Reference | 2025 result |
|---|---|---|
| Schedule the battery | D-7 uses the price at the same hour one week earlier | €13.81m gross arbitrage, including €1.33m above D-7 |
| Choose how much energy to buy | P50 buys the median demand forecast | €1.48m lower modelled imbalance costs and 43.7% lower average cost on the worst 5% of days |

The combined gross measure is €15.30m before wear. The €2.81m forecast advantage adds the two differences against their separate references. Totals use unrounded inputs. Battery ownership, trading fees and capital costs affect actual returns. The simulator also subtracts wear and remaining imbalance costs from its net value.

## Open the files

- **DE_LU_Energy_Forecasting_Presentation.pptx** opens in PowerPoint. Slides 3 and 4 explain the market and the decision process.
- **Energy_Trading_Desk_Simulator.html** runs offline in a current desktop browser. Change the battery power or wear cost and compare all four strategies. Saved memos always use the reference configuration.
- **DE_LU_Energy_Forecasting.ipynb** opens in Jupyter with saved results. The first code cell lists the tested versions. To reproduce the analysis, use an isolated Python 3.12 environment and run the cells in order. A full run trains models. Place `dataset_de_lu.parquet` beside the notebook or allow the Kaggle download.
- **README.md** contains this guide. **George_Bocioroaga_Data_Science_Assessment.zip** contains these four files. Extract it before opening them.

## What the simulation assumes

The hourly simulation uses a 10:00 Berlin time information cutoff and a noon deadline on the previous day. Quarterly walk-forward refits in January, April, July and October use prior observations, including earlier 2025 quarters. Training excludes the two preceding calendar days. Clock changes affect elapsed hours. Some settings use all of 2024. For a live replay, freeze every setting at the first forecast cutoff and verify weather publication times.

The battery follows the hourly schedule. Block averages only summarise it. At €10/MWh per charge or discharge leg, a new schedule earns €9.77m after wear. The simulator chooses the nearest of three stored plans and applies the selected cost.

Gemini uses `gemini-decision-1` for risk assessment. The primary writer is `gemini-4-hydrogen`. The fallback, `gemini-3.5-flash-lite`, wrote all four saved memos. The 14 checks cover structure, order limits, approximate block energy, risk and wording. They cannot verify every number in free text or certify hourly execution.

Live calls are optional and may incur charges. Without a key, the browser shows saved examples and a notebook rerun uses rules. The notebook searches for a local `.env` in the working directory and its parents. Use an isolated directory and keep credentials private.
