# Questions about the Spark experiment

### Why not always use one core?

That is a reasonable choice if price is the only objective on a small workload. With the driver included, the one-core setting costs $0.09 per hour under our tariff, compared with $0.21 for four executor cores. On the original TPC-H Q18 data the fixed one-core configuration averaged 19.65 s, compared with 13.65 s at the default. It also used about 8.7% more package energy. The selected Q18 setting kept four executor cores and changed the shuffle partition count and adaptive execution. We should show that query alongside the three cases where the search used one core.

### Does the graph model actually help?

We evaluate prediction accuracy and the quality of the final search separately. GraphSAGE made a substantial error on Q18. It predicted 10.23 s for the initial configuration and observed 19.17 s. The final search could use that observation when choosing later trials.

Across the four original test queries, mean regret fell from 0.001041 without graph initialization to 0.000802 with it. The method without graph initialization achieved slightly higher hypervolume. Both searches had ten trials. With one optimization seed and four templates we cannot attribute a consistent advantage to the graph model. The [model checks](README.md) compare GraphSAGE and Ridge on the same configurations.

### Is the method zero-history if it uses ten trials?

The initial recommendation is zero-history for that query. It uses a physical plan, input metadata and a model trained on other query templates. We saved the four [forecasts](data/frozen.json) before any held-out application ran. Trial 1 evaluates that prediction. Trials 2 through 10 form a search that can use observations from the query. The final selected configuration therefore has a different evidence base from the first choice.

### Is it worth paying for the search?

It depends on how often the query runs and which objective matters. Q62 would need about ten further uses to recover the modeled cost and 225 to recover the CPU energy under the original point estimates. HiBench Join had no energy break-even. These projections assume the measured differences persist. The [break-even table](README.md) lists all four queries.

### What changed in the follow-up?

The original Ubuntu study measured CPU package energy. The WSL worker has no accessible package counter. We use WSL to repeat deployment settings, validate outputs and compare timing and modeled cost. Randomizing the execution order checks sensitivity to run order. Repeating model fits checks sensitivity to training seeds. Neither procedure repeats the full online optimizer with multiple seeds. We keep those claims separate.
