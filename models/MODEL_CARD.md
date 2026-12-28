# Model card

Models version 0.6.0, trained on data downloaded on 2026-12-15. This file is written together with the models.

## Data

219 UK homes with air source heat pumps on HeatpumpMonitor.org, 133,510 home-days with metered heat and
electricity. Weather: ERA5 via Open-Meteo at the centre of the 0.25 degree grid cell of each home, with the temperature moved to the height of the home.

## Accuracy

Every home was predicted by models that had never seen it. The test was done with three different groupings of the
homes; the table gives the lowest and highest result.

| | Level 1 (home only) | Level 2 (with the design) |
|---|---|---|
| Typical error of yearly heat per home | 18 to 20% | 18% |
| Typical error of yearly electricity per home | 20 to 21% | 18 to 19% |
| Homes inside their 80% range | 82 to 83% | 81 to 83% |
| Width of the 80% range (% of the estimate) | 78 to 87% | 73 to 78% |
| Homes inside their 90% range | 90 to 92% | 91 to 94% |
| Width of the 90% range (% of the estimate) | 111 to 119% | 98 to 102% |

Without any model (the typical electricity use of other homes), the 80% range would be about 112% wide.

- The gain from the design (Level 2 compared with Level 1) is small, and with this number of homes it is not certain.
- Middle estimate of the efficiency compared with the measured one: -5% to +2%, depending on the month. The ranges allow for this.
- Heat model: a physics degree-day model corrected by a random forest, at both levels. Until version 0.5 the
  Level 2 heat model was a random forest alone, which gave too little heat on days below about 2 °C.
- Efficiency model: learns electricity per unit of heat.

## Indoor temperature

Effect seen in the monitored homes: 6.85% more heat per °C (95% CI 3.45 to 10.36, 208 homes after sensor checks).
Physics effect: 12.31% per °C. The tool uses the middle of the two.
