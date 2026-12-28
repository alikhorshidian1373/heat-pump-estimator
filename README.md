# Heat pump performance estimator

How much heat does a UK home need, and how much electricity would an air source heat pump use? This web app
answers both for a typical year of local weather, with an honest range, using machine learning models trained on
219 UK homes with heat and electricity meters on their heat pumps.

Live site: *https://heat-pump-estimator.streamlit.app*

## What the user gets

- **Yearly electricity, heat delivered and seasonal efficiency (SPF)**, each with an 80% or 90% range.
- **Month by month**: heat, electricity and efficiency through the year.
- **Indoor temperature**: how yearly electricity changes for a warmer or cooler home, as a range.
- **Controls and hot water**: how settings such as weather compensation or the hot water temperature relate to
  electricity use in the monitored homes.
- **A benchmark for after installation**: only about 1 in 10 monitored homes had an SPF below its 80% range, so a
  lower measured value is a reason to have the system checked (not proof of a fault).
- Optional: yearly cost at the user's own electricity price.

Inputs are a postcode (or coordinates), property type, age band and floor area (Level 1). With a design from an
installer (heat loss, flow temperature, heat pump size, emitters, refrigerant) the estimate uses Level 2, and
controls and hot water settings can be added.

## How it works

| Step | Method |
|---|---|
| Data | 219 UK homes with air source heat pumps on HeatpumpMonitor.org, 133,510 home-days (on average about 1.7 years per home), downloaded on 15 December 2026. |
| Which homes | Approved (MID) meters, at least 330 days in the last year, no data quality flag, a complete design description, a room temperature sensor. Hybrid systems, systems with a backup heater and one home with a metering problem were left out. |
| Weather | ERA5 daily weather for 2016 to 2025 via Open-Meteo, at the centre of the 0.25 degree grid cell of the home (the same rule as for the monitored homes). The temperature is moved to the height of the home (0.65 °C colder per 100 m). |
| Heat model | Physics degree-day model corrected by a random forest, at both levels. |
| Efficiency model | LightGBM, which learns the daily electricity per unit of heat (the inverse of the COP), using weather, home, design, the day's heat and, at Level 2, controls and hot water settings. |
| Electricity | Daily heat / daily efficiency, summed for each year, averaged over 2016 to 2025. |
| Ranges | Each home was predicted by models that had never seen it (5 groups of homes). The ranges are the spread of those errors, separately for small, medium and large homes. |
| Indoor temperature | A range between the effect seen in the monitored homes and the physics effect. The main numbers use the middle. |

## Accuracy

Every home was predicted by models that had never seen it. The typical error of yearly electricity per home is about
20%, and the 80% range holds for about 8 in 10 homes. All numbers are in `models/MODEL_CARD.md`.

Version 0.6 (December 2026) corrected the Level 2 heat model, which gave too little heat on days below about 2 °C.

## Limits

- The monitored homes mostly have well-designed and well-commissioned systems (typical SPF 4.08). The estimates
  describe what such a system can achieve. In the UK government trial of 2020 to 2023 (Electrification of
  Heat, 428 air source heat pumps), the average SPF was 2.81; the app also shows electricity at that efficiency.
- Differences in efficiency between well-installed systems could not be predicted before installation. The yearly
  electricity is about as accurate as using a typical efficiency; the efficiency model adds the monthly pattern and
  the what-if answers. The range mostly reflects uncertainty in the heat demand of the home.
- Controls and hot water results are associations seen in the monitored homes, not guaranteed effects.
- UK houses and bungalows with air source heat pumps only. Flats are not covered. Homes much larger or more unusual
  than the monitored homes get a warning.
- This is an estimate for a home as described, not a heating design tool or a quote. Small changes of the heat loss or
  the heat pump size change the result in steps, and less than physics would.
- The range is set per size group (small, medium, large), so it can jump at the border of two groups. The app says so
  when a home is close to a border.

## Run it on your computer

Python 3.13 is recommended (the models were saved with scikit-learn 1.6.1 under Python 3.13).

```
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. Add `?example=1` to the address to load the example home.

Offline check of the models:

```
python tests/test_example.py
```

## Put it online (Streamlit Community Cloud, free)

1. Create a GitHub repository and upload all files of this folder (keep the folder structure).
2. Sign in at https://share.streamlit.io with your GitHub account.
3. Choose **Create app**, then your repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose Python 3.13.
5. Press **Deploy**. Every later change on GitHub updates the site automatically.

`packages.txt` installs the system library that LightGBM needs on the server.

## Use the library in Python

```python
import hpm_tool

tool = hpm_tool.load('models')
home = {'latitude': 53.48, 'longitude': -2.24, 'floor_area': 100, 'age': '1940-1982',
        'property': 'semi_or_end', 'heat_loss': 6.0, 'flow_temp': 45, 'design_temp': -3,
        'hp_output': 7, 'emitters': ['new_rad'], 'refrigerant': 'R290'}
result = hpm_tool.predict_home(tool, home, 'Level 2')
hpm_tool.print_report(result, 'My home')
```

## Files

| File | Content |
|---|---|
| `app.py` | The web app (Streamlit) |
| `hpm_tool.py` | The prediction library (version 0.6) |
| `models/` | Trained models, model card, settings, interval factors and the ranges of the training data |
| `weather_cache/` | Saved weather for the example home, so the example works offline |
| `tests/test_example.py` | Offline check that the models give the expected numbers |
| `requirements.txt`, `packages.txt` | Python packages and system library for the server |
| `.streamlit/config.toml` | Colours and page settings |

## Data sources and licences

- Heat pump data: HeatpumpMonitor.org, CC BY 4.0.
- Weather: ERA5 (Copernicus Climate Change Service) via the Open-Meteo API, CC BY 4.0. The free Open-Meteo API is for
  non-commercial use only; a commercial site needs an Open-Meteo subscription. Ten years of weather count as many
  requests, so the free limit allows only some tens of new places per day. Places in the same grid cell share one
  download, and results are kept in memory for 30 days.
- Postcode lookup: postcodes.io. See postcodes.io for the attribution of the underlying ONS, Ordnance Survey and
  Royal Mail data.
- Code: MIT licence (see `LICENSE`).

## Author

*Ali Khorshidian*, 2026.
