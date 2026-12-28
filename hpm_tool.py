"""
hpm_tool: predict heat pump heat, electricity and SPF for a home before installation.

Version 0.6, December 2026:
- The heat model of both levels is a physics (degree-day) model that a random forest corrects. Before, the Level 2
  heat model was a random forest alone, which stopped rising below about 2 C.
Version 0.5, December 2026:
- Height of the home: a note when the home is much higher or lower than the point of the weather data. Models trained
  on height-corrected weather (settings: height_correction) get the temperature at the height of the home.
- Efficiency models that learn electricity per unit of heat (settings: cop_target) are supported.
Version 0.4, December 2026 (after a full check of all steps):
- Weather is taken at the centre of the 0.25 degree ERA5 cell of the home, exactly as for the training homes.
- The Level 2 models use only the inputs that the tool asks for (settings.json lists them).
- A warning for property types that are not in the data (flats), and a note when a home is close to the border of
  two size groups. Clearer wording of the benchmark, the unusual-input notes and the trial comparison.
Version 0.3.2, December 2026: weather for 2016 to 2025 in one request (fetch_weather), and weather can be
passed in (weather_data) so that a web app can keep its own cache. Results are unchanged.
Version 0.3.1, December 2026: SPF shown with two decimals; a note that SPF differences between
well-installed systems could not be predicted before installation; a warning for unusual installation numbers.
Version 0.3, December 2026:
- Level 1 heat model is a hybrid: a physics (degree-day) model plus a random forest that corrects it.
- The Level 2 efficiency model can use installation settings (optional inputs).
- A change of indoor temperature acts on heating days only (outdoor below 15.5 C) and is given as a range:
  lower end from measured homes, upper end from physics; the middle is used for the main numbers.
Models trained on HeatpumpMonitor.org data (CC BY 4.0) with ERA5 weather from Open-Meteo.
Predictions describe performance achievable with good design and commissioning. They are estimates for a home as
described, not a design tool: small changes of the design inputs change the result in steps, and less than physics
would.
"""
import os
import json
import time
import numpy as np
import pandas as pd
import joblib
import requests
import matplotlib.pyplot as plt

VERSION = '0.6.0'
API_URL = 'https://archive-api.open-meteo.com/v1/archive'
WEATHER_YEARS = list(range(2016, 2026))
PAST_SPF = 2.81      # mean measured SPF (H4), Electrification of Heat trial 2020 to 2023, 428 air source heat pumps
GRID = 0.25          # degrees, ERA5 grid
LAPSE = 0.0065       # C per metre: air is this much colder for every metre of height
HEIGHT_NOTE_M = 100  # tell the user when the home is this much higher or lower than the weather point
HEIGHT_URL = 'https://api.open-meteo.com/v1/elevation'
PROPERTY_TYPES = ['detached', 'semi_or_end', 'mid_terrace', 'bungalow']
LEVELS = ['Level 1', 'Level 2']
AGE_CODES = {'pre-1900': 1, '1900-1939': 2, '1940-1982': 3, '1983-2011': 4, '2012+': 5}
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
HEAT_COLS = ['heat_kwh', 'heat_per_m2', 'load_ratio']
CHECK_COLS = {'Level 1': ['floor_area', 'latitude', 'longitude'],
              'Level 2': ['floor_area', 'latitude', 'longitude', 'heat_loss', 'heat_loss_w_per_m2',
                          'hp_output', 'oversizing_ratio', 'flow_temp']}
SIZE_COLS = ['floor_area', 'heat_loss', 'hp_output']
HEATING_LIMIT = 15.5


# ---------- loading ----------

def load(tool_folder):
    with open(os.path.join(tool_folder, 'settings.json')) as f:
        settings = json.load(f)
    models = {}
    for level in LEVELS:
        tag = level.replace('Level ', 'L')
        for kind in ['model1', 'physics1', 'model2']:
            models[(kind, level)] = joblib.load(os.path.join(tool_folder, kind + '_' + tag + '.joblib'))
    ref_path = os.path.join(tool_folder, 'reference.json')
    reference = json.load(open(ref_path)) if os.path.exists(ref_path) else {'indoor_temp': 20.4}
    phys = models[('physics1', 'Level 2')]
    names = settings['B1']['Level 2']
    a = phys.coef_[names.index('design_dd_L2')]
    b = phys.coef_[names.index('hl_solar')]
    solar_k = float(-b / (24 * a)) if (a > 0 and b < 0) else 0.0
    return {'folder': tool_folder, 'settings': settings, 'models': models, 'reference': reference,
            'solar': {'a_design_dd': float(a), 'b_hl_solar': float(b), 'k_per_design_gap': solar_k},
            'factors': pd.read_csv(os.path.join(tool_folder, 'interval_factors.csv')),
            'ranges': pd.read_csv(os.path.join(tool_folder, 'input_ranges.csv'), index_col=0)}


def heat_model(tool, level):
    """'Hybrid (physics + RF)' or 'Random forest'; older settings files have one model for all levels."""
    return tool['settings'].get('heat_model', {}).get(level, tool['settings']['model1'])


def indoor_scales(tool):
    """Share of the physics indoor effect at the lower end, middle and upper end of the range."""
    spec = tool['settings'].get('indoor')
    low = float(spec['scale_low']) if spec else 1.0
    return low, (low + 1) / 2, 1.0


# ---------- weather ----------

def grid_point(lat, lon):
    """Centre of the ERA5 cell of a home. The training homes used the weather of this point, so the tool must too:
    for a point elsewhere in the cell, Open-Meteo shifts the temperature to the height of that point."""
    return float(np.round(lat / GRID) * GRID + 0.0), float(np.round(lon / GRID) * GRID + 0.0)


def weather_file_name(lat, lon):
    la, lo = grid_point(lat, lon)
    return 'weather_' + format(la, '.2f') + '_' + format(lo, '.2f') + '.csv'


def fetch_weather(lat, lon, timeout=120):
    """Daily ERA5 weather for 2016 to 2025 from Open-Meteo at the cell centre, in one request."""
    la, lo = grid_point(lat, lon)
    params = {'latitude': la, 'longitude': lo,
              'start_date': str(WEATHER_YEARS[0]) + '-01-01', 'end_date': str(WEATHER_YEARS[-1]) + '-12-31',
              'hourly': 'temperature_2m,relative_humidity_2m,wind_speed_10m,shortwave_radiation',
              'models': 'era5', 'timezone': 'auto'}
    r = requests.get(API_URL, params=params, timeout=timeout)
    r.raise_for_status()
    h = pd.DataFrame(r.json()['hourly'])
    h['date'] = h['time'].str[:10]
    w = h.groupby('date').agg(
        T_out=('temperature_2m', 'mean'), Tmin_era5=('temperature_2m', 'min'),
        Tmax_era5=('temperature_2m', 'max'), RH_era5=('relative_humidity_2m', 'mean'),
        wind_era5=('wind_speed_10m', 'mean'),
        solar_kwh_m2=('shortwave_radiation', lambda s: s.sum() / 1000)).reset_index()
    w['wind_era5'] = w['wind_era5'] / 3.6
    w['year'] = w['date'].str[:4].astype(int)
    return w


def fetch_height_above_grid(lat, lon, timeout=30):
    """How much higher (m) the home is than the centre of its weather cell, from the Open-Meteo elevation service."""
    la, lo = grid_point(lat, lon)
    r = requests.get(HEIGHT_URL, timeout=timeout, params={'latitude': format(lat, '.4f') + ',' + format(la, '.4f'),
                                                          'longitude': format(lon, '.4f') + ',' + format(lo, '.4f')})
    r.raise_for_status()
    home, grid = r.json()['elevation']
    return float(home) - float(grid)


def to_home_height(w, higher_by_m):
    """Daily weather with the temperatures moved from the height of the weather point to the height of the home."""
    w = w.copy()
    for c in ['T_out', 'Tmin_era5', 'Tmax_era5']:
        w[c] = w[c] - LAPSE * higher_by_m
    return w


def weather(tool, lat, lon):
    """Weather from the tool folder if saved there before, otherwise from Open-Meteo (and saved if possible)."""
    path = os.path.join(tool['folder'], weather_file_name(lat, lon))
    if os.path.exists(path):
        return pd.read_csv(path)
    w = fetch_weather(lat, lon)
    try:
        w.to_csv(path, index=False)
    except OSError:
        pass
    return w


# ---------- inputs (same coding and formulas as the training notebooks) ----------

def home_features(info):
    r = {'latitude': info['latitude'], 'longitude': info['longitude'], 'floor_area': info['floor_area']}
    r['age_code'] = AGE_CODES.get(info.get('age'), np.nan)
    for g in ['detached', 'semi_or_end', 'mid_terrace', 'bungalow', 'other']:
        r['prop_' + g] = int(info.get('property', 'other') == g)
    r['heat_loss'] = info.get('heat_loss', np.nan)
    r['heat_loss_w_per_m2'] = r['heat_loss'] * 1000 / r['floor_area']
    r['flow_temp'] = info.get('flow_temp', np.nan)
    dt = info.get('design_temp', -3.0)
    r['design_temp_fixed'] = dt if -15 <= dt <= 0 else -3.0
    r['hp_output'] = info.get('hp_output', np.nan)
    r['oversizing_ratio'] = r['hp_output'] / r['heat_loss']
    emitters = info.get('emitters', [])
    for e in ['new_rad', 'old_rad', 'ufh', 'fancoil']:
        r['emit_' + e] = int(e in emitters)
    r['emit_unknown'] = int(len(emitters) == 0)
    for g in ['R290', 'R32', 'other']:
        r['ref_' + g] = int(info.get('refrigerant', 'other') == g)
    for c in ['scop_space', 'mcs031_space_spf', 'heat_demand', 'water_heat_demand', 'cylinder_volume',
              'zone_number']:
        r[c] = info.get(c, np.nan)
    r['solar_pv_divert'] = info.get('solar_pv_divert', 0)
    r['T_in'] = 20.0
    return r


def ideal_flow(T_in, T_out, flow_design, T_design):
    ratio = ((T_in - T_out) / (T_in - T_design)).clip(lower=0)
    return T_in + (flow_design - T_in) * ratio ** (1 / 1.3)


def add_day_features(df):
    df = df.copy()
    doy = pd.to_datetime(df['date']).dt.dayofyear
    df['doy_sin'] = np.sin(2 * np.pi * doy / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)
    df['hdd'] = (15.5 - df['T_out']).clip(lower=0)
    df['hdd_in'] = (df['T_in'] - 4.5 - df['T_out']).clip(lower=0)
    df['area_hdd'] = df['floor_area'] * df['hdd']
    df['area_solar'] = df['floor_area'] * df['solar_kwh_m2']
    df['hl_solar'] = df['heat_loss'] * df['solar_kwh_m2']
    df['design_dd_L2'] = df['heat_loss'] * 24 * df['hdd'] / (20 - df['design_temp_fixed'])
    df['design_dd_L3'] = df['heat_loss'] * 24 * df['hdd_in'] / (20 - df['design_temp_fixed'])
    df['annual_hdd'] = df.groupby('system_id')['hdd'].transform('mean') * 365
    df['heat_demand_day'] = df['heat_demand'] * df['hdd'] / df['annual_hdd']
    df['dhw_demand_day'] = df['water_heat_demand'] / 365
    df['no_heat_demand'] = df['heat_demand_day'].isna().astype(int)
    df['no_dhw_demand'] = df['dhw_demand_day'].isna().astype(int)
    df['heat_demand_day'] = df['heat_demand_day'].fillna(0)
    df['dhw_demand_day'] = df['dhw_demand_day'].fillna(0)
    df['flow_ideal_L2'] = ideal_flow(20.0, df['T_out'], df['flow_temp'], df['design_temp_fixed'])
    df['flow_ideal_L3'] = ideal_flow(df['T_in'], df['T_out'], df['flow_temp'], df['design_temp_fixed'])
    for l in ['L2', 'L3']:
        lift = (df['flow_ideal_' + l] - df['T_out']).clip(lower=5)
        df['carnot_' + l] = (df['flow_ideal_' + l] + 273.15) / lift
    return df


# ---------- installation settings (optional, Level 2 efficiency model) ----------

def install_col_name(column, value):
    return column + '_' + ''.join(ch if ch.isalnum() else '_' for ch in value)[:30]


def install_columns(tool, level):
    spec = tool['settings'].get('install')
    return list(spec['columns']) if spec and level in spec['levels'] else []


def match_option(given, options):
    """Return the option the user meant, None if not given, or 'unmatched'.
    Exact text first, then an option that starts with the text, then one that contains it."""
    if given is None or (isinstance(given, float) and np.isnan(given)):
        return None
    g = str(given).strip().lower()
    if g in options:
        return g
    for test in [lambda o: o.startswith(g), lambda o: g in o]:
        hits = [o for o in options if test(o)]
        if len(hits) == 1:
            return hits[0]
    return 'unmatched'


def install_features(tool, info, level):
    """Encoded installation settings for the efficiency model, and notes for the report."""
    spec = tool['settings'].get('install')
    given = [c for c in (list(spec['categorical']) + list(spec['numeric']) if spec else [])
             if info.get(c) is not None]
    if not spec or level not in spec['levels']:
        notes = ['Installation settings are used only at ' + ', '.join(spec['levels']) + '; ignored here.'] \
            if (spec and given) else []
        return {}, notes
    feats, known, unknown, unmatched, warn = {}, [], [], [], []
    rng = spec.get('numeric_ranges', {})
    for c, default in spec['numeric'].items():
        v = info.get(c)
        feats[c] = float(v) if v is not None else float(default)
        (known if v is not None else unknown).append(c if v is None else c + ' = ' + str(v))
        if v is not None and c in rng:
            r = rng[c]
            if v < r['min'] or v > r['max']:
                warn.append('WARNING: ' + c + ' = ' + str(v) + ' is outside the monitored homes ('
                            + str(r['min']) + ' to ' + str(r['max']) + '); its effect is not known.')
            elif v < r['5%'] or v > r['95%']:
                warn.append('Note: ' + c + ' = ' + str(v) + ' is unusual (the middle 90% of monitored homes: '
                            + str(r['5%']) + ' to ' + str(r['95%']) + '); the model cannot learn its effect well.'
                            + (' The efficiency loss at this hot water temperature is probably underestimated.'
                               if c == 'dhw_target_temperature' and v > r['95%'] else ''))
    for c, options in spec['categorical'].items():
        choice = match_option(info.get(c), options)
        for o in options:
            feats[install_col_name(c, o)] = int(choice == o)
        if choice is None:
            unknown.append(c)
        elif choice == 'unmatched':
            unmatched.append(c + ' = "' + str(info.get(c)) + '"')
        else:
            known.append(c + ' = ' + choice)
    notes = []
    if known:
        notes.append('Installation settings used: ' + '; '.join(known) + '. These are associations seen in '
                     'monitored homes, not guaranteed effects.')
    if unmatched:
        notes.append('Installation settings not recognised (treated as not given): ' + '; '.join(unmatched)
                     + '. See install_options(tool).')
    if unknown and not known:
        notes.append('Installation settings not given: the efficiency uses no information about them.')
    return {c: feats.get(c, 0) for c in spec['columns']}, notes + warn


def install_options(tool):
    spec = tool['settings'].get('install')
    if not spec:
        return pd.DataFrame(columns=['setting', 'type', 'options'])
    rows = [[c, 'number', 'any value; if not given: ' + str(d)] for c, d in spec['numeric'].items()]
    rows += [[c, 'choice', ' | '.join(o)] for c, o in spec['categorical'].items()]
    return pd.DataFrame(rows, columns=['setting', 'type', 'options'])


# ---------- model inputs ----------

def make_X1(tool, df, level):
    X = df[tool['settings']['M1'][level]]
    return X if heat_model(tool, level) == 'LightGBM' else X.fillna(-1)


def make_B1(tool, df, level):
    return df[tool['settings']['B1'][level]].fillna(0)


def make_X2(tool, df, heat, level):
    cols = tool['settings']['M2'][level] + install_columns(tool, level)
    X = df[[c for c in cols if c not in HEAT_COLS]].copy()
    X['heat_kwh'] = heat
    X['heat_per_m2'] = heat / df['floor_area'].values
    X['load_ratio'] = heat / (df['hp_output'].values * 24)
    X = X[cols]
    return X.fillna(-1) if tool['settings']['model2'] == 'Random forest' else X


def predict_heat(tool, df, level):
    """Daily heat from the machine learning model, and from the physics model alone."""
    physics = tool['models'][('physics1', level)].predict(make_B1(tool, df, level))
    X = make_X1(tool, df, level)
    if heat_model(tool, level).startswith('Hybrid'):
        heat = physics + tool['models'][('model1', level)].predict(X.assign(physics=physics))
    else:
        heat = tool['models'][('model1', level)].predict(X)
    return np.clip(heat, 0, None), np.clip(physics, 0, None)


def predict_cop(tool, df, heat, level):
    """Daily COP. A model trained on electricity per unit of heat gives an average that is right for electricity;
    a model trained on the COP itself is slightly too high (the mean of a ratio is not the ratio of the means)."""
    out = tool['models'][('model2', level)].predict(make_X2(tool, df, heat, level))
    if tool['settings'].get('cop_target') == 'elec_per_heat':
        out = 1 / np.clip(out, 1 / 8, 2)
    return np.clip(out, 0.5, 8)


# ---------- indoor temperature (physics adjustment, space heating on heating days only) ----------

def indoor_adjust(df, heat, t_in, t_ref, k_solar=0.0, method='solar'):
    """Full physics effect of moving the main-room temperature from t_ref to t_in.
    Hot water is unchanged. Only heating days (outdoor below 15.5 C) change.
    Free heat (people, appliances, sun) lowers the temperature at which heating starts.
    method='constant': free heat 4.5 C every day (standard degree-day assumption).
    method='solar':    free heat = internal part + k_solar x that day's solar radiation,
                       scaled so that its mean over heating days is still 4.5 C."""
    heat = np.asarray(heat, dtype=float)
    heating = (df['T_out'] < HEATING_LIMIT).values
    dhw_day = np.median(heat[~heating]) if (~heating).sum() >= 20 else np.quantile(heat, 0.1)
    space = np.clip(heat - dhw_day, 0, None)
    sol = df['solar_kwh_m2'].values
    if method == 'solar' and k_solar > 0:
        free = max(4.5 - k_solar * sol[heating].mean(), 0.0) + k_solar * sol
    else:
        free = 4.5
    dd_ref = np.clip(t_ref - free - df['T_out'].values, 0, None)
    dd_new = np.clip(t_in - free - df['T_out'].values, 0, None)
    per_dd = space.sum() / dd_ref.sum() if dd_ref.sum() > 0 else 0.0
    change = np.where(heating, per_dd * (dd_new - dd_ref), 0.0)
    return heat - space + np.clip(space + change, 0, None)


def indoor_effect_per_degree(df, heat, t_ref, k_solar=0.0, method='solar'):
    """Physics effect of +1 C, as % of yearly heat."""
    heat = np.asarray(heat, dtype=float)
    return (indoor_adjust(df, heat, t_ref + 1, t_ref, k_solar, method).sum() / heat.sum() - 1) * 100


def solar_k(tool, hf):
    return tool['solar']['k_per_design_gap'] * (20 - hf['design_temp_fixed'])


# ---------- the tool ----------

def border_note(factors, level, conf, heat_per_day, elec, near=0.05):
    """The range changes in a step at the border of two size groups. Say what the other side would give."""
    g = factors[(factors['level'] == level) & (factors['conf'] == conf) & (factors['quantity'] == 'Electricity')]
    g = g.sort_values('heat_per_day_from').reset_index(drop=True)
    i = int(np.where((g['heat_per_day_from'] <= heat_per_day) & (g['heat_per_day_to'] > heat_per_day))[0][0])
    for j, edge in [(i - 1, g.loc[i, 'heat_per_day_from']), (i + 1, g.loc[i, 'heat_per_day_to'])]:
        if 0 <= j < len(g) and np.isfinite(edge) and edge > 0 and abs(heat_per_day / edge - 1) <= near:
            k_ = lambda v: format(round(v, -1), ',.0f')
            return ('This home is close to the border of two size groups. With the rule for ' + g.loc[j, 'group']
                    + ' homes the electricity range would be ' + k_(elec * g.loc[j, 'factor_low']) + ' to '
                    + k_(elec * g.loc[j, 'factor_high']) + ' kWh/year.')
    return None


def predict_home(tool, info, level='Level 2', conf=80, indoor_method='solar', weather_data=None, higher_by_m=None):
    """higher_by_m: height of the home above the weather point (see fetch_height_above_grid); None if not known."""
    t_ref = tool['reference']['indoor_temp']
    use_height = bool(tool['settings'].get('height_correction'))
    if higher_by_m is None and weather_data is None:
        try:
            higher_by_m = fetch_height_above_grid(info['latitude'], info['longitude'])
        except (requests.RequestException, KeyError, ValueError):
            pass
    grid_weather = weather_data if weather_data is not None else weather(tool, info['latitude'], info['longitude'])
    df = to_home_height(grid_weather, higher_by_m) if (use_height and higher_by_m is not None) else grid_weather.copy()
    hf = home_features(info)
    inst, inst_notes = install_features(tool, info, level)
    for k, v in {**hf, **inst}.items():
        df[k] = v
    df['system_id'] = 0
    df = add_day_features(df)
    df['month'] = pd.to_datetime(df['date']).dt.month
    n_years = df['year'].nunique()

    heat, heat_phys = predict_heat(tool, df, level)
    t_in = info.get('indoor_temp')
    indoor = None
    if t_in is not None:
        k = solar_k(tool, hf)
        low, mid, high = indoor_scales(tool)
        full = indoor_adjust(df, heat, t_in, t_ref, k, indoor_method)
        indoor = {'indoor_temp': t_in, 'reference': t_ref}
        for name, s in [('measured_homes', low), ('physics', high)]:
            h = heat + s * (full - heat)
            indoor[name] = {'heat': h.sum() / n_years, 'elec': (h / predict_cop(tool, df, h, level)).sum() / n_years}
        heat = heat + mid * (full - heat)
        heat_phys = heat_phys + mid * (indoor_adjust(df, heat_phys, t_in, t_ref, k, indoor_method) - heat_phys)
    cop = predict_cop(tool, df, heat, level)
    df['heat'], df['heat_physics'], df['elec'] = heat, heat_phys, heat / cop

    yearly = df.groupby('year')[['heat', 'elec', 'heat_physics']].sum()
    yearly['spf'] = yearly['heat'] / yearly['elec']
    typical = yearly.mean()
    typical['spf'] = typical['heat'] / typical['elec']

    heat_per_day = df['heat'].mean()
    fac = tool['factors']
    f = fac[(fac['level'] == level) & (fac['conf'] == conf) & (fac['heat_per_day_from'] <= heat_per_day)
            & (fac['heat_per_day_to'] > heat_per_day)]
    rows = []
    for name, col, q in [('Heat (kWh/year)', 'heat', 'Heat'), ('Electricity (kWh/year)', 'elec', 'Electricity'),
                         ('SPF', 'spf', 'SPF')]:
        fq = f[f['quantity'] == q].iloc[0]
        rows.append([name, typical[col], typical[col] * fq['factor_low'], typical[col] * fq['factor_high'],
                     yearly[col].min(), yearly[col].max()])
    rows.append(['Heat, physics model (kWh/year)', typical['heat_physics'], np.nan, np.nan,
                 yearly['heat_physics'].min(), yearly['heat_physics'].max()])
    rows.append(['Electricity if SPF were ' + str(PAST_SPF) + ' (kWh/year)', typical['heat'] / PAST_SPF,
                 np.nan, np.nan, np.nan, np.nan])
    lo, hi = 'lower_' + str(conf) + '%', 'upper_' + str(conf) + '%'
    summary = pd.DataFrame(rows, columns=['quantity', 'typical_year', lo, hi, 'weather_min_year',
                                          'weather_max_year']).set_index('quantity')

    monthly = df.groupby('month')[['heat', 'elec']].sum() / n_years
    monthly['spf'] = monthly['heat'] / monthly['elec']

    k_ = lambda v: format(round(v, -1), ',.0f')
    notes = []
    if t_in is None:
        notes.append('Indoor temperature not given: assumes about ' + str(round(t_ref, 1))
                     + ' C in the main room during the heating season, typical of the monitored homes.')
    elif abs(t_in - t_ref) > 0.05:
        e = sorted([indoor['measured_homes']['elec'], indoor['physics']['elec']])
        notes.append('Indoor temperature ' + str(t_in) + ' C instead of ' + str(round(t_ref, 1))
                     + ' C: electricity between ' + k_(e[0]) + ' and ' + k_(e[1]) + ' kWh/year (lower effect: '
                     'measured homes, higher effect: physics). The numbers above use the middle.')
    height = None
    if higher_by_m is not None and abs(higher_by_m) >= HEIGHT_NOTE_M:
        side = ' m higher' if higher_by_m > 0 else ' m lower'
        shift = format(abs(LAPSE * higher_by_m), '.1f') + ' C ' + ('colder' if higher_by_m > 0 else 'warmer')
        height = {'higher_by_m': higher_by_m, 'corrected': use_height}
        start = ('The home is about ' + str(int(round(abs(higher_by_m), -1))) + side + ' than the point of the weather '
                 'data, so its air is about ' + shift + '.')
        if use_height:
            notes.append(start + ' The estimate already includes this.')
        else:
            alt = predict_home(tool, info, level, conf, indoor_method, to_home_height(grid_weather, higher_by_m))
            height['elec'] = float(alt['summary'].loc['Electricity (kWh/year)', 'typical_year'])
            notes.append(start + ' With the temperature at its own height, electricity would be about '
                         + k_(height['elec']) + ' instead of ' + k_(typical['elec']) + ' kWh/year.')
    elif use_height and higher_by_m is None:
        notes.append('The height of the home could not be looked up; the weather is for the height of the weather '
                     'point.')
    notes += inst_notes
    notes.append('Size group: ' + f['group'].iloc[0] + ' (predicted heat ' + str(round(heat_per_day, 1))
                 + ' kWh/day).')
    near_border = border_note(fac, level, conf, heat_per_day, typical['elec'])
    if near_border:
        notes.append(near_border)
    if 'typical_spf' in tool['settings']:
        notes.append('SPF: differences between well-installed systems could not be predicted from information '
                     'available before installation, so the SPF stays close to the typical value of the monitored '
                     'homes (' + format(tool['settings']['typical_spf'], '.2f') + '). The electricity range mostly '
                     'reflects uncertainty in the heat demand.')
    if info.get('property', 'other') not in PROPERTY_TYPES:
        notes.append('WARNING: property type "' + str(info.get('property', 'not given')) + '" is not covered: there '
                     'are no or too few such homes (for example flats) in the data. The prediction is unreliable.')
    ranges = tool['ranges']
    big = False
    for col in CHECK_COLS[level]:
        v = hf.get(col, np.nan)
        if pd.isna(v):
            continue
        if v < ranges.loc[col, 'min'] or v > ranges.loc[col, 'max']:
            notes.append('WARNING: ' + col + ' = ' + str(round(v, 2)) + ' is outside the training data ('
                         + str(ranges.loc[col, 'min']) + ' to ' + str(ranges.loc[col, 'max'])
                         + '). The prediction is unreliable.')
        elif v < ranges.loc[col, '5%'] or v > ranges.loc[col, '95%']:
            notes.append('Note: ' + col + ' = ' + str(round(v, 2)) + ' is unusual; few similar homes in the data.')
        if col in SIZE_COLS and v > ranges.loc[col, '95%']:
            big = True
    if big:
        notes.append('Note: for homes larger than most in the data, the model tends to predict too little heat. '
                     'Physics model heat: ' + k_(typical['heat_physics']) + ' kWh/year.')
    gap = typical['heat'] / typical['heat_physics'] - 1
    if abs(gap) > 0.25 and not big:
        notes.append('Note: machine learning and physics heat differ by ' + str(round(gap * 100))
                     + '%. Read the prediction with care.')
    notes.append('After installation: in the test, only about 1 in ' + ('10' if conf == 80 else '20')
                 + ' monitored homes had a yearly SPF below its lower bound (here '
                 + format(summary.loc['SPF', lo], '.2f') + '). A lower measured value is a reason to have the system '
                 'checked, not proof of a fault.')
    return {'summary': summary, 'monthly': monthly, 'notes': notes, 'level': level, 'conf': conf,
            'indoor': indoor, 'height': height}


def weather_for_what_if(tool, info, weather_data, higher_by_m):
    """Weather for repeated predictions: loaded once, and moved to the height of the home if the models need that."""
    w = weather_data if weather_data is not None else weather(tool, info['latitude'], info['longitude'])
    if tool['settings'].get('height_correction') and higher_by_m is not None:
        w = to_home_height(w, higher_by_m)
    return w


def indoor_what_if(tool, info, level='Level 2', temps=(18, 19, 20, 21, 22, 23), method='solar',
                   weather_data=None, higher_by_m=None):
    """Yearly electricity at each indoor temperature, with the low, middle and high indoor effect."""
    weather_data = weather_for_what_if(tool, info, weather_data, higher_by_m)
    base_info = {k: v for k, v in info.items() if k != 'indoor_temp'}
    base = predict_home(tool, base_info, level, indoor_method=method, weather_data=weather_data)['summary'].loc[
        'Electricity (kWh/year)', 'typical_year']
    rows = []
    for t in temps:
        r = predict_home(tool, dict(base_info, indoor_temp=t), level, indoor_method=method,
                         weather_data=weather_data)
        mid = r['summary'].loc['Electricity (kWh/year)', 'typical_year']
        rows.append([t, mid, (r['indoor']['measured_homes']['elec'] / base - 1) * 100, (mid / base - 1) * 100,
                     (r['indoor']['physics']['elec'] / base - 1) * 100])
    return pd.DataFrame(rows, columns=['indoor_temp', 'elec_kWh_middle', 'change_%_measured_homes',
                                       'change_%_middle', 'change_%_physics']).round(1)


def setting_what_if(tool, info, setting, values, level='Level 2', weather_data=None, higher_by_m=None):
    """Yearly SPF and electricity for different values of one installation setting (others unchanged)."""
    weather_data = weather_for_what_if(tool, info, weather_data, higher_by_m)
    rows = []
    for v in values:
        s = predict_home(tool, dict(info, **{setting: v}), level, weather_data=weather_data)['summary']
        rows.append(['not given' if v is None else str(v), s.loc['SPF', 'typical_year'],
                     s.loc['Electricity (kWh/year)', 'typical_year']])
    out = pd.DataFrame(rows, columns=['value', 'spf', 'elec_kWh'])
    out['elec_change_%'] = (out['elec_kWh'] / out['elec_kWh'].iloc[0] - 1) * 100
    out.insert(0, 'setting', setting)
    return out.round({'spf': 2, 'elec_kWh': -1, 'elec_change_%': 1})


def print_report(result, title):
    s, lo, hi = result['summary'], 'lower_' + str(result['conf']) + '%', 'upper_' + str(result['conf']) + '%'
    k = lambda v: format(round(v, -1), ',.0f')
    print('=' * 72)
    print(title + '  (' + result['level'] + ', ' + str(result['conf']) + '% range, hpm_tool ' + VERSION + ')')
    print('-' * 72)
    print('With good design and commissioning, in a typical year:')
    for name, unit in [('Heat (kWh/year)', ' kWh'), ('Electricity (kWh/year)', ' kWh')]:
        print('  ' + name.split(' (')[0].ljust(12) + k(s.loc[name, 'typical_year']).rjust(7) + unit
              + '   range ' + k(s.loc[name, lo]) + ' to ' + k(s.loc[name, hi])
              + '   (weather: ' + k(s.loc[name, 'weather_min_year']) + ' to ' + k(s.loc[name, 'weather_max_year']) + ')')
    print('  ' + 'SPF'.ljust(12) + format(s.loc['SPF', 'typical_year'], '.2f').rjust(7)
          + '       range ' + format(s.loc['SPF', lo], '.2f') + ' to ' + format(s.loc['SPF', hi], '.2f'))
    past = [i for i in s.index if i.startswith('Electricity if SPF')][0]
    print('If the system performs like the average UK trial installation of 2020 to 2023 (mean SPF '
          + str(PAST_SPF) + '):')
    print('  ' + 'Electricity'.ljust(12) + k(s.loc[past, 'typical_year']).rjust(7) + ' kWh')
    print('Notes:')
    for n in result['notes']:
        print('  - ' + n)


def plot_monthly(result, title):
    m, s = result['monthly'], result['summary']
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 8,
                         'axes.spines.top': False, 'axes.spines.right': False})
    x = np.arange(12)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True,
                                 gridspec_kw={'height_ratios': [2.1, 1], 'hspace': 0.28})
    a1.bar(x, m['elec'], width=0.7, color='#D4782F', label='Electricity (paid for)')
    a1.bar(x, m['heat'] - m['elec'], width=0.7, bottom=m['elec'], color='#A9CCE3',
           label='Heat taken from the outside air')
    a1.set_ylabel('kWh per month')
    a1.set_ylim(0, m['heat'].max() * 1.18)
    heat, elec = s.loc['Heat (kWh/year)', 'typical_year'], s.loc['Electricity (kWh/year)', 'typical_year']
    lo, hi = 'lower_' + str(result['conf']) + '%', 'upper_' + str(result['conf']) + '%'
    a1.set_title('About ' + str(100 - round(elec / heat * 100)) + '% of the heat comes from the outside air',
                 loc='left')
    a1.legend(loc='upper center', ncol=2, frameon=False)
    k = lambda v: format(round(v, -1), ',.0f')
    fig.text(0.5, 0.0, title + '.  Typical year: ' + k(heat) + ' kWh heat, ' + k(elec) + ' kWh electricity ('
             + str(result['conf']) + '% range ' + k(s.loc['Electricity (kWh/year)', lo]) + ' to '
             + k(s.loc['Electricity (kWh/year)', hi]) + ').',
             ha='center', va='top', fontsize=7, color='#333333')
    spf = m['spf'].values
    annual = format(s.loc['SPF', 'typical_year'], '.2f')
    annual_v = float(annual)
    a2.axhline(annual_v, color='#9A9A9A', linestyle='--', linewidth=1)
    a2.plot(x, spf, color='#333333', marker='o', markersize=4, linewidth=1.5)
    i_max, i_min = int(np.argmax(spf)), int(np.argmin(spf))
    if i_max < 6:
        a2.text(11.45, annual_v + 0.07, 'Annual SPF ' + annual, ha='right', va='bottom', fontsize=7,
                color='#6B6B6B')
    else:
        a2.text(-0.45, annual_v + 0.07, 'Annual SPF ' + annual, ha='left', va='bottom', fontsize=7,
                color='#6B6B6B')
    if i_max in [2, 3, 4, 8, 9, 10]:
        a2.text(i_max, spf[i_max] + 0.12, 'mild weather,\nlow flow temperature', ha='center', va='bottom',
                fontsize=7, color='#333333')
    if 4 <= i_min <= 8:
        a2.text(i_min, spf[i_min] - 0.12, 'mostly hot water', ha='center', va='top', fontsize=7, color='#333333')
    elif i_min in [0, 1, 11]:
        a2.text(i_min, spf[i_min] - 0.12, 'coldest weather', ha='center', va='top', fontsize=7, color='#333333')
    a2.set_ylim(spf.min() - 0.45, spf.max() + 0.5)
    a2.set_ylabel('Monthly SPF')
    a2.set_title('Monthly efficiency (SPF)', loc='left')
    a2.set_xticks(x)
    a2.set_xticklabels(MONTHS)
    a2.set_xlim(-0.6, 11.6)
    return fig
