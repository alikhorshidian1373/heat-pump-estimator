"""
Heat pump performance estimator: a web page for hpm_tool.

Enter a UK home (and, if you have it, the heat pump design from an installer). The page estimates
the yearly heat demand, the electricity an air source heat pump would use, and its seasonal
efficiency (SPF), each with an honest range, from models trained on 219 monitored UK homes.
"""
import html
import json
import os
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

import hpm_tool

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'models')
CACHE_DIR = os.path.join(HERE, 'weather_cache')

BLUE, ORANGE, LIGHT_BLUE, DARK, GREY, GREEN = '#2E6F9E', '#D4782F', '#A9CCE3', '#1F2933', '#8A94A0', '#3C8D5A'
PROPERTY = {'Detached': 'detached', 'Semi-detached or end of terrace': 'semi_or_end', 'Mid terrace': 'mid_terrace',
            'Bungalow': 'bungalow'}
AGE = {'Before 1900': 'pre-1900', '1900 to 1939': '1900-1939', '1940 to 1982': '1940-1982',
       '1983 to 2011': '1983-2011', '2012 or later': '2012+'}
EMITTERS = {'New radiators': 'new_rad', 'Existing radiators': 'old_rad', 'Underfloor heating': 'ufh',
            'Fan coil units': 'fancoil'}
REFRIGERANT = {'R290 (propane)': 'R290', 'R32': 'R32', 'Other or not known': 'other'}
SETTING_TITLES = {'space_heat_control_type': 'Space heating control', 'dhw_control_type': 'Hot water schedule',
                  'legionella_frequency': 'Legionella cycle', 'dhw_target_temperature': 'Hot water temperature'}
NOT_KNOWN = 'Not known'
EXAMPLE = {'lat': 53.48, 'lon': -2.24, 'label': 'Manchester (example home)'}


def data_date_text(settings):
    d = settings.get('data_date', '')
    return format(pd.Timestamp(d), '%d %B %Y').lstrip('0') if d else 'December 2026'


def tested_text(settings):
    """Accuracy in plain words, from the tests saved with the models (three groupings of the homes)."""
    t = settings.get('tested_splits')
    if not t:
        return 'In that test, the 80% range held for about 81% of homes.'

    def span(level, key):
        v = [int(round(x)) for x in t[level][key]]
        return str(min(v)) + '%' if min(v) == max(v) else str(min(v)) + ' to ' + str(max(v)) + '%'
    text = ('The test was repeated with ' + str(len(t['Level 1']['elec_error_%'])) + ' different groupings of the homes. '
            'The typical error of yearly electricity was ' + span('Level 1', 'elec_error_%') + ' with the home only and '
            + span('Level 2', 'elec_error_%') + ' with the design. The 80% range held for '
            + span('Level 1', 'inside_80_%') + ' and ' + span('Level 2', 'inside_80_%') + ' of homes.')
    b = settings.get('efficiency_bias_pct')
    if b and min(b) >= 1 and max(b) >= 3:
        text += (' The middle estimate of the efficiency was a little too high in the test (' + str(b[0]) + ' to '
                 + str(b[1]) + '%, depending on the month); the ranges allow for this.')
    return text


st.set_page_config(page_title='Heat pump performance estimator', page_icon=':material/heat_pump:', layout='wide')

st.markdown('''
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}
h1 {font-weight: 680; letter-spacing: -0.02em; margin-bottom: 0.2rem;}
.hp-sub {color: #52606D; font-size: 1.02rem; margin-bottom: 1.2rem;}
.hp-card {border: 1px solid #E1E7EE; border-radius: 14px; padding: 16px 18px 14px 18px; background: #FFFFFF;
          height: 100%; box-shadow: 0 1px 2px rgba(31,41,51,0.04); margin-bottom: 8px;}
.hp-card.hp-main {border-top: 4px solid #D4782F;}
.hp-card.hp-heat {border-top: 4px solid #A9CCE3;}
.hp-card.hp-spf {border-top: 4px solid #2E6F9E;}
.hp-card.hp-cost {border-top: 4px solid #3C8D5A;}
.hp-label {font-size: 0.83rem; color: #52606D; text-transform: uppercase; letter-spacing: 0.04em;}
.hp-value {font-size: 2.0rem; font-weight: 700; color: #1F2933; line-height: 1.15; margin-top: 4px;}
.hp-unit {display: inline-block; white-space: nowrap; font-size: 1.0rem; font-weight: 500; color: #52606D;
          margin-left: 4px;}
.hp-range {font-size: 0.86rem; color: #52606D; margin-top: 6px;}
.hp-hero {background: #F3F7FB; border-radius: 14px; padding: 14px 18px; margin: 14px 0 6px 0;
          color: #1F2933; font-size: 1.0rem; line-height: 1.55;}
.hp-small {border: 1px solid #E1E7EE; border-radius: 12px; padding: 10px 14px; min-height: 128px;}
.hp-small-label {font-size: 0.84rem; color: #52606D; line-height: 1.35;}
.hp-small-value {font-size: 1.12rem; font-weight: 680; color: #1F2933; margin-top: 4px;}
.hp-step {font-size: 0.95rem; line-height: 1.6; color: #1F2933; padding-bottom: 8px;}
.hp-foot {color: #6B7785; font-size: 0.8rem; border-top: 1px solid #E1E7EE; margin-top: 2.5rem; padding-top: 0.8rem;}
@media (min-width: 641px) and (max-width: 1250px) {
  .hp-card {min-height: 172px; padding: 14px 14px 12px 14px;}
  .hp-value {font-size: 1.75rem;}
  .hp-unit {display: block; margin-left: 0; font-size: 0.92rem;}
  .hp-label {font-size: 0.78rem;}
  .hp-small {min-height: 158px;}
}
</style>
''', unsafe_allow_html=True)


# ---------------------------------------------------------------- data and services

@st.cache_resource
def get_tool():
    return hpm_tool.load(MODEL_DIR)


@st.cache_data(ttl=7 * 24 * 3600, max_entries=2000, show_spinner=False)
def _postcode(pc):
    r = requests.get('https://api.postcodes.io/postcodes/' + quote(pc), timeout=10)
    if r.status_code == 404:
        return {'error': 'Postcode not found. Check it, or enter coordinates instead.'}
    r.raise_for_status()
    res = r.json().get('result') or {}
    if res.get('latitude') is None:
        return {'error': 'This postcode has no location. Enter coordinates instead.'}
    place = res.get('admin_district') or res.get('region') or res.get('country') or ''
    return {'lat': float(res['latitude']), 'lon': float(res['longitude']),
            'label': res.get('postcode', pc) + (', ' + place if place else '')}


def lookup_postcode(postcode):
    """Latitude, longitude and place name for a UK postcode, from postcodes.io (failures are not cached)."""
    try:
        return _postcode(postcode.strip().upper())
    except (requests.RequestException, ValueError):
        return {'error': 'The postcode service could not be reached. Enter coordinates instead.'}


@st.cache_data(ttl=30 * 24 * 3600, max_entries=500, show_spinner=False)
def online_weather(grid_lat, grid_lon):
    return hpm_tool.fetch_weather(grid_lat, grid_lon)


def get_weather(lat, lon):
    path = os.path.join(CACHE_DIR, hpm_tool.weather_file_name(lat, lon))
    if os.path.exists(path):
        return pd.read_csv(path)
    return online_weather(*hpm_tool.grid_point(lat, lon))


@st.cache_data(ttl=30 * 24 * 3600, max_entries=2000, show_spinner=False)
def _height(lat, lon):
    return hpm_tool.fetch_height_above_grid(lat, lon)


def get_height(lat, lon):
    """Height of the home above the weather point in metres, or None if not available (failures are not cached)."""
    known = get_tool()['settings'].get('known_heights', {}).get(str(lat) + '_' + str(lon))
    if known is not None:
        return known
    try:
        return _height(round(lat, 4), round(lon, 4))
    except (requests.RequestException, KeyError, ValueError):
        return None


@st.cache_data(max_entries=300, show_spinner=False)
def estimate(info_json, level, conf):
    tool = get_tool()
    info = json.loads(info_json)
    w = get_weather(info['latitude'], info['longitude'])
    up = get_height(info['latitude'], info['longitude'])
    main = hpm_tool.predict_home(tool, info, level, conf=conf, weather_data=w, higher_by_m=up)
    temps = [float(t) for t in np.round(np.arange(17.5, 24.01, 0.5), 1)]
    indoor = hpm_tool.indoor_what_if(tool, info, level, temps=temps, weather_data=w, higher_by_m=up)
    settings = None
    spec = tool['settings'].get('install')
    if spec and level in spec['levels']:
        parts = []
        for c, opts in spec['categorical'].items():
            parts.append(hpm_tool.setting_what_if(tool, info, c, [None] + opts, level, weather_data=w,
                                                  higher_by_m=up))
        for c in spec['numeric']:
            parts.append(hpm_tool.setting_what_if(tool, info, c, [None, 45, 50, 55, 60], level, weather_data=w,
                                                  higher_by_m=up))
        settings = pd.concat(parts, ignore_index=True)
    return {'summary': main['summary'], 'monthly': main['monthly'], 'notes': main['notes'],
            'height': main['height'], 'indoor_effect': main['indoor'], 'indoor': indoor, 'settings': settings}


# ---------------------------------------------------------------- formatting helpers

def kwh(v):
    return format(round(float(v), -1), ',.0f')


def nice(option):
    o = option[0].upper() + option[1:]
    return o.replace('6-10c', '6 to 10 °C')


NOTE_NAMES = {'dhw_target_temperature': 'hot water temperature', 'space_heat_control_type': 'space heating control',
              'dhw_control_type': 'hot water schedule', 'legionella_frequency': 'legionella cycle',
              'heat_loss_w_per_m2': 'heat loss per m² (W/m²)', 'oversizing_ratio': 'heat pump size / heat loss',
              'floor_area': 'floor area (m²)', 'heat_loss': 'heat loss (kW)', 'hp_output': 'heat pump size (kW)',
              'flow_temp': 'flow temperature (°C)', 'latitude': 'latitude', 'longitude': 'longitude',
              'install_options(tool)': 'the options in the form'}


def friendly(note):
    for k in sorted(NOTE_NAMES, key=len, reverse=True):
        note = note.replace(k, NOTE_NAMES[k])
    for a, b in [(' C ', ' °C '), (' C,', ' °C,'), (' C:', ' °C:'), (' C)', ' °C)'), (' C.', ' °C.')]:
        note = note.replace(a, b)
    return note.replace('WARNING: ', '').replace('Note: ', '')


def card(kind, label, value, unit, range_text):
    return ('<div class="hp-card hp-' + kind + '"><div class="hp-label">' + label + '</div>'
            '<div class="hp-value">' + value + '<span class="hp-unit">' + unit + '</span></div>'
            '<div class="hp-range">' + range_text + '</div></div>')


def monthly_charts(monthly, annual_spf):
    m = monthly.reset_index()
    m['Month'] = hpm_tool.MONTHS
    m['air'] = m['heat'] - m['elec']
    rows = []
    for _, r in m.iterrows():
        for part, val, order in [('Electricity (paid for)', r['elec'], 0), ('Heat from the outside air', r['air'], 1)]:
            rows.append({'Month': r['Month'], 'Part': part, 'kWh': val, 'order': order,
                         'Heat delivered': round(r['heat']), 'Electricity': round(r['elec']), 'SPF': round(r['spf'], 2)})
    long = pd.DataFrame(rows)
    bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X('Month:N', sort=hpm_tool.MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y('kWh:Q', title='kWh per month', stack='zero', axis=alt.Axis(minExtent=44)),
        color=alt.Color('Part:N', scale=alt.Scale(domain=['Electricity (paid for)', 'Heat from the outside air'],
                                                  range=[ORANGE, LIGHT_BLUE]),
                        legend=alt.Legend(orient='top', title=None, labelFontSize=12, symbolType='square')),
        order=alt.Order('order:Q'),
        tooltip=['Month', alt.Tooltip('Heat delivered:Q', format=',', title='Heat delivered (kWh)'),
                 alt.Tooltip('Electricity:Q', format=',', title='Electricity (kWh)'), 'SPF:Q']
    ).properties(height=300)
    spf_line = alt.Chart(m).mark_line(color=DARK, strokeWidth=2.5, point=alt.OverlayMarkDef(size=55, color=DARK)).encode(
        x=alt.X('Month:N', sort=hpm_tool.MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y('spf:Q', title='Monthly SPF', scale=alt.Scale(zero=False, padding=12), axis=alt.Axis(minExtent=44)),
        tooltip=['Month', alt.Tooltip('spf:Q', format='.2f', title='SPF')])
    rule = alt.Chart(pd.DataFrame({'y': [annual_spf]})).mark_rule(strokeDash=[5, 4], color=GREY).encode(y='y:Q')
    label = alt.Chart(pd.DataFrame({'y': [annual_spf], 'Month': ['Jan'],
                                    't': ['Whole year ' + format(annual_spf, '.2f')]})).mark_text(
        align='left', dy=-9, dx=-14, color='#52606D', fontSize=11).encode(
        x=alt.X('Month:N', sort=hpm_tool.MONTHS), y='y:Q', text='t:N')
    return bars, (rule + spf_line + label).properties(height=170)


def indoor_chart(wi, ref, chosen):
    d = wi.copy()
    d['lo'] = np.minimum(d['change_%_measured_homes'], d['change_%_physics'])
    d['hi'] = np.maximum(d['change_%_measured_homes'], d['change_%_physics'])
    x = alt.X('indoor_temp:Q', title='Main-room temperature in winter (°C)', scale=alt.Scale(zero=False, nice=False))
    band = alt.Chart(d).mark_area(opacity=0.22, color=BLUE).encode(x=x, y='lo:Q', y2='hi:Q')
    line = alt.Chart(d).mark_line(color=BLUE, strokeWidth=3, point=alt.OverlayMarkDef(size=45, color=BLUE)).encode(
        x=x, y=alt.Y('change_%_middle:Q', title='Change in yearly electricity (%)'),
        tooltip=[alt.Tooltip('indoor_temp:Q', title='Temperature (°C)'),
                 alt.Tooltip('change_%_middle:Q', title='Middle (%)', format='+.1f'),
                 alt.Tooltip('lo:Q', title='Range from (%)', format='+.1f'),
                 alt.Tooltip('hi:Q', title='Range to (%)', format='+.1f'),
                 alt.Tooltip('elec_kWh_middle:Q', title='Electricity (kWh/year)', format=',.0f')])
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=GREY).encode(y='y:Q')
    refl = alt.Chart(pd.DataFrame({'x': [ref], 't': ['Typical home ' + str(ref) + ' °C']}))
    layers = [band, zero, refl.mark_rule(strokeDash=[5, 4], color=GREY).encode(x='x:Q'),
              refl.mark_text(align='left', dx=6, color='#52606D', fontSize=11).encode(x='x:Q', y=alt.value(10),
                                                                                      text='t:N'),
              line]
    if chosen is not None:
        c = d.iloc[(d['indoor_temp'] - chosen).abs().argsort()[:1]]
        layers.append(alt.Chart(c).mark_point(size=180, shape='circle', filled=False, color=ORANGE, strokeWidth=3)
                      .encode(x='indoor_temp:Q', y='change_%_middle:Q'))
    return alt.layer(*layers).properties(height=320)


def setting_chart(df):
    d = df.copy()
    d['Option'] = [NOT_KNOWN + ' (reference)' if v == 'not given' else (v + ' °C' if v.replace('.', '').isdigit()
                   else nice(v)) for v in d['value']]
    d['direction'] = np.where(d['elec_change_%'] < -0.05, 'less', np.where(d['elec_change_%'] > 0.05, 'more', 'same'))
    d['label'] = [format(v, '+.1f') + '%' if abs(v) >= 0.05 else '0%' for v in d['elec_change_%']]
    y = alt.Y('Option:N', sort=list(d['Option']), title=None, axis=alt.Axis(labelLimit=420, labelFontSize=12))
    x = alt.X('elec_change_%:Q', title='Change in yearly electricity (%)', scale=alt.Scale(domain=[-6, 6], clamp=True))
    bars = alt.Chart(d).mark_bar(size=18, cornerRadius=3).encode(
        x=x, y=y, color=alt.Color('direction:N', scale=alt.Scale(domain=['less', 'same', 'more'],
                                                                 range=[GREEN, GREY, ORANGE]), legend=None),
        tooltip=[alt.Tooltip('Option:N'), alt.Tooltip('spf:Q', title='SPF', format='.2f'),
                 alt.Tooltip('elec_kWh:Q', title='Electricity (kWh/year)', format=',.0f'),
                 alt.Tooltip('elec_change_%:Q', title='Change (%)', format='+.1f')])
    neg = alt.Chart(d).transform_filter('datum["elec_change_%"] < 0').mark_text(
        align='right', dx=-5, fontSize=11, color='#52606D').encode(x=x, y=y, text='label:N')
    pos = alt.Chart(d).transform_filter('datum["elec_change_%"] >= 0').mark_text(
        align='left', dx=5, fontSize=11, color='#52606D').encode(x=x, y=y, text='label:N')
    zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=GREY).encode(x='x:Q')
    return alt.layer(bars, zero, neg, pos).properties(height=36 * len(d) + 40)


def details_table(s, conf):
    lo, hi = 'lower_' + str(conf) + '%', 'upper_' + str(conf) + '%'
    rows = []
    for q in s.index:
        is_spf = q == 'SPF'
        f = (lambda v: '' if pd.isna(v) else format(v, '.2f')) if is_spf else (
            lambda v: '' if pd.isna(v) else kwh(v))
        rows.append([q.replace(' (kWh/year)', ''), 'SPF' if is_spf else 'kWh/year'] +
                    [f(s.loc[q, c]) for c in ['typical_year', lo, hi, 'weather_min_year', 'weather_max_year']])
    return pd.DataFrame(rows, columns=['Quantity', 'Unit', 'Typical year', 'Lower ' + str(conf) + '%',
                                       'Upper ' + str(conf) + '%', 'Lowest year', 'Highest year'])


# ---------------------------------------------------------------- session state and example

def load_example():
    tool = get_tool()
    spec = tool['settings'].get('install', {})
    cat = spec.get('categorical', {})
    first = lambda c: nice(cat[c][0]) if c in cat and cat[c] else NOT_KNOWN
    st.session_state.update({
        'postcode': '', 'lat': EXAMPLE['lat'], 'lon': EXAMPLE['lon'], 'prop': 'Semi-detached or end of terrace',
        'age': '1940 to 1982', 'area': 100, 'design': True, 'heat_loss': 6.0, 'design_temp': -3.0, 'flow_temp': 45,
        'hp_output': 7.0, 'emitters': ['New radiators'], 'refrigerant': 'R290 (propane)',
        'ctl_space_heat_control_type': first('space_heat_control_type'),
        'ctl_dhw_control_type': first('dhw_control_type'),
        'ctl_legionella_frequency': nice('weekly') if 'weekly' in cat.get('legionella_frequency', []) else NOT_KNOWN,
        'ctl_dhw_target_temperature': '50', 'set_temp': False, 'price': 0.0, 'conf': '80%'})
    st.session_state['run_now'] = True


DEFAULTS = {'postcode': '', 'lat': None, 'lon': None, 'prop': 'Semi-detached or end of terrace', 'age': '1940 to 1982',
            'area': 100, 'design': False, 'heat_loss': 6.0, 'hp_output': 7.0, 'flow_temp': 45, 'design_temp': -3.0,
            'emitters': ['New radiators'], 'refrigerant': 'R290 (propane)', 'set_temp': False, 'indoor': None,
            'price': 0.0, 'conf': '80%'}
INPUT_KEYS = list(DEFAULTS)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v
if st.query_params.get('example') == '1' and not st.session_state.get('example_done'):
    st.session_state['example_done'] = True
    load_example()

tool = get_tool()
spec = tool['settings'].get('install', {})
ref_temp = tool['reference']['indoor_temp']
if st.session_state.get('indoor') is None:
    st.session_state['indoor'] = float(ref_temp)
for c in list(spec.get('categorical', {})) + list(spec.get('numeric', {})):
    st.session_state.setdefault('ctl_' + c, NOT_KNOWN)
INPUT_KEYS += ['ctl_' + c for c in list(spec.get('categorical', {})) + list(spec.get('numeric', {}))]

st.title('Heat pump performance estimator')
st.markdown('<div class="hp-sub">How much heat does a UK home need, and how much electricity would an air source '
            'heat pump use? Estimates with honest ranges, from ' + str(tool['settings']['n_homes'])
            + ' homes with heat and electricity meters on their heat pumps.</div>', unsafe_allow_html=True)

left, right = st.columns([0.38, 0.62], gap='large')

# ---------------------------------------------------------------- inputs

with left:
    with st.container(border=True):
        st.markdown('##### :material/location_on: Where is the home?')
        st.text_input('Postcode', key='postcode', placeholder='e.g. M1 1AE')
        with st.expander('Or enter coordinates'):
            c1, c2 = st.columns(2)
            c1.number_input('Latitude', key='lat', min_value=49.0, max_value=61.0, format='%.4f')
            c2.number_input('Longitude', key='lon', min_value=-9.0, max_value=2.5, format='%.4f')

    with st.container(border=True):
        st.markdown('##### :material/home: About the home')
        st.selectbox('Property type', list(PROPERTY), key='prop',
                     help='Flats are not covered: none of the monitored homes is a flat.')
        c1, c2 = st.columns(2)
        c1.selectbox('Built', list(AGE), key='age')
        c2.number_input('Floor area (m²)', key='area', min_value=20, max_value=1000, step=5)

    with st.container(border=True):
        st.markdown('##### :material/engineering: Heat pump design')
        st.toggle('I have a design from an installer', key='design',
                  help='The figures below are in the heat loss survey and quote. With them you can also '
                       'compare controls and hot water settings. The estimate itself gets only slightly better.')
        if st.session_state.get('design'):
            c1, c2 = st.columns(2)
            c1.number_input('Heat loss (kW)', key='heat_loss', min_value=1.0, max_value=40.0, step=0.1, format='%.1f',
                            help='Design heat loss of the home from the heat loss survey.')
            c2.number_input('Heat pump size (kW)', key='hp_output', min_value=2.0, max_value=30.0, step=0.5,
                            format='%.1f', help='Rated output of the heat pump in the quote.')
            c1.number_input('Flow temperature (°C)', key='flow_temp', min_value=25, max_value=65, step=1,
                            help='Design flow temperature to the radiators or underfloor heating.')
            c2.number_input('Outdoor design (°C)', key='design_temp', min_value=-15.0, max_value=0.0, step=0.5,
                            format='%.1f', help='Outdoor temperature the design is based on, often about -3 °C.')
            st.multiselect('Heat emitters', list(EMITTERS), key='emitters')
            st.selectbox('Refrigerant', list(REFRIGERANT), key='refrigerant')
        else:
            st.caption('Without a design, the estimate uses the home only (Level 1). It is a little less precise.')

    with st.expander(':material/tune: **Controls and hot water** (optional)'):
        if st.session_state.get('design') and spec:
            st.caption('Optional. Leave as "Not known" if you are not sure.')
            for c, opts in spec.get('categorical', {}).items():
                st.selectbox(SETTING_TITLES.get(c, c), [NOT_KNOWN] + [nice(o) for o in opts], key='ctl_' + c)
            for c in spec.get('numeric', {}):
                st.selectbox(SETTING_TITLES.get(c, c) + ' (°C)', [NOT_KNOWN] + [str(v) for v in range(40, 70, 5)],
                             key='ctl_' + c)
        else:
            st.caption('Available when you have a design from an installer.')

    with st.container(border=True):
        st.markdown('##### :material/thermostat: Comfort and cost')
        st.toggle('Set the main-room temperature in winter', key='set_temp',
                  help='If off, the estimate assumes ' + str(ref_temp) + ' °C, typical of the monitored homes.')
        if st.session_state.get('set_temp'):
            st.slider('Main-room temperature (°C)', 17.5, 24.0, step=0.1, key='indoor')
        st.number_input('Electricity price (p/kWh), optional', key='price', min_value=0.0, max_value=100.0,
                        step=0.5, format='%.1f', help='Leave at 0 to skip the cost.')
        st.segmented_control('Range to show', ['80%', '90%'], key='conf',
                             help='80%: about 8 in 10 similar homes fall inside. 90%: about 9 in 10, so it is wider.')

    run = st.button('Estimate', type='primary', width='stretch', icon=':material/bolt:')
    st.button('Try an example home', width='stretch', on_click=load_example, key='example_left')

# ---------------------------------------------------------------- build the request

def collect():
    s = st.session_state
    pc = (s.get('postcode') or '').strip()
    if pc:
        loc = lookup_postcode(pc)
        if 'error' in loc:
            return None, loc['error']
    elif s.get('lat') is not None and s.get('lon') is not None:
        is_example = abs(s['lat'] - EXAMPLE['lat']) < 1e-6 and abs(s['lon'] - EXAMPLE['lon']) < 1e-6
        loc = {'lat': float(s['lat']), 'lon': float(s['lon']),
               'label': EXAMPLE['label'] if is_example else format(s['lat'], '.3f') + ', ' + format(s['lon'], '.3f')}
    else:
        return None, 'Enter a postcode, or coordinates, to start.'
    info = {'latitude': loc['lat'], 'longitude': loc['lon'], 'floor_area': float(s['area']),
            'age': AGE[s['age']], 'property': PROPERTY[s['prop']]}
    level = 'Level 1'
    if s.get('design'):
        level = 'Level 2'
        info.update({'heat_loss': float(s['heat_loss']), 'hp_output': float(s['hp_output']),
                     'flow_temp': float(s['flow_temp']), 'design_temp': float(s['design_temp']),
                     'emitters': [EMITTERS[e] for e in s.get('emitters', [])],
                     'refrigerant': REFRIGERANT[s['refrigerant']]})
        for c, opts in spec.get('categorical', {}).items():
            v = s.get('ctl_' + c, NOT_KNOWN)
            if v != NOT_KNOWN:
                info[c] = {nice(o): o for o in opts}[v]
        for c in spec.get('numeric', {}):
            v = s.get('ctl_' + c, NOT_KNOWN)
            if v != NOT_KNOWN:
                info[c] = float(v)
    if s.get('set_temp'):
        info['indoor_temp'] = float(s['indoor'])
    conf = int((s.get('conf') or '80%').rstrip('%'))
    return {'info': info, 'level': level, 'conf': conf, 'label': loc['label'], 'price': float(s.get('price') or 0)}, None


if run or st.session_state.pop('run_now', False):
    req, err = collect()
    if err:
        st.session_state['error'] = err
        st.session_state.pop('result', None)
    else:
        st.session_state.pop('error', None)
        with right:
            with st.spinner('Getting 10 years of local weather and running the models...'):
                try:
                    res = estimate(json.dumps(req['info'], sort_keys=True), req['level'], req['conf'])
                    st.session_state['result'] = (req, res)
                    st.session_state['snapshot'] = {k: st.session_state.get(k) for k in INPUT_KEYS}
                except requests.RequestException as e:
                    code = getattr(getattr(e, 'response', None), 'status_code', None)
                    st.session_state['error'] = (
                        'The free weather service has reached its limit for now. Please try again in an hour, or tomorrow. '
                        'The example home still works.' if code == 429 else
                        'The weather service could not be reached. Please try again in a minute.')
                    st.session_state.pop('result', None)

# ---------------------------------------------------------------- results

with right:
    if st.session_state.get('error'):
        st.warning(st.session_state['error'], icon=':material/info:')

    if 'result' not in st.session_state:
        with st.container(border=True):
            st.markdown('#### What you get')
            st.markdown('''
<div class="hp-step">
<b>1. Yearly electricity, heat and efficiency</b>, for a typical year of local weather, each with a range that
held for about 8 in 10 test homes.<br>
<b>2. Month by month</b>: when the heat pump works hardest, and how its efficiency changes through the year.<br>
<b>3. What if</b>: a warmer or cooler home, and controls and hot water settings.<br>
<b>4. A benchmark</b> for after installation: only about 1 in 10 monitored homes had an efficiency below its range, so a
lower measured value is a reason to have the system checked.
</div>''', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('#### How it works')
            st.markdown('''
<div class="hp-step">
Machine learning models learned from <b>''' + format(tool['settings']['n_days'], ',') + '''</b> days of metered heat
and electricity in <b>''' + str(tool['settings']['n_homes']) + '''</b> UK homes with air source heat pumps
(HeatpumpMonitor.org). For your home, they run day by day through 10 years of local weather (2016 to 2025).
The ranges come from testing the models on homes they had never seen.
</div>''', unsafe_allow_html=True)
        st.button('Try an example home', type='primary', on_click=load_example, key='example_right',
                  icon=':material/play_arrow:')
    else:
        req, res = st.session_state['result']
        s = res['summary']
        conf = req['conf']
        lo, hi = 'lower_' + str(conf) + '%', 'upper_' + str(conf) + '%'
        elec, heat, spf = s.loc['Electricity (kWh/year)'], s.loc['Heat (kWh/year)'], s.loc['SPF']
        level_text = ('Level 2: home and heat pump design' if req['level'] == 'Level 2'
                      else 'Level 1: home only')
        st.markdown('#### Estimate for ' + html.escape(req['label']))
        st.caption(level_text + '  |  ' + str(conf) + '% range  |  typical year of weather, 2016 to 2025')
        if st.session_state.get('snapshot') != {k: st.session_state.get(k) for k in INPUT_KEYS}:
            st.info('Some inputs have changed. Press Estimate to update.', icon=':material/refresh:')

        cols = st.columns(4 if req['price'] > 0 else 3)
        cols[0].markdown(card('main', 'Electricity used', kwh(elec['typical_year']), 'kWh/year',
                              str(conf) + '% range ' + kwh(elec[lo]) + ' to ' + kwh(elec[hi])), unsafe_allow_html=True)
        cols[1].markdown(card('heat', 'Heat delivered', kwh(heat['typical_year']), 'kWh/year',
                              str(conf) + '% range ' + kwh(heat[lo]) + ' to ' + kwh(heat[hi])), unsafe_allow_html=True)
        cols[2].markdown(card('spf', 'Seasonal efficiency (SPF)', format(spf['typical_year'], '.2f'), '',
                              str(conf) + '% range ' + format(spf[lo], '.2f') + ' to ' + format(spf[hi], '.2f')),
                         unsafe_allow_html=True)
        if req['price'] > 0:
            p = req['price'] / 100
            cols[3].markdown(card('cost', 'Electricity cost', '£' + format(round(elec['typical_year'] * p, -1), ',.0f'),
                                  '/year', '£' + format(round(elec[lo] * p, -1), ',.0f') + ' to £'
                                  + format(round(elec[hi] * p, -1), ',.0f') + ' at ' + format(req['price'], 'g')
                                  + ' p/kWh'), unsafe_allow_html=True)

        share_air = 100 - round(elec['typical_year'] / heat['typical_year'] * 100)
        in_ten = '8' if conf == 80 else '9'
        st.markdown('<div class="hp-hero">With a well-designed and well-commissioned system, about <b>' + str(share_air)
                    + '%</b> of the heat would come from the outside air. In about <b>' + in_ten
                    + ' of 10</b> similar homes, yearly electricity falls between <b>' + kwh(elec[lo]) + '</b> and <b>'
                    + kwh(elec[hi]) + ' kWh</b>. The range is wide mainly because homes with the same description use '
                    'different amounts of heat.</div>', unsafe_allow_html=True)

        past = [i for i in s.index if i.startswith('Electricity if SPF')][0]
        c1, c2, c3 = st.columns(3)
        small = lambda label, value: ('<div class="hp-small"><div class="hp-small-label">' + label
                                      + '</div><div class="hp-small-value">' + value + '</div></div>')
        c1.markdown(small('Electricity in the mildest and in the coldest year of 2016 to 2025',
                          kwh(elec['weather_min_year']) + ' to '
                          + kwh(elec['weather_max_year']) + ' kWh'), unsafe_allow_html=True)
        c2.markdown(small('Electricity if it worked like the average UK trial system of 2020 to 2023 (SPF '
                          + str(hpm_tool.PAST_SPF) + ')', kwh(s.loc[past, 'typical_year']) + ' kWh'),
                    unsafe_allow_html=True)
        c3.markdown(small('Check the system if its measured yearly SPF is below this (about 1 in '
                          + ('10' if conf == 80 else '20') + ' monitored homes were)',
                          format(spf[lo], '.2f')), unsafe_allow_html=True)

        warnings = [n for n in res['notes'] if n.startswith('WARNING')]
        for n in warnings:
            st.warning(friendly(n), icon=':material/warning:')
        if res['height'] and not res['height']['corrected']:
            st.info(friendly(next(n for n in res['notes'] if n.startswith('The home is about'))),
                    icon=':material/landscape:')

        st.write('')
        tabs = st.tabs([':material/bar_chart: Monthly', ':material/thermostat: Indoor temperature',
                        ':material/tune: Controls', ':material/notes: Details', ':material/info: Method'])

        with tabs[0]:
            bars, spf_chart = monthly_charts(res['monthly'], round(float(spf['typical_year']), 2))
            st.altair_chart(bars, width='stretch')
            st.altair_chart(spf_chart, width='stretch')
            st.caption('Bars: heat delivered each month, split into the electricity you pay for and the heat taken from '
                       'the outside air. Line: monthly efficiency. It is highest in mild months, when the water can be '
                       'cooler, and lower in winter and in summer, when most of the work is heating hot water.')

        with tabs[1]:
            st.altair_chart(indoor_chart(res['indoor'], ref_temp, req['info'].get('indoor_temp')), width='stretch')
            ind = tool['settings'].get('indoor', {})
            st.caption('Change in yearly electricity compared with a home kept at ' + str(ref_temp)
                       + ' °C. The shaded band is the likely range: its edge nearer zero is the effect seen in the '
                       'monitored homes (about ' + format(ind.get('measured_pct_per_degree', 0), '.1f')
                       + '% more heat per °C), the far edge is the full physics effect (about '
                       + format(ind.get('physics_pct_per_degree', 0), '.1f') + '% per °C). The line is the middle, '
                       'which the estimate uses.')
            tbl = res['indoor'][res['indoor']['indoor_temp'] % 1 == 0][
                ['indoor_temp', 'elec_kWh_middle', 'change_%_measured_homes', 'change_%_middle', 'change_%_physics']]
            st.dataframe(tbl, hide_index=True, width='stretch', column_config={
                'indoor_temp': st.column_config.NumberColumn('Temperature (°C)', format='%.0f'),
                'elec_kWh_middle': st.column_config.NumberColumn('Electricity (kWh/year)', format='%,.0f'),
                'change_%_measured_homes': st.column_config.NumberColumn('Low effect (%)', format='%+.1f'),
                'change_%_middle': st.column_config.NumberColumn('Middle (%)', format='%+.1f'),
                'change_%_physics': st.column_config.NumberColumn('High effect (%)', format='%+.1f')})

        with tabs[2]:
            if res['settings'] is None:
                st.info('Controls and hot water settings are used when a design from an installer is entered '
                        '(Level 2).', icon=':material/info:')
            else:
                st.caption('Each chart changes one setting and keeps everything else as you entered it. Green: less '
                           'electricity. These are patterns seen in the monitored homes, not guaranteed effects, and '
                           'they are small next to the heat demand of the home.')
                sd = res['settings']
                for name in dict.fromkeys(sd['setting']):
                    st.markdown('**' + SETTING_TITLES.get(name, name) + '**')
                    if name in ('legionella_frequency', 'dhw_target_temperature'):
                        st.caption('Safety first: hot water temperature and the legionella cycle protect against legionella '
                                   'bacteria. Do not lower or switch them off just to save electricity. Ask your '
                                   'installer.')
                    st.altair_chart(setting_chart(sd[sd['setting'] == name]), width='stretch')

        with tabs[3]:
            st.markdown('\n'.join('- ' + friendly(n) for n in res['notes'] if not n.startswith('WARNING')))
            st.write('')
            det = details_table(s, conf)
            st.dataframe(det, hide_index=True, width='stretch')
            m = res['monthly'].reset_index()
            m.insert(0, 'month_name', hpm_tool.MONTHS)
            c1, c2 = st.columns(2)
            c1.download_button('Download monthly results (CSV)', m.round(2).to_csv(index=False), 'monthly_estimate.csv',
                               'text/csv', width='stretch', icon=':material/download:')
            c2.download_button('Download summary (CSV)', det.to_csv(index=False), 'summary_estimate.csv', 'text/csv',
                               width='stretch', icon=':material/download:')

        with tabs[4]:
            ind = tool['settings'].get('indoor', {})
            st.markdown('''
**Data.** ''' + str(tool['settings']['n_homes']) + ''' UK homes with air source heat pumps and metered heat and
electricity on HeatpumpMonitor.org (''' + format(tool['settings']['n_days'], ',') + ''' days), with ERA5 weather at the height of each
home. Only homes
with approved (MID) meters, almost a full last year of data, a complete design description and a room temperature sensor
were used; hybrid systems and systems with a backup heater were left out.

**Models.** Two models work together, day by day:

- **Heat:** a physics degree-day model (colder day, more heat) that a random forest corrects.
  With the design (Level 2), it also uses the heat loss and the other design details.
- **Efficiency (COP):** LightGBM, which learns the electricity per unit of heat from the weather, the home, the design
  and the day's heat.
- **Electricity** = heat / efficiency, summed over each year of 2016 to 2025 and averaged.

**Ranges.** Every home was predicted by models that had never seen it (5 groups of homes). The ranges are the spread
of those errors, separately for small, medium and large homes. ''' + tested_text(tool['settings']) + '''

**Indoor temperature.** A range between the effect seen in the monitored homes and the physics effect.

**Limits.**

- The homes on HeatpumpMonitor.org mostly have well-designed systems (typical SPF ''' + format(
                tool['settings'].get('typical_spf', 4.08), '.2f') + '''). Real installations can be worse: the average
  in a UK government trial of 2020 to 2023 (428 air source heat pumps) was ''' + str(hpm_tool.PAST_SPF) + '''.
- Differences in efficiency between well-installed systems could not be predicted before installation.
- UK houses and bungalows only (no flats), air source heat pumps only. Very large or unusual homes get a warning.
- This is an estimate for a home as described, not a design tool or a quote. Small changes of the heat loss or the heat
  pump size change the result in steps, and less than physics would.
''')

st.markdown('<div class="hp-foot">Data: HeatpumpMonitor.org (CC BY 4.0). Weather: ERA5 (Copernicus) via Open-Meteo '
            '(CC BY 4.0). Postcodes: postcodes.io (contains ONS, OS and Royal Mail data). Models: hpm_tool '
            + hpm_tool.VERSION + ', trained on data downloaded on ' + data_date_text(tool['settings'])
            + '. Your inputs are used only for this estimate and are not stored.</div>', unsafe_allow_html=True)
