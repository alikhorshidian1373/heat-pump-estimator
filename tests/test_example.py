"""Offline check: the example home must give the numbers that the training notebook saved (models/example_expected.json).

Run from the repository folder:  python tests/test_example.py
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import hpm_tool  # noqa: E402


def main():
    tool = hpm_tool.load(os.path.join(ROOT, 'models'))
    with open(os.path.join(ROOT, 'models', 'example_expected.json')) as f:
        cases = json.load(f)
    for case in cases:
        home = case['home']
        w = pd.read_csv(os.path.join(ROOT, 'weather_cache',
                                     hpm_tool.weather_file_name(home['latitude'], home['longitude'])))
        s = hpm_tool.predict_home(tool, home, case['level'], weather_data=w,
                                  higher_by_m=case.get('higher_by_m'))['summary']
        found = {'heat': s.loc['Heat (kWh/year)', 'typical_year'], 'elec': s.loc['Electricity (kWh/year)', 'typical_year'],
                 'lower_80': s.loc['Electricity (kWh/year)', 'lower_80%'],
                 'upper_80': s.loc['Electricity (kWh/year)', 'upper_80%']}
        for k, v in found.items():
            assert abs(v / case[k] - 1) < 0.005, (case['level'], k, v, case[k])
        print('OK', case['level'], 'electricity', format(round(found['elec'], -1), ',.0f'), 'kWh/year')


if __name__ == '__main__':
    main()
