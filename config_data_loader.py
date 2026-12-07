"""Simulation paths, time grid, and ground stations."""

SATELLITE_POSITION_FILE = './data/sat_position_data_v2.json'

ACCESS_FILE = {
    'LEO-LEO': './data/access_data/access_leo_leo.json',
    'MEO-MEO': './data/access_data/access_meo_meo.json',
    'MEO-LEO': './data/access_data/access_meo_leo.json',
    'GEO-ALL': './data/access_data/access_geo_other_v1.json',
    'GS-ALL': './data/access_data/access_facility_all_v1.json'
}

ACCESS_MATRIX_NPY = './data/vis_matrix_all_1.npy'  # Three duplicate/seed satellites already removed.

GROUND_STATIONS = {
    "Sanya": (18.25, 109.51),
    "Xian": (34.34, 108.94),
    "Urumqi": (43.83, 87.60),
    "Mohe": (52.97, 122.54),
    "XiongAn": (38.99, 116.10),
    "Chongqing": (29.56, 106.55),
    "Shenzhen": (22.55, 114.05)
}

ELEVATION_LIMIT_DEG = 20

START_TIME = "22 May 2025 00:00:00.000000"
END_TIME = "23 May 2025 00:00:00.000000"

TIME_STEPS = 1441

SAT_NUM = 720  # 690 LEO + 24 MEO + 6 GEO, after removing GEO/LEO/MEO seed objects.
GS_NUM = len(GROUND_STATIONS) #7

NODE_NUM = SAT_NUM + GS_NUM
