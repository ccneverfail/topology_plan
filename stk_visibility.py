"""Export satellite positions and access records from a saved STK 12 scenario."""
import argparse
from datetime import datetime, timedelta
from itertools import combinations, product
import json
from pathlib import Path

from config_data_loader import ACCESS_FILE, END_TIME, GROUND_STATIONS, START_TIME


TIME_FORMAT = "%d %b %Y %H:%M:%S.%f"
SEED_OBJECTS = {"LEO", "MEO", "GEO"}
GEO_ACCESS_FILE = "access_geo_geo.json"


def export_access(output, pairs, start, stop):
    epoch = datetime.strptime(START_TIME, TIME_FORMAT)

    def utc(seconds):
        return (epoch + timedelta(seconds=float(seconds) - float(start))).strftime(TIME_FORMAT)

    with output.open("x", encoding="utf-8") as stream:
        stream.write('{"time_interval":' + json.dumps(f"{START_TIME}/{END_TIME}"))
        stream.write(',"access_data":[\n')
        first = True
        for src, dst in pairs:
            access = src.GetAccessToObject(dst)
            access.SpecifyAccessTimePeriod(start, stop)
            access.ComputeAccess()
            intervals = access.ComputedAccessIntervalTimes
            if not intervals.Count:
                continue
            records = [[utc(a), utc(b)] for a, b in intervals.ToArray(0, intervals.Count)]
            if not first:
                stream.write(",\n")
            json.dump(
                dict(src=src.InstanceName, dst=dst.InstanceName, access_interval=records),
                stream,
            )
            first = False
        stream.write("\n]}\n")


def export_positions(output, satellites, interfaces, start, stop):
    positions = {}
    for sat in satellites:
        cartesian = sat.DataProviders.Item("Cartesian Position")
        group = cartesian.QueryInterface(interfaces.IAgDataProviderGroup)
        fixed = group.Group.Item("Fixed").QueryInterface(interfaces.IAgDataPrvTimeVar)
        result = fixed.ExecElements(start, stop, 60, ["Time", "x", "y", "z"])
        points = [[round(x, 2), round(y, 2), round(z, 2)]
                  for _, x, y, z in result.DataSets.ToArray()]
        if len(points) != 1441:
            raise ValueError(f"Unexpected position count for {sat.InstanceName}")
        positions[sat.InstanceName] = {"pos": points}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(dict(start_time=START_TIME, stop_time=END_TIME, time_step=60,
                       count=1441, positions=positions), stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--stk-objects-dll", type=Path, required=True)
    parser.add_argument("--engine", action="store_true",
                        help="Use the installed STK Engine instead of STK Desktop")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--kinds", nargs="+", choices=["positions", *ACCESS_FILE, "GEO-GEO"],
                        default=["positions", *ACCESS_FILE])
    args = parser.parse_args()

    from comtypes.client import CreateObject, GetModule

    interfaces = GetModule(str(args.stk_objects_dll.resolve(strict=True)))
    if args.engine:
        app = CreateObject("STKX12.Application")
        app.NoGraphics = True
        root = CreateObject("AgStkObjects12.AgStkObjectRoot")
    else:
        app = CreateObject("STK12.Application")
        app.Visible = False
        root = app.Personality2
    root.Load(str(args.scenario.resolve(strict=True)))
    obj = root.CurrentScenario
    scenario = obj.QueryInterface(interfaces.IAgScenario)
    root.UnitPreferences.SetCurrentUnit("DateFormat", "UTCG")
    if any(datetime.strptime(actual, TIME_FORMAT) != datetime.strptime(expected, TIME_FORMAT)
           for actual, expected in [(scenario.StartTime, START_TIME),
                                    (scenario.StopTime, END_TIME)]):
        raise ValueError("Scenario analysis period differs from the experiment configuration")
    root.UnitPreferences.SetCurrentUnit("DateFormat", "EpSec")
    root.UnitPreferences.SetCurrentUnit("Distance", "km")
    start, stop = scenario.StartTime, scenario.StopTime
    satellites = [
        sat.QueryInterface(interfaces.IAgStkObject)
        for sat in obj.Children.GetElements(interfaces.eSatellite)
        if sat.InstanceName not in SEED_OBJECTS
    ]
    facilities = [
        fac.QueryInterface(interfaces.IAgStkObject)
        for fac in obj.Children.GetElements(interfaces.eFacility)
    ]
    leo, meo, geo = ([s for s in satellites if s.InstanceName.startswith(layer)]
                     for layer in ("LEO", "MEO", "GEO"))
    if (len(leo), len(meo), len(geo), len(satellites)) != (690, 24, 6, 720):
        raise ValueError("Unexpected satellite inventory")
    if {fac.InstanceName for fac in facilities} != set(GROUND_STATIONS):
        raise ValueError("Unexpected ground-station inventory")
    pairs = {
        "LEO-LEO": combinations(leo, 2),
        "MEO-MEO": combinations(meo, 2),
        "MEO-LEO": product(meo, leo),
        "GEO-ALL": product(geo, meo + leo),
        "GEO-GEO": combinations(geo, 2),
        "GS-ALL": product(facilities, satellites),
    }
    (args.out / "access_data").mkdir(parents=True, exist_ok=True)
    for kind in dict.fromkeys(args.kinds):
        print(f"Exporting {kind}", flush=True)
        if kind == "positions":
            export_positions(args.out / "sat_position_data_v2.json", satellites,
                             interfaces, start, stop)
        else:
            filename = GEO_ACCESS_FILE if kind == "GEO-GEO" else Path(ACCESS_FILE[kind]).name
            export_access(args.out / "access_data" / filename, pairs[kind], start, stop)


if __name__ == "__main__":
    main()
