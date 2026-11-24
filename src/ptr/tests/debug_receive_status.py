#!/usr/bin/env python3
"""
Debug tool: connect to the ZZK API exactly the way MmtOnlineRlEnv._connect_zzk
does, then try receive_status() a few times with generous logging, printing
whatever actually comes back (or hangs) rather than assuming.

Use this when a script *appears* to connect (ZzkApiClient(...) construction
doesn't raise) but never seems to receive real status -- construction success
alone does NOT prove the underlying TCP connection actually succeeded (see
mmt_bridge's TcpBridge, which silently retries reconnecting on its own if the
connection drops or never establishes -- nothing raises in Python for that).

This script adds one check MmtOnlineRlEnv itself doesn't do: a raw TCP socket
probe to (robot_hostname, robot_port) BEFORE constructing ZzkApiClient at all,
so a plain network-reachability failure (wrong host, firewall, wrong network)
is distinguishable from "connected at the TCP level but never got a payload."

Usage:
    uv run python src/ptr/tests/debug_receive_status.py --robot tzkm0004
"""
import argparse
import socket
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.tests._common import fail, info, ok


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--attempts", type=int, default=10,
                   help="How many receive_status() attempts before giving up.")
    p.add_argument("--interval", type=float, default=0.5,
                   help="Seconds between attempts.")
    return p.parse_args()


def check_tcp_reachable(hostname: str, port: int, timeout: float = 3.0) -> bool:
    """Raw socket connect probe, independent of ZzkApiClient/TcpBridge -- tells
    us whether (hostname, port) is even reachable from THIS machine at all,
    before anything ZZK-API-specific gets involved."""
    try:
        with socket.create_connection((hostname, port), timeout=timeout):
            return True
    except OSError as e:
        fail(f"Raw TCP connect to {hostname}:{port} failed: {e}")
        return False


def main():
    args = parse_args()
    cfg = resolve_robot_params(args)
    info(f"robot={cfg['robot']!r} arm={cfg['arm']!r} "
         f"hostname={cfg['robot_hostname']!r} port={cfg['robot_port']!r}")
    info(f"zzk_api_client_path={cfg['zzk_api_client_path']!r}")

    info(f"Raw TCP reachability check to {cfg['robot_hostname']}:"
         f"{cfg['robot_port']} ...")
    if check_tcp_reachable(cfg["robot_hostname"], cfg["robot_port"]):
        ok("Raw TCP connect succeeded -- the host/port is reachable from this "
           "machine. If receive_status() still never returns below, the "
           "problem is in the ZZK-API-level session, not basic network "
           "reachability.")
    else:
        fail("Raw TCP connect FAILED -- this machine cannot reach "
             f"{cfg['robot_hostname']}:{cfg['robot_port']} at all. "
             "ZzkApiClient's own constructor would NOT have raised on this "
             "(it just retries reconnecting forever in the background) -- "
             "that's almost certainly why 'Connected.' printed but no status "
             "ever arrived. Check hostname/network/firewall before going "
             "further.")
        return

    sys.path.insert(0, cfg["zzk_api_client_path"])
    import zzk_api_client
    info("Constructing ZzkApiClient (same call MmtOnlineRlEnv._connect_zzk "
         "makes) ...")
    client = zzk_api_client.ZzkApiClient(
        cfg["robot_hostname"], port=cfg["robot_port"],
        file_path=cfg["zzk_api_client_path"])
    ok("Constructed (this alone does not prove the ZZK session is receiving "
       "data -- see below).")

    info(f"Trying receive_status() up to {args.attempts} times, "
         f"{args.interval}s apart ...")
    for i in range(args.attempts):
        try:
            status = client.receive_status()
        except Exception as e:  # noqa: BLE001 -- deliberately broad for this debug tool
            fail(f"[{i}] receive_status() RAISED: {type(e).__name__}: {e}")
            time.sleep(args.interval)
            continue
        if status is None:
            fail(f"[{i}] receive_status() returned None")
            time.sleep(args.interval)
            continue
        ok(f"[{i}] Got a status -- timestamp={status.get('timestamp')!r}")
        info(f"    keys = {sorted(status.keys())}")
        info(f"    jig_target_T_chassis = {status.get('jig_target_T_chassis')}")
        info(f"    chassis_T_demonstrated_chassis = "
             f"{status.get('chassis_T_demonstrated_chassis')}")
        info(f"    mobile_base_calibration_valid = "
             f"{status.get('mobile_base_calibration_valid')}")
        info(f"    mobile_base_calibration_count = "
             f"{status.get('mobile_base_calibration_count')}")
        return
    fail(f"Never got a status back after {args.attempts} attempts, despite "
         "the raw TCP probe succeeding -- the connection is reachable at the "
         "socket level but the ZZK-API session itself isn't delivering "
         "status. Check the mmt_zebase terminal for anything unusual right "
         "at this moment (not just crashes -- e.g. repeated 'Did not "
         "receive status in expected time' from zzk_api_client.cc:66 would "
         "point at the SERVER side not sending, which contradicts teleop "
         "working -- worth re-confirming teleop is live AT THE SAME TIME "
         "you run this, not a few minutes earlier).")


if __name__ == "__main__":
    main()
