#!/usr/bin/env python
"""Edge-IIoTset pcaps -> Zeek flows in the TON_IoT network schema, labelled from the authors' CSVs.

Steps (one pcap at a time, resumable):
  1. zeek -C -r <pcap> LogAscii::use_json=T   -> conn / dns / http / ssl / weird logs
  2. one row per conn uid; the first dns / http / ssl / weird record of the uid is joined
     (TON_IoT processed-network layout, TON_IoT conventions for absent fields)
  3. labels
       Normal traffic/<sensor>/<sensor>.pcap         -> every flow 'normal'
       Attack traffic/<Attack>_attack.pcap            -> by IP pair, from <Attack>_attack.csv:
         the authors label every packet (Attack_label 0/1, Attack_type). An unordered IP pair whose
         packets are >= --pure attack packets labels its flows with the file's attack type; a pair
         with <= 1 - --pure attack packets labels them 'normal'; mixed pairs and pairs absent from
         the CSV are dropped (counted in the report). Non-IP flows cannot be labelled and are dropped.
  4. edge_flows_<n>.csv per pcap + label_report.csv (counts per file and rule)

Usage (Colab):
    python scripts/edge_zeek_flows.py --raw "<Drive>/Edge-IIoTset dataset" --out "<Drive>/edgeiiot/flows" \
        --work /content/zeek_work
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ZEEK = "/opt/zeek/bin/zeek"

CONN = {"ts": "ts", "uid": "uid", "id.orig_h": "src_ip", "id.orig_p": "src_port", "id.resp_h": "dst_ip",
        "id.resp_p": "dst_port", "proto": "proto", "service": "service", "duration": "duration",
        "orig_bytes": "src_bytes", "resp_bytes": "dst_bytes", "conn_state": "conn_state",
        "missed_bytes": "missed_bytes", "orig_pkts": "src_pkts", "orig_ip_bytes": "src_ip_bytes",
        "resp_pkts": "dst_pkts", "resp_ip_bytes": "dst_ip_bytes"}
DNS = {"query": "dns_query", "qclass": "dns_qclass", "qtype": "dns_qtype", "rcode": "dns_rcode",
       "AA": "dns_AA", "RD": "dns_RD", "RA": "dns_RA", "rejected": "dns_rejected"}
SSL = {"version": "ssl_version", "cipher": "ssl_cipher", "resumed": "ssl_resumed",
       "established": "ssl_established", "subject": "ssl_subject", "issuer": "ssl_issuer"}
HTTP = {"trans_depth": "http_trans_depth", "method": "http_method", "uri": "http_uri",
        "referrer": "http_referrer", "version": "http_version", "request_body_len": "http_request_body_len",
        "response_body_len": "http_response_body_len", "status_code": "http_status_code",
        "user_agent": "http_user_agent", "orig_mime_types": "http_orig_mime_types",
        "resp_mime_types": "http_resp_mime_types"}
WEIRD = {"name": "weird_name", "addl": "weird_addl", "notice": "weird_notice"}

# Absent values as in TON_IoT's processed network CSVs (checked on the prepared TON_IoT data: numeric
# conn, dns and http fields are 0 when absent; text fields and http_trans_depth are '-')
ZERO_IF_ABSENT = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
                  "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype", "dns_rcode",
                  "http_request_body_len", "http_response_body_len", "http_status_code"]


def run_zeek(pcap: Path, wd: Path) -> Path:
    wd.mkdir(parents=True, exist_ok=True)
    if not (wd / "conn.log").exists():
        subprocess.run([ZEEK, "-C", "-r", str(pcap.resolve()), "LogAscii::use_json=T"], cwd=wd, check=True)
    return wd


def read_log(wd: Path, name: str) -> pd.DataFrame:
    f = wd / f"{name}.log"
    if not f.exists() or f.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_json(f, lines=True, dtype=False)


def _val(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, (list, tuple)):
        return ",".join(map(str, v)) if len(v) else "-"
    return str(v)


def _first(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    if df.empty or "uid" not in df:
        return pd.DataFrame(columns=["uid"] + list(cols.values()))
    df = df.sort_values("ts", kind="stable").drop_duplicates("uid", keep="first")
    out = pd.DataFrame({"uid": df["uid"]})
    for k, v in cols.items():
        out[v] = df[k].map(_val) if k in df else "-"
    return out


def zeek_flows(wd: Path) -> pd.DataFrame:
    conn = read_log(wd, "conn")
    if conn.empty:
        return pd.DataFrame()
    f = pd.DataFrame({v: (conn[k].map(_val) if k in conn else "-") for k, v in CONN.items()})
    f["ts"] = conn["ts"].astype(float)
    for name, cols in [("dns", DNS), ("http", HTTP), ("ssl", SSL), ("weird", WEIRD)]:
        f = f.merge(_first(read_log(wd, name), cols), on="uid", how="left")
    f = f.fillna("-")
    for c in ZERO_IF_ABSENT:
        f[c] = f[c].replace("-", "0")
    return f


def attack_name(pcap: Path) -> str:
    return re.sub(r"_attack$", "", pcap.stem, flags=re.I).lower()


def pair_labels(csv: Path, pure: float) -> tuple[dict, dict]:
    """{frozenset(ip_a, ip_b): label or None (mixed)}, {attack_type value counts}."""
    use = ["ip.src_host", "ip.dst_host", "Attack_label", "Attack_type"]
    acc, types = {}, {}
    for ch in pd.read_csv(csv, usecols=lambda c: c.strip() in use, dtype=str, chunksize=500_000,
                          low_memory=False):
        ch.columns = [c.strip() for c in ch.columns]
        ch = ch.dropna(subset=["ip.src_host", "ip.dst_host"])
        ch = ch[(ch["ip.src_host"] != "0") & (ch["ip.dst_host"] != "0")]
        lab = pd.to_numeric(ch["Attack_label"], errors="coerce").fillna(0).astype(int)
        for t, n in ch.loc[lab == 1, "Attack_type"].value_counts().items():
            types[t] = types.get(t, 0) + int(n)
        a, b = ch["ip.src_host"].str.strip(), ch["ip.dst_host"].str.strip()
        key = np.where(a < b, a + "|" + b, b + "|" + a)
        g = pd.DataFrame({"k": key, "l": lab}).groupby("k").l.agg(["sum", "count"])
        for k, r in g.iterrows():
            s, n = acc.get(k, (0, 0))
            acc[k] = (s + int(r["sum"]), n + int(r["count"]))
    out = {}
    for k, (s, n) in acc.items():
        share = s / n
        out[k] = "attack" if share >= pure else ("normal" if share <= 1 - pure else None)
    return out, types


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder holding 'Normal traffic' and 'Attack traffic'")
    ap.add_argument("--out", required=True, help="output folder for edge_flows_<n>.csv")
    ap.add_argument("--work", default="/content/zeek_work", help="scratch folder for Zeek logs")
    ap.add_argument("--pure", type=float, default=0.99, help="share of attack packets for a pure pair")
    ap.add_argument("--only", nargs="*", default=[], help="process only pcaps whose name contains one of these")
    a = ap.parse_args()
    raw, out, work = Path(a.raw), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    pcaps = sorted(raw.rglob("*.pcap")) + sorted(raw.rglob("*.pcapng"))
    pcaps = [p for p in pcaps if not a.only or any(s.lower() in p.name.lower() for s in a.only)]
    if not pcaps:
        raise SystemExit(f"no pcaps under {raw}")
    rep_path = out / "label_report.csv"
    rep = pd.read_csv(rep_path) if rep_path.exists() else pd.DataFrame()
    for i, p in enumerate(pcaps, 1):
        dst = out / f"edge_flows_{i}.csv"
        if dst.exists():
            print(f"[{i}/{len(pcaps)}] {p.name}: done"); continue
        is_attack = "attack" in str(p.parent).lower() or p.stem.lower().endswith("_attack")
        print(f"[{i}/{len(pcaps)}] {p.name} ({p.stat().st_size / 1e6:.0f} MB) zeek ...", flush=True)
        f = zeek_flows(run_zeek(p, work / p.stem))
        n0 = len(f)
        r = {"pcap": str(p.relative_to(raw)), "flows_zeek": n0}
        if not is_attack:
            f["type"], f["label"] = "normal", "0"
            r.update(normal=n0, attack=0, dropped_mixed=0, dropped_unmatched=0)
        else:
            csv = p.with_suffix(".csv")
            if not csv.exists():
                raise SystemExit(f"label CSV missing for {p.name}: expected {csv.name} next to it")
            lab, types = pair_labels(csv, a.pure)
            key = np.where(f.src_ip < f.dst_ip, f.src_ip + "|" + f.dst_ip, f.dst_ip + "|" + f.src_ip)
            pl = pd.Series(key).map(lambda k: lab.get(k, "unmatched")).to_numpy()
            r.update(normal=int((pl == "normal").sum()), attack=int((pl == "attack").sum()),
                     dropped_mixed=int(sum(x is None for x in pl)),
                     dropped_unmatched=int((pl == "unmatched").sum()),
                     csv_attack_types=json.dumps(types))
            keep = np.array([x in ("normal", "attack") for x in pl])
            f = f[keep].copy()
            f["type"] = np.where(pl[keep] == "attack", attack_name(p), "normal")
            f["label"] = np.where(pl[keep] == "attack", "1", "0")
        f["pcap"] = p.stem
        f.to_csv(dst, index=False)
        rep = pd.concat([rep, pd.DataFrame([r])], ignore_index=True)
        rep.to_csv(rep_path, index=False)
        print("   ", {k: v for k, v in r.items() if k != "csv_attack_types"}, flush=True)
    print(rep.to_string())


if __name__ == "__main__":
    main()
