"""Dataset specifications: how to read each NIDS dataset into the common internal schema.

Internal schema (all strings until typing):
  model features (grouped)  +  audit-only columns (ids, excluded groups)  +  ts, type, label

Each spec defines:
  groups          {group: {"num": [...], "cat": [...]}} of candidate behavioural features
  id_cols         identifiers (IPs, ports, ...) -> never model features, probed for leakage
  extra_excluded  other columns never used as features (e.g. a second timestamp)
  flagged_groups  groups kept out of the model by default because they are suspected
                  shortcuts; still probed in the audit (override with --include-groups)
  primary_group / key_features  defaults for scenario placeholders (@primary, @k1..)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

from .features import GROUPS as TON_GROUPS, KEY_FEATURES as TON_KEY, TEXT_COLS as TON_TEXT


def norm_cols(cols):
    return [re.sub(r"\s+", "", str(c).replace("﻿", "")).strip().lower() for c in cols]


@dataclass
class DatasetSpec:
    name: str
    groups: dict
    id_cols: list
    find_files: Callable[[Path], list]
    read_chunks: Callable[[Path, int], Iterator[pd.DataFrame]]
    target_col: str
    label_col: str | None
    ts_col: str
    normalize_target: Callable[[pd.Series], pd.Series]
    extra_excluded: list = field(default_factory=list)
    flagged_groups: list = field(default_factory=list)
    text_cols: dict = field(default_factory=dict)
    primary_group: str | None = None
    key_features: list | None = None
    notes: str = ""

    def feature_lists(self, include_text=False, include_groups=()):
        num, cat, group_of = [], [], {}
        for g, d in self.groups.items():
            if g in self.flagged_groups and g not in include_groups:
                continue
            for c in d.get("num", []):
                num.append(c); group_of[c] = g
            for c in d.get("cat", []) + (self.text_cols.get(g, []) if include_text else []):
                cat.append(c); group_of[c] = g
        return num, cat, group_of

    def audit_only_cols(self, include_groups=()):
        """Columns kept in the sample only for leakage probes."""
        cols, group_of = list(self.id_cols), {c: "id" for c in self.id_cols}
        for g in self.flagged_groups:
            if g in include_groups:
                continue
            for c in self.groups[g].get("num", []) + self.groups[g].get("cat", []):
                cols.append(c); group_of[c] = g
        return cols, group_of


# ---------------------------------------------------------------------------
# TON_IoT network flows (Zeek)
# ---------------------------------------------------------------------------
def _ton_files(root: Path):
    files = [p for p in Path(root).rglob("*.csv")
             if re.match(r"network_dataset_\d+\.csv$", p.name.lower())
             and "train_test" not in str(p).lower()]
    return sorted(files, key=lambda p: int(re.findall(r"\d+", p.name)[-1]))


def _ton_read(path: Path, chunksize: int):
    for ch in pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[], chunksize=chunksize,
                          encoding="utf-8-sig", encoding_errors="replace", low_memory=False):
        ch.columns = norm_cols(ch.columns)
        yield ch


TONIOT = DatasetSpec(
    name="toniot", groups=TON_GROUPS, text_cols=TON_TEXT,
    id_cols=["src_ip", "src_port", "dst_ip", "dst_port"], extra_excluded=["uid", "http_referrer"],
    find_files=_ton_files, read_chunks=_ton_read,
    target_col="type", label_col="label", ts_col="ts",
    normalize_target=lambda s: s.str.strip().str.lower(),
    primary_group="conn", key_features=TON_KEY,
    notes="TON_IoT Processed_Network_dataset (Zeek); 23 CSVs with header.")


# ---------------------------------------------------------------------------
# UNSW-NB15 (Argus + Bro), the 4 full CSVs (no header, 49 columns)
# ---------------------------------------------------------------------------
UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl",
    "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb",
    "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "sjit", "djit", "stime", "ltime", "sintpkt",
    "dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd",
    "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label"]

UNSW_GROUPS = {
    # flow-level basics (Argus): the analogue of TON_IoT's conn group
    "basic": {"num": ["dur", "sbytes", "dbytes", "sloss", "dloss", "sload", "dload", "spkts", "dpkts"],
              "cat": ["proto", "state", "service"]},
    "content": {"num": ["swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth",
                        "res_bdy_len"], "cat": []},
    "timing": {"num": ["sjit", "djit", "sintpkt", "dintpkt", "tcprtt", "synack", "ackdat"], "cat": []},
    "app": {"num": ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"], "cat": []},
    # suspected shortcut: attack hosts in the testbed have characteristic TTLs
    "ttl": {"num": ["sttl", "dttl", "ct_state_ttl"], "cat": []},
    # counts over the previous 100 connections (time order): context from neighbouring flows,
    # the same kind of artefact as LOCF on class-clustered data
    "context": {"num": ["ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
                        "ct_dst_sport_ltm", "ct_dst_src_ltm"], "cat": []},
}


def _unsw_files(root: Path):
    files = [p for p in Path(root).rglob("*.csv") if re.fullmatch(r"unsw-nb15_[1-4]\.csv", p.name.lower())]
    return sorted(files, key=lambda p: p.name.lower())


def _unsw_names(root_hint: Path) -> list[str]:
    """Column names from NUSW-NB15_features.csv if present, else the documented list."""
    for p in Path(root_hint).rglob("*features*.csv"):
        if "nb15" in p.name.lower():
            try:
                f = pd.read_csv(p, encoding="latin-1")
                col = [c for c in f.columns if c.strip().lower() == "name"]
                if col:
                    names = norm_cols(f[col[0]].tolist())
                    if len(names) == 49:
                        return names
            except Exception:
                pass
    return UNSW_COLUMNS


def _unsw_read(path: Path, chunksize: int):
    names = _unsw_names(path.parent)
    for ch in pd.read_csv(path, header=None, names=names, dtype=str, keep_default_na=False,
                          na_values=[], chunksize=chunksize, encoding="latin-1", low_memory=False):
        if ch.shape[1] != 49:
            raise ValueError(f"{path.name}: expected 49 columns, got {ch.shape[1]}")
        yield ch


def _unsw_target(s: pd.Series) -> pd.Series:
    t = s.str.strip().str.lower()
    t = t.where(t != "", "normal")
    return t.replace({"backdoors": "backdoor"})


UNSW_NB15 = DatasetSpec(
    name="unsw_nb15", groups=UNSW_GROUPS,
    id_cols=["srcip", "sport", "dstip", "dsport", "is_sm_ips_ports"], extra_excluded=["ltime"],
    flagged_groups=["ttl", "context"],
    find_files=_unsw_files, read_chunks=_unsw_read,
    target_col="attack_cat", label_col="label", ts_col="stime",
    normalize_target=_unsw_target,
    primary_group=None, key_features=None,  # both chosen by the builder audit (most important group)
    notes="UNSW-NB15 full CSVs UNSW-NB15_1..4.csv (no header, 49 columns); empty attack_cat = normal.")

# ---------------------------------------------------------------------------
# CIC IoT-DIAD 2024, AD flow-based features (CICFlowMeter, 84 columns)
# Label column is the CICFlowMeter placeholder 'NeedManualLabel' -> class from the folder path:
#   <root>/<category>/<subtype>/<file>.pcap_Flow.csv  or  <root>/<category>/<file>.pcap_Flow.csv
# ---------------------------------------------------------------------------
DIAD_CATEGORIES = {"benign": "normal", "mirai": "mirai", "recon": "recon", "brute_forece": "brute_force",
                   "brute_force": "brute_force", "bruteforce": "brute_force", "ddos": "ddos", "dos": "dos",
                   "spoofing": "spoofing", "web_based": "web", "web-based": "web", "webbased": "web"}

DIAD_GROUPS = {
    "volume": {"num": ["flowduration", "totalfwdpacket", "totalbwdpackets", "totallengthoffwdpacket",
                       "totallengthofbwdpacket", "subflowfwdpackets", "subflowfwdbytes",
                       "subflowbwdpackets", "subflowbwdbytes", "fwdactdatapkts"],
               "cat": ["protocol"]},
    "pktlen": {"num": ["fwdpacketlengthmax", "fwdpacketlengthmin", "fwdpacketlengthmean",
                       "fwdpacketlengthstd", "bwdpacketlengthmax", "bwdpacketlengthmin",
                       "bwdpacketlengthmean", "bwdpacketlengthstd", "packetlengthmin", "packetlengthmax",
                       "packetlengthmean", "packetlengthstd", "packetlengthvariance", "averagepacketsize",
                       "fwdsegmentsizeavg", "bwdsegmentsizeavg", "fwdsegsizemin"], "cat": []},
    "rate": {"num": ["flowbytes/s", "flowpackets/s", "fwdpackets/s", "bwdpackets/s", "down/upratio",
                     "fwdbytes/bulkavg", "fwdpacket/bulkavg", "fwdbulkrateavg", "bwdbytes/bulkavg",
                     "bwdpacket/bulkavg", "bwdbulkrateavg"], "cat": []},
    "iat": {"num": ["flowiatmean", "flowiatstd", "flowiatmax", "flowiatmin", "fwdiattotal", "fwdiatmean",
                    "fwdiatstd", "fwdiatmax", "fwdiatmin", "bwdiattotal", "bwdiatmean", "bwdiatstd",
                    "bwdiatmax", "bwdiatmin", "activemean", "activestd", "activemax", "activemin",
                    "idlemean", "idlestd", "idlemax", "idlemin"], "cat": []},
    "flags": {"num": ["fwdpshflags", "bwdpshflags", "fwdurgflags", "bwdurgflags", "finflagcount",
                      "synflagcount", "rstflagcount", "pshflagcount", "ackflagcount", "urgflagcount",
                      "cwrflagcount", "eceflagcount", "fwdheaderlength", "bwdheaderlength"], "cat": []},
    # TCP initial window sizes fingerprint the sending OS/device (cf. TTL in UNSW-NB15) -> flagged
    "initwin": {"num": ["fwdinitwinbytes", "bwdinitwinbytes"], "cat": []},
}
DIAD_IDS = ["flowid", "srcip", "srcport", "dstip", "dstport"]

# Older CICFlowMeter (CIC-IDS2017-style) column names, after norm_cols -> names used above
DIAD_ALIASES = {
    "sourceip": "srcip", "src_ip": "srcip", "sourceport": "srcport", "src_port": "srcport",
    "destinationip": "dstip", "dst_ip": "dstip", "destinationport": "dstport", "dst_port": "dstport",
    "totalfwdpackets": "totalfwdpacket", "totalbackwardpackets": "totalbwdpackets",
    "totallengthoffwdpackets": "totallengthoffwdpacket", "totallengthofbwdpackets": "totallengthofbwdpacket",
    "minpacketlength": "packetlengthmin", "maxpacketlength": "packetlengthmax",
    "avgfwdsegmentsize": "fwdsegmentsizeavg", "avgbwdsegmentsize": "bwdsegmentsizeavg",
    "fwdavgbytes/bulk": "fwdbytes/bulkavg", "fwdavgpackets/bulk": "fwdpacket/bulkavg",
    "fwdavgbulkrate": "fwdbulkrateavg", "bwdavgbytes/bulk": "bwdbytes/bulkavg",
    "bwdavgpackets/bulk": "bwdpacket/bulkavg", "bwdavgbulkrate": "bwdbulkrateavg",
    "init_win_bytes_forward": "fwdinitwinbytes", "init_win_bytes_backward": "bwdinitwinbytes",
    "act_data_pkt_fwd": "fwdactdatapkts", "min_seg_size_forward": "fwdsegsizemin",
    "cweflagcount": "cwrflagcount", "totalbwdpacket": "totalbwdpackets",
}


def diad_columns(cols) -> list[str]:
    """Normalise CICFlowMeter column names (any version) to the names used in DIAD_GROUPS."""
    out = [DIAD_ALIASES.get(c, c) for c in norm_cols(cols)]
    seen, res = set(), []
    for c in out:  # duplicated names (e.g. 'Fwd Header Length.1') -> keep the first
        res.append(c if c not in seen else c + "__dup")
        seen.add(c)
    return res
_INF_TOKENS = {"Infinity", "-Infinity", "inf", "-inf", "Inf", "NaN", "nan", "infinity"}


def diad_class_from_path(path: Path, level: str = "category") -> str:
    """Category (or category/subtype) from the folder names; files directly in the category
    folder take their subtype from the file name (e.g. Mirai-greeth_flood12.pcap_Flow.csv)."""
    parts = list(Path(path).parts)
    for i in range(len(parts) - 2, -1, -1):
        key = parts[i].strip().lower()
        if key in DIAD_CATEGORIES:
            cat = DIAD_CATEGORIES[key]
            if level == "category" or cat == "normal":
                return cat
            if i + 1 < len(parts) - 1:
                sub = parts[i + 1]
            else:
                sub = re.sub(r"\d*(\.pcap.*|\.csv)$", "", Path(path).name)
            sub = re.sub(r"[^a-z0-9]+", "_", sub.strip().lower()).strip("_")
            return f"{cat}:{sub}"
    raise ValueError(f"cannot infer class from path {path} (no known category folder)")


def _diad_files(root: Path):
    out = []
    for p in sorted(Path(root).rglob("*.csv")):
        try:
            diad_class_from_path(p.relative_to(root))
        except ValueError:
            continue
        if p.stat().st_size > 0:
            out.append(p)
    return out


# The 84 CICFlowMeter columns in file order (used for files saved without a header row)
DIAD_RAW_COLUMNS = ['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Protocol', 'Timestamp', 'Flow Duration', 'Total Fwd Packet', 'Total Bwd packets', 'Total Length of Fwd Packet', 'Total Length of Bwd Packet', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std', 'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s', 'Packet Length Min', 'Packet Length Max', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count', 'Down/Up Ratio', 'Average Packet Size', 'Fwd Segment Size Avg', 'Bwd Segment Size Avg', 'Fwd Bytes/Bulk Avg', 'Fwd Packet/Bulk Avg', 'Fwd Bulk Rate Avg', 'Bwd Bytes/Bulk Avg', 'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg', 'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes', 'FWD Init Win Bytes', 'Bwd Init Win Bytes', 'Fwd Act Data Pkts', 'Fwd Seg Size Min', 'Active Mean', 'Active Std', 'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min', 'Label']
_IP_FLOWID = re.compile(r"^\s*\d{1,3}(\.\d{1,3}){3}-")


def diad_layout(path: Path):
    """('header', raw_cols) | ('noheader', DIAD_RAW_COLUMNS) | ('bad', raw_cols) | ('empty', [])."""
    try:
        raw = list(pd.read_csv(path, nrows=0, encoding="utf-8-sig", encoding_errors="replace").columns)
    except pd.errors.EmptyDataError:
        return "empty", []
    cols = diad_columns(raw)
    if all(c in cols for c in ("srcip", "dstip", "dstport", "protocol", "timestamp")):
        return "header", raw
    if raw and _IP_FLOWID.match(str(raw[0])) and len(raw) == len(DIAD_RAW_COLUMNS):
        return "noheader", list(DIAD_RAW_COLUMNS)
    return "bad", raw


# Folder classes whose flows are dominated by the attack itself (label check, 2026-11-29):
# <1% of flows share a (src, dst, dport, proto) tuple with the benign captures and 85-99% touch
# hosts absent from benign traffic. The other folders are mostly background traffic: ICMP, GRE
# (Mirai greeth) and ARP are not TCP/UDP flows in CICFlowMeter, and the low-volume web/brute-force/
# recon/spoofing captures are dominated by DNS/HTTPS/device-cloud traffic (ports 53/443/32100).
DIAD_CLEAN_CLASSES = ["normal", "dos:dos_syn_flood", "dos:dos_udp_flood", "dos:dos_http_flood",
                      "ddos:ddos_ack_fragmentation", "ddos:ddos_http_flood"]

# Day-first: the captures use DD/MM/YYYY (e.g. 22/07/2022). Month-first is a last resort only.
_DIAD_TS_FORMATS = ["%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S",
                    "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S"]


def _diad_ts(s: pd.Series) -> pd.Series:
    best, rate = None, -1.0
    for fmt in _DIAD_TS_FORMATS:
        t = pd.to_datetime(s.str.strip(), format=fmt, errors="coerce")
        r = t.notna().mean()
        if r > rate:
            best, rate = t, r
        if r > 0.999:
            break
    # unix seconds as string (builder converts to numeric)
    secs = (best - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)  # unit-independent
    return secs.astype("Int64").astype(str).where(best.notna(), "")


_BG_KEY = ["srcip", "dstip", "dstport", "protocol"]


def _bg_keys(df: pd.DataFrame) -> pd.Series:
    k = df[_BG_KEY[0]].str.strip()
    for c in _BG_KEY[1:]:
        k = k + "|" + df[c].str.strip()  # vectorised (row-wise join is too slow on ~20M flows)
    return k


class _DiadSource:
    """File finder + chunk reader for one DIAD variant (class level, optional class filter and
    removal of background flows: flows in attack captures whose (src IP, dst IP, dst port, protocol)
    also occurs in the benign captures)."""

    def __init__(self, level: str, keep=None, bg_filter=False):
        self.level, self.keep, self.bg_filter = level, (set(keep) if keep else None), bg_filter
        self.benign_keys: set = set()
        self.stats: dict = {}

    def find_files(self, root: Path):
        files = [p for p in _diad_files(root)
                 if self.keep is None or diad_class_from_path(p.relative_to(root), self.level) in self.keep]
        if self.bg_filter:
            for p in files:
                if diad_class_from_path(p.relative_to(root), self.level) == "normal":
                    for ch in self._raw_chunks(p, 500_000):
                        self.benign_keys.update(_bg_keys(ch).unique())
            print(f"  background filter: {len(self.benign_keys):,} benign (src, dst, dport, proto) tuples")
        return files

    @staticmethod
    def _raw_chunks(path: Path, chunksize: int):
        kind, cols = diad_layout(path)
        if kind in ("empty", "bad"):
            if kind == "bad":
                print(f"  SKIPPED {path.name}: unrecognised columns {cols[:6]}")
            return
        kw = dict(header=None, names=cols) if kind == "noheader" else {}
        reader = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[], chunksize=chunksize,
                             encoding="utf-8-sig", encoding_errors="replace", low_memory=False, **kw)
        for ch in reader:
            ch.columns = diad_columns(ch.columns)
            if "flowid" in ch:
                ch = ch[ch["flowid"].str.strip().str.lower() != "flow id"]  # repeated header lines
            yield ch

    def read_chunks(self, path: Path, chunksize: int):
        cls = diad_class_from_path(path, self.level)
        st = self.stats.setdefault(cls, {"read": 0, "background_removed": 0})
        for ch in self._raw_chunks(path, chunksize):
            st["read"] += len(ch)
            if self.bg_filter and cls != "normal" and self.benign_keys:
                bg = _bg_keys(ch).isin(self.benign_keys)
                st["background_removed"] += int(bg.sum())
                ch = ch[~bg.to_numpy()]
            ch = ch.replace(dict.fromkeys(_INF_TOKENS, "-"))  # undefined rates -> structural
            ch["timestamp"] = _diad_ts(ch["timestamp"])
            ch["diad_class"] = cls
            yield ch


def _diad_spec(name, level, keep=None, bg_filter=False, extra_note=""):
    src = _DiadSource(level, keep, bg_filter)
    return DatasetSpec(
        name=name, groups=DIAD_GROUPS, id_cols=DIAD_IDS, extra_excluded=["label"],
        flagged_groups=["initwin"], find_files=src.find_files, read_chunks=src.read_chunks,
        target_col="diad_class", label_col=None, ts_col="timestamp",
        normalize_target=lambda s: s.str.strip().str.lower(),
        primary_group=None, key_features=None,
        notes=f"CIC IoT-DIAD 2024 AD flow features (CICFlowMeter); class from folder path ({level}); "
              "Infinity/NaN rates encoded as structural (-1); initwin group flagged." + extra_note)


CIC_DIAD = _diad_spec("cic_diad", "category")
CIC_DIAD_SUBTYPE = _diad_spec("cic_diad_subtype", "subtype")
CIC_DIAD_CLEAN = _diad_spec(
    "cic_diad_clean", "subtype", keep=DIAD_CLEAN_CLASSES, bg_filter=True,
    extra_note=" Clean label set: benign + the 5 flood folders whose flows are attack-dominated; "
               "flows sharing a (src, dst, dport, proto) tuple with benign captures removed from attack classes.")

# ---------------------------------------------------------------------------
# Edge-IIoTset as Zeek flows (built from its pcaps by notebooks/07_edge_iiotset_prep.ipynb)
# ---------------------------------------------------------------------------
def _edge_files(root: Path):
    files = [p for p in Path(root).rglob("*.csv") if re.match(r"edge_flows_\d+\.csv$", p.name.lower())]
    return sorted(files, key=lambda p: int(re.findall(r"\d+", p.name)[-1]))


EDGEIIOT = DatasetSpec(
    name="edgeiiot", groups=TON_GROUPS, text_cols=TON_TEXT,
    id_cols=["src_ip", "src_port", "dst_ip", "dst_port"], extra_excluded=["uid", "http_referrer", "pcap"],
    find_files=_edge_files, read_chunks=_ton_read,
    target_col="type", label_col="label", ts_col="ts",
    normalize_target=lambda s: s.str.strip().str.lower(),
    primary_group="conn", key_features=None,
    notes="Edge-IIoTset pcaps processed with Zeek into the TON_IoT network schema (conn joined with "
          "dns/http/ssl/weird by uid); labels from the authors' per-packet attack CSVs by IP pair.")

SPECS = {s.name: s for s in (TONIOT, UNSW_NB15, CIC_DIAD, CIC_DIAD_SUBTYPE, CIC_DIAD_CLEAN, EDGEIIOT)}


def get_spec(name: str) -> DatasetSpec:
    if name not in SPECS:
        raise ValueError(f"unknown dataset {name!r}; available: {list(SPECS)}")
    return SPECS[name]
