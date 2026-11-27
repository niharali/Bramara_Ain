"""Reconcile source patient partitions and screen the frozen external record paths."""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from acquire import CHECKSUM_SHA, HERE
from acquire_external import CHECKSUM_SHA as EXTERNAL_SHA, freeze
from external_data import AFIB, OTHER_RHYTHMS, read_external, signal_key
from rhythm import rhythm_features
from waveforms import digest, extract, read_ptbxl_16, require_digest, source_checksums

def checked_index(root, expected):
    if digest(root/"SHA256SUMS.txt") != expected:
        raise ValueError("Unexpected version of released checksums")
    return source_checksums(root)

def internal(root, stage):
    index = checked_index(root, CHECKSUM_SHA)
    for name in ["ptbxl_database.csv", "scp_statements.csv"]:
        require_digest(root,root/name,index)
    previous = pd.read_csv(HERE/"manifests/historical_partitions.csv")
    prior = pd.read_csv(HERE/"manifests/first_confirmation.csv").assign(partition="first_confirmation")
    reserved = pd.read_csv(HERE/"manifests/reserved_confirmation.csv").assign(partition="reserved")
    all_rows = pd.concat([previous,prior,reserved],ignore_index=True)
    meta = pd.read_csv(root/"ptbxl_database.csv")
    if meta.groupby("patient_id").strat_fold.nunique().max() != 1:
        raise ValueError("Release patient occurs in multiple official folds")
    all_rows = all_rows.merge(meta[["ecg_id","filename_lr","strat_fold","patient_id"]], how="left",
                              on=["ecg_id","filename_lr","strat_fold"], validate="one_to_one")
    if all_rows.patient_id.isna().any() or all_rows.patient_id.duplicated().any():
        raise ValueError("Missing/overlapping patient across studies or partitions")
    hashes = all_rows.filename_lr.map(lambda name:index[name+".dat"])
    if pd.DataFrame({"hash":hashes,"part":all_rows.partition}).groupby("hash").part.nunique().max() != 1:
        raise ValueError("Waveform checksum shared across source partitions")
    dev = ["training","calibration","validation"]
    subset = all_rows[all_rows.partition.isin(dev if stage == "development" else ["reserved"])].copy()
    assignment = {"training":set(range(1,8)), "calibration":{8}, "validation":{9}, "reserved":{10}}
    if not all(row.strat_fold in assignment[row.partition] for row in subset.itertuples()):
        raise ValueError("Wrong official partition")
    subset = subset.merge(meta[["ecg_id","scp_codes","validated_by_human"]],on="ecg_id",validate="one_to_one")
    codes = subset.pop("scp_codes").map(ast.literal_eval).map(set)
    statements = pd.read_csv(root/"scp_statements.csv",index_col=0)
    rhythm = set(statements.index[statements.rhythm.eq(1)])
    if not (subset.validated_by_human & codes.map(lambda x:bool(x & rhythm))).all():
        raise ValueError("Ineligible source rhythm or human validation")
    subset["label"] = codes.map(lambda x:int("AFIB" in x))
    rows, morphology, rr, exclusions, rounded = [], [], [], [], set()
    for row in subset.itertuples(index=False):
        path = root/row.filename_lr
        for suffix in (".hea",".dat"):
            require_digest(root,path.with_suffix(suffix),index)
        try:
            signal = read_ptbxl_16(path)
            temporal,spectral,_ = extract(signal)
            features = rhythm_features(signal)
        except ValueError as error:
            exclusions.append({"record_id":row.ecg_id,"reason":str(error)})
            continue
        rows.append({"record_id":str(row.ecg_id), "partition":row.partition,"label":row.label})
        morphology.append(np.r_[temporal,spectral])
        rr.append(features)
        rounded.add(signal_key(signal))
    return pd.DataFrame(rows), np.stack(morphology), np.stack(rr), exclusions, rounded

def external(root, known_signals):
    index = checked_index(root,EXTERNAL_SHA)
    sample = freeze(index)
    pd.testing.assert_frame_equal(sample,pd.read_csv(HERE/"manifests/external_reserved_500.csv"))
    vocabulary_path = root/"ConditionNames_SNOMED-CT.csv"
    require_digest(root,vocabulary_path,index)
    vocab = pd.read_csv(vocabulary_path).set_index("Acronym Name").Snomed_CT.astype(int)
    if vocab["AFIB"] != AFIB or vocab["AF"] != 164890007 or not OTHER_RHYTHMS.issubset(set(vocab)):
        raise ValueError("Diagnosis code set does not match the release")
    previous_hashes = set()
    for n in [600,400]:
        paths = pd.read_csv(HERE/f"manifests/external_previous_{n}.csv").record_path
        previous_hashes.update(index[name+".mat"] for name in paths)
    morphology, rr, rows, exclusions = [], [], [], []
    seen = set(known_signals)
    for row in sample.itertuples(index=False):
        name = row.record_path
        header, data = root/(name+".hea"), root/(name+".mat")
        for path in (header,data):
            require_digest(root,path,index)
        lines = header.read_text().splitlines()
        try:
            if not lines or lines[0].split()[:4] != [header.stem,"12","500","5000"]:
                raise ValueError("unsupported_header_dimensions")
            codes = next((line[4:] for line in lines if line.startswith("#Dx:")),"")
            codes = set(int(x) for x in codes.split(",") if x.strip())
            if AFIB not in codes and not (OTHER_RHYTHMS & codes):
                raise ValueError("no_mapped_rhythm")
            if index[name+".mat"] in previous_hashes:
                raise ValueError("identical_previous_waveform_bytes")
            signal = read_external(data,header)
            key = signal_key(signal)
            if key in seen:
                raise ValueError("identical_rounded_waveform")
            temporal,spectral,_ = extract(signal)
            features = rhythm_features(signal)
        except (ValueError, KeyError, IndexError) as error:
            exclusions.append({"record_id":name, "reason":str(error)})
            continue
        seen.add(key)
        rows.append({"record_id":name, "partition":"external", "label":int(AFIB in codes)})
        morphology.append(np.r_[temporal,spectral])
        rr.append(features)
    return pd.DataFrame(rows), np.stack(morphology), np.stack(rr), exclusions
