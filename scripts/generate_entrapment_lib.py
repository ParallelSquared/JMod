#!/usr/bin/env python
"""Generate an entrapment spectral library by shuffling peptide sequences.

For each precursor in the input library, the amino acid sequence is randomly
shuffled (keeping the C-terminal residue fixed and preserving modifications on
their new positions). Fragment ion m/z values are recomputed for the shuffled
sequence while intensities are preserved.  A shuffle is redrawn while it is a
target with I read as L; a target with no such shuffle is dropped, and the
count reported.

Output contains BOTH original target precursors (every protein accession,
name and gene suffixed with ``_0``) and shuffled entrapment precursors
(suffixed with ``_1``), paired by PrecursorIdx.  Each accession is labelled,
not only the end of the string, so a protein shared by several strings never
joins a target and an entrapment string in protein inference.

The input is a DIA-NN-format library, TSV or parquet (DIA-NN 2 column names,
e.g. a predicted library).  Its Protein.Ids, when present, are written as
ProteinID, the column JMod infers protein groups from.  The mass tag ``(tag)``
is stripped from the sequences: the output is untagged, and ``--tag`` adds the
tag back at search time, on the shuffled sequence's own tag sites.  The library
is read and written in chunks of precursors, so a full predicted library fits
in memory; a .parquet output path writes parquet.

Usage::

    python scripts/generate_entrapment_lib.py data/filtered_library.tsv -o entrapment.tsv
    python scripts/generate_entrapment_lib.py data/filtered_library.tsv -o entrapment.tsv --seed 42
    python scripts/generate_entrapment_lib.py lib.parquet -o entrapment.parquet --tag PSMtag -j 8
"""

import argparse
import csv
import hashlib
import multiprocessing
import os
import random
import re
import sys

import numpy as np
import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.chem import mass  # noqa: E402  (needs JMod's folder on the path)

# ── Amino acid parsing ────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[A-Z](?:\(.*?\)|\[.*?\])*")


def parse_peptide(seq: str) -> list[str]:
    """Split a modified peptide string into tokens, e.g.
    'PEP(+79.97)TIDE' -> ['P', 'E', 'P(+79.97)', 'T', 'I', 'D', 'E']
    """
    return _TOKEN_RE.findall(seq)


# The mass tag as predicted libraries write it, e.g. (tag)PEPK(tag)R.  It is
# removed before shuffling: JMod's --tag puts it back on the shuffled sequence.
TAG_TOKEN = "(tag)"


def strip_tag(mod_seq: str) -> str:
    """*mod_seq* without the mass tag."""
    return mod_seq.replace(TAG_TOKEN, "")


def label_accessions(value: str, label: int) -> str:
    """Every ;-separated item of *value* (accessions, names, genes) suffixed
    with ``_<label>``, e.g. 'KRAS;NRAS' -> 'KRAS_0;NRAS_0'."""
    if not value:
        return value
    return ";".join(f"{item}_{label}" for item in value.split(";"))


def strip_mods(token: str) -> str:
    """Return bare AA letter from a token like 'C(+57.02)'."""
    return token[0]


def extract_mods(token: str) -> list[str]:
    """Return list of modification strings from a token."""
    return re.findall(r"[\(\[].*?[\)\]]", token)


# ── Modification mass lookup ─────────────────────────────────────────────────

KNOWN_MOD_MASSES = {
    "UniMod:4":  57.02146,   # Carbamidomethyl
    "UniMod:1":  42.01057,   # Acetyl
    "UniMod:35": 15.99491,   # Oxidation
    "UniMod:21": 79.96633,   # Phospho
    "UniMod:7":  0.98402,    # Deamidated
}


def mod_mass(mod_str: str) -> float:
    """Parse a modification string and return its mass."""
    inner = mod_str.strip("()[]")
    if inner.startswith("+") or inner.startswith("-"):
        return float(inner)
    if inner in KNOWN_MOD_MASSES:
        return KNOWN_MOD_MASSES[inner]
    try:
        return mass.calculate_mass(formula=inner)
    except Exception:
        # A wrong mass would silently put every m/z of the entry in the wrong place
        raise ValueError(f"Unknown modification '{inner}': add its mass to KNOWN_MOD_MASSES")


# ── Sequence shuffling ────────────────────────────────────────────────────────

def shuffle_seq(tokens: list[str], rng: random.Random) -> list[str]:
    """Shuffle AA tokens, keeping the last residue (C-term) fixed.
    Modifications stay attached to their amino acid during the shuffle.
    Single shuffle — caller is responsible for retries.
    """
    if len(tokens) <= 2:
        return list(tokens)

    body = list(tokens[:-1])
    rng.shuffle(body)
    return body + [tokens[-1]]


# ── Fragment m/z computation ──────────────────────────────────────────────────

def compute_frag_mz(unmod_seq: list[str], mod_masses: list[float],
                     frag_name: str) -> float:
    """Compute m/z for a single fragment given the (shuffled) sequence."""
    ion_part, charge_str = frag_name.split("_")
    charge = int(charge_str)
    ion_type = ion_part[0]
    rest = ion_part[1:]

    parts = rest.split("-")
    ion_nmr = int(parts[0])
    loss = 0.0
    if len(parts) > 1:
        try:
            loss = mass.calculate_mass(formula=parts[1])
        except Exception:
            loss = 0.0

    if ion_type == "b":
        mz = (mass.fast_mass(unmod_seq[:ion_nmr], ion_type, charge)
              - loss / charge
              + sum(mod_masses[:ion_nmr]) / charge)
    elif ion_type == "y":
        mz = (mass.fast_mass(unmod_seq[-ion_nmr:], ion_type, charge)
              - loss / charge
              + sum(mod_masses[-ion_nmr:]) / charge)
    else:
        raise ValueError(f"Unknown ion type '{ion_type}' in fragment '{frag_name}'")

    return mz


def recompute_mz(entry: dict) -> dict:
    """*entry* with its precursor and fragment m/z computed from its own
    (untagged) sequence: for a target read with the mass tag, whose library
    m/z include it.  --tag adds the tag back at search time."""
    tokens = parse_peptide(entry["mod_seq"])
    unmod_seq = [strip_mods(t) for t in tokens]
    per_residue_mod_mass = [sum(mod_mass(m) for m in extract_mods(t)) for t in tokens]
    z = int(entry["prec_z"])
    entry["prec_mz"] = mass.fast_mass(unmod_seq, charge=z) + sum(per_residue_mod_mass) / z
    entry["frags"] = {frag_key: [compute_frag_mz(unmod_seq, per_residue_mod_mass, frag_key), intensity]
                      for frag_key, (_, intensity) in entry["frags"].items()}
    return entry


# ── Multiprocessing worker ────────────────────────────────────────────────────

_MAX_COLLISION_RETRIES = 50

_worker_existing_mod_seqs = None


# An I outside any modification's brackets: a residue
_RESIDUE_I = re.compile(r"I(?![^()\[\]]*[)\]])")


def il_form(mod_seq: str) -> str:
    """*mod_seq* with isoleucine read as leucine: the same mass and fragments,
    so two sequences that differ only in I and L are one peptide."""
    return _RESIDUE_I.sub("L", mod_seq) if "I" in mod_seq else mod_seq


def _init_worker(existing_mod_seqs):
    """*existing_mod_seqs*: the targets' modified sequences, as il_form."""
    global _worker_existing_mod_seqs
    _worker_existing_mod_seqs = existing_mod_seqs


def _entrapment_worker(args):
    """The entrapment for one target, or None when none of
    _MAX_COLLISION_RETRIES shuffles will do.

    Uses a per-peptide deterministic seed: hash(mod_seq) + user_seed.  A
    shuffle is retried while it is the target with I read as L, or another
    target's modified sequence (il_form).
    """
    entry, user_seed = args
    existing_mod_seqs = _worker_existing_mod_seqs
    mod_seq = entry["mod_seq"]
    tokens = parse_peptide(mod_seq)
    if len(tokens) <= 2 or len(set(strip_mods(t) for t in tokens[:-1])) < 2:
        return None     # no distinct shuffle (AAAAAAR); only the body, before the C-terminus, moves

    own = il_form(mod_seq)

    # Per-peptide deterministic seed (hashlib for cross-run reproducibility)
    base_seed = int(hashlib.md5(mod_seq.encode()).hexdigest(), 16) + user_seed
    for attempt in range(_MAX_COLLISION_RETRIES):
        rng = random.Random(base_seed + attempt)
        shuffled_tokens = shuffle_seq(tokens, rng)
        new_mod_seq = "".join(shuffled_tokens)
        il = il_form(new_mod_seq)
        if il == own or il in existing_mod_seqs:
            continue
        break
    else:
        return None

    unmod_seq = [strip_mods(t) for t in shuffled_tokens]
    per_residue_mod_mass = [
        sum(mod_mass(m) for m in extract_mods(t)) for t in shuffled_tokens
    ]

    # Recompute precursor m/z
    z = int(entry["prec_z"])
    new_prec_mz = mass.fast_mass(unmod_seq, charge=z) + sum(per_residue_mod_mass) / z

    # Recompute fragment m/z for every fragment — no silent drops
    new_frags = {}
    for frag_key, (old_mz, intensity) in entry["frags"].items():
        new_mz = compute_frag_mz(unmod_seq, per_residue_mod_mass, frag_key)
        new_frags[frag_key] = [new_mz, intensity]

    stripped = "".join(unmod_seq)
    return {
        "mod_seq": new_mod_seq,
        "seq": stripped,
        "prec_mz": new_prec_mz,
        "prec_z": entry["prec_z"],
        "iRT": entry["iRT"],
        "protein_group": label_accessions(entry["protein_group"], 1),
        "protein_name": label_accessions(entry["protein_name"], 1),
        "genes": label_accessions(entry["genes"], 1),
        "protein_ids": label_accessions(entry.get("protein_ids", ""), 1),
        "IonMob": entry.get("IonMob", ""),
        "frags": new_frags,
    }


# ── Retention time prediction ─────────────────────────────────────────────────

# Tags this script will predict for.  "LF" is label-free; the rest name a
# mass tag in src/MassTags/ and are resolved to a massTag object so modified
# sequences translate correctly.
_RT_TAGS = ["LF", "mTRAQ", "diethyl", "dimethyl", "PSMtag"]


def _resolve_tag(tag: str):
    """A massTag for *tag*, or None for label-free."""
    if tag == "LF":
        return None
    from src.mass_tags import available_tags

    match = next((t for name, t in available_tags.items() if tag in name), None)
    if match is None:
        raise ValueError(f"No mass tag matching '{tag}' in src/MassTags/")
    return match


def rt_predictor(tag: str = "LF"):
    """The iRT predictor for *tag*: predict(sequences) -> array.  Loaded once,
    then called on each chunk.

    Its predictions are uncalibrated, from the pretrained base model, so they
    come out on its own z-scored scale rather than in any run's RT units.
    That is what an entrapment library wants: a consistent ordering shared by
    targets and entrapments, not an experiment's minutes.

    The sequences given are untagged; a tag's model was trained on tagged
    peptides, so each is predicted as the search will see it, with the tag on
    every site its rules name.
    """
    from jrif import RTPredictor

    # Importing JMod reads its config, which parses sys.argv: this script's
    # arguments are not JMod's
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        from src.rt_predictor import JmodRTPredictor, checkpoint_for_tag
        from src.utils.parse_peptides import parse_peptide, split_nterm

        mass_tag = _resolve_tag(tag)
    finally:
        sys.argv = argv
    ckpt, name = checkpoint_for_tag(mass_tag)
    print(f"  RT model: {name}")

    handle = JmodRTPredictor(RTPredictor.from_checkpoint(ckpt), tag=mass_tag)
    if mass_tag is None:
        return handle.predict_seqs

    token = f"({mass_tag.name}-{mass_tag.channel_names[0]})"

    def tagged(mod_seq):
        nterm, body = split_nterm(mod_seq)
        residues = "".join(r + token if r[0] in mass_tag.rules else r for r in parse_peptide(body))
        return nterm + (token if "n" in mass_tag.rules else "") + residues

    return lambda seqs: handle.predict_seqs([tagged(s) for s in seqs])


# ── Library I/O ──────────────────────────────────────────────────────────────

def _frag_key(frag_type, frag_nmr, frag_z, loss_type) -> str:
    key = f"{frag_type}{frag_nmr}"
    if loss_type and loss_type != "noloss":
        key += f"-{loss_type}"
    return key + f"_{frag_z}"


def load_tsv_library(path: str) -> list[dict]:
    """Load a DIA-NN format TSV library.

    Returns a list of precursor dicts (one per unique precursor row-group),
    preserving input order and allowing duplicates.  Sequences lose the mass
    tag (strip_tag).
    """
    # Use an ordered dict to group fragments by precursor while preserving
    # insertion order, then convert to list at the end.
    from collections import OrderedDict
    seen = OrderedDict()  # key -> index into entries list
    entries = []

    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if "ModifiedPeptide" in row:
                mod_seq = row["ModifiedPeptide"].strip("_")
            elif "ModifiedSequence" in row:
                mod_seq = row["ModifiedSequence"].strip("_")
            else:
                raise ValueError("No ModifiedPeptide or ModifiedSequence column found")
            tagged = TAG_TOKEN in mod_seq
            mod_seq = strip_tag(mod_seq)

            z = int(float(row["PrecursorCharge"]))
            frag_key = _frag_key(row.get("FragmentType", "y"), row.get("FragmentSeriesNumber", "1"),
                                 row.get("FragmentCharge", "1"), row.get("FragmentLossType", "noloss"))
            frag_mz = float(row.get("ProductMz") or row["FragmentMz"])
            frag_int = float(row.get("LibraryIntensity") or row["RelativeIntensity"])

            # A new precursor starts when (mod_seq, z) differs; within one
            # precursor, different frag_keys are just more fragments
            prec_key = (mod_seq, z)
            if prec_key in seen:
                idx = seen[prec_key]
                entries[idx]["frags"][frag_key] = [frag_mz, frag_int]
            else:
                entry = {
                    "mod_seq": mod_seq,
                    "seq": row.get("StrippedPeptide") or row.get("PeptideSequence", ""),
                    "prec_mz": float(row["PrecursorMz"]),
                    "prec_z": z,
                    "iRT": float(row.get("Tr_recalibrated") or row.get("RT") or row.get("iRT") or 0),
                    "protein_group": row.get("ProteinGroup", ""),
                    "protein_name": row.get("ProteinName", ""),
                    "genes": row.get("Genes", ""),
                    "protein_ids": (row.get("ProteinID") or row.get("UniprotID")
                                    or row.get("Protein.Ids") or ""),
                    "IonMob": row.get("IonMobility", ""),
                    "tagged": tagged,
                    "frags": {frag_key: [frag_mz, frag_int]},
                }
                seen[prec_key] = len(entries)
                entries.append(entry)

    return entries


# DIA-NN 2 parquet columns read, by the entry field they fill
_PARQUET_COLUMNS = [
    "Modified.Sequence", "Stripped.Sequence", "Precursor.Charge", "Precursor.Mz", "RT", "IM",
    "Protein.Ids", "Protein.Group", "Protein.Names", "Genes", "Decoy",
    "Product.Mz", "Relative.Intensity", "Fragment.Type", "Fragment.Charge",
    "Fragment.Series.Number", "Fragment.Loss.Type",
]


def parquet_target_keys(path: str) -> set:
    """Every target precursor's (untagged modified sequence, charge) in a
    parquet library, read without its fragments."""
    import polars as pl

    lib = pl.scan_parquet(path)
    if "Decoy" in lib.collect_schema().names():
        lib = lib.filter(pl.col("Decoy") == 0)
    keys = (lib.select(pl.col("Modified.Sequence").str.replace_all(TAG_TOKEN, "", literal=True),
                       pl.col("Precursor.Charge").cast(pl.Int64))
            .unique().collect())
    return set(keys.iter_rows())


def iter_parquet_library(path: str, chunk_size: int):
    """A DIA-NN 2 parquet library's target precursors, in chunks of
    *chunk_size* entries (load_tsv_library's dicts).  A precursor's fragment
    rows must be consecutive, as DIA-NN writes them."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    columns = [c for c in _PARQUET_COLUMNS if c in pf.schema_arrow.names]
    entries, current, key = [], None, None
    for batch in pf.iter_batches(batch_size=500_000, columns=columns):
        d = batch.to_pydict()
        decoy = d.get("Decoy")
        for i in range(batch.num_rows):
            if decoy is not None and decoy[i]:
                continue
            k = (d["Modified.Sequence"][i], int(d["Precursor.Charge"][i]))
            if k != key:
                if current is not None:
                    entries.append(current)
                    if len(entries) >= chunk_size:
                        yield entries
                        entries = []
                key = k
                current = {
                    "mod_seq": strip_tag(k[0]),
                    "seq": d["Stripped.Sequence"][i] if "Stripped.Sequence" in d else "",
                    "prec_mz": float(d["Precursor.Mz"][i]),
                    "prec_z": k[1],
                    "iRT": float(d["RT"][i]),
                    "protein_group": d["Protein.Group"][i] or "",
                    "protein_name": (d["Protein.Names"][i] or "") if "Protein.Names" in d else "",
                    "genes": (d["Genes"][i] or "") if "Genes" in d else "",
                    "protein_ids": (d["Protein.Ids"][i] or "") if "Protein.Ids" in d else "",
                    "IonMob": d["IM"][i] if "IM" in d else "",
                    "tagged": TAG_TOKEN in k[0],
                    "frags": {},
                }
            frag_key = _frag_key(d["Fragment.Type"][i], d["Fragment.Series.Number"][i],
                                 d["Fragment.Charge"][i], d["Fragment.Loss.Type"][i])
            current["frags"][frag_key] = [float(d["Product.Mz"][i]), float(d["Relative.Intensity"][i])]
    if current is not None:
        entries.append(current)
    if entries:
        yield entries


DIANN_NAMES = [
    "PrecursorMz", "ModifiedPeptide", "PrecursorCharge",
    "Tr_recalibrated", "PeptideSequence", "IonMobility",
    "ProductMz", "LibraryIntensity", "ProteinGroup",
    "ProteinName", "Genes", "FragmentType", "FragmentCharge",
    "FragmentSeriesNumber", "FragmentLossType",
    "EntrapmentGroupId", "PrecursorIdx",
]

JMOD_TO_DIANN = {
    "prec_mz": "PrecursorMz",
    "mod_seq": "ModifiedPeptide",
    "prec_z": "PrecursorCharge",
    "iRT": "Tr_recalibrated",
    "seq": "PeptideSequence",
    "IonMob": "IonMobility",
    "protein_group": "ProteinGroup",
    "protein_name": "ProteinName",
    "genes": "Genes",
    "protein_ids": "ProteinID",
    "entrapment_group_id": "EntrapmentGroupId",
    "precursor_idx": "PrecursorIdx",
}

# Parquet column types; everything else is a string
_FLOAT_COLUMNS = {"PrecursorMz", "Tr_recalibrated", "IonMobility", "ProductMz", "LibraryIntensity"}
_INT_COLUMNS = {"PrecursorCharge", "FragmentCharge", "FragmentSeriesNumber", "EntrapmentGroupId", "PrecursorIdx"}


def _entry_to_rows(entry: dict, columns: list[str]) -> list[list]:
    """Convert a single library entry to a list of rows of *columns*."""
    precursor = {JMOD_TO_DIANN[k]: entry[k] for k in JMOD_TO_DIANN if k in entry}
    precursor["PrecursorCharge"] = int(entry["prec_z"])

    rows = []
    for frag_key, (mz, intensity) in entry["frags"].items():
        ion_part, frag_z = frag_key.split("_")
        parts = ion_part[1:].split("-")
        frag_type = ion_part[0]
        frag_nmr = int(parts[0])
        loss = parts[1] if len(parts) > 1 else "noloss"

        row_dict = dict(precursor)
        row_dict["ProductMz"] = mz
        row_dict["LibraryIntensity"] = intensity
        row_dict["FragmentType"] = frag_type
        row_dict["FragmentCharge"] = int(frag_z)
        row_dict["FragmentSeriesNumber"] = frag_nmr
        row_dict["FragmentLossType"] = loss

        rows.append([row_dict.get(col, "") for col in columns])
    return rows


class LibraryWriter:
    """Writes entries to a DIA-NN-format library, chunk by chunk: parquet when
    *path* ends in .parquet, else TSV."""

    def __init__(self, path: str, columns: list[str]):
        self.columns = columns
        self.parquet = path.endswith(".parquet")
        if self.parquet:
            import pyarrow as pa
            import pyarrow.parquet as pq

            self.schema = pa.schema([(c, pa.float64() if c in _FLOAT_COLUMNS
                                      else pa.int64() if c in _INT_COLUMNS else pa.string())
                                     for c in columns])
            self.writer = pq.ParquetWriter(path, self.schema)
        else:
            self.file = open(path, "w", newline="")
            self.writer = csv.writer(self.file, delimiter="\t", quotechar="|", quoting=csv.QUOTE_MINIMAL)
            self.writer.writerow(columns)

    def write(self, entries: list[dict]):
        rows = [row for entry in entries for row in _entry_to_rows(entry, self.columns)]
        if not self.parquet:
            self.writer.writerows(rows)
            return
        import pyarrow as pa

        def cell(column, value):
            if column in _FLOAT_COLUMNS or column in _INT_COLUMNS:
                return None if value in ("", None) else value
            return "" if value is None else str(value)

        data = {c: [cell(c, row[j]) for row in rows] for j, c in enumerate(self.columns)}
        self.writer.write_table(pa.Table.from_pydict(data, schema=self.schema))

    def close(self):
        if self.parquet:
            self.writer.close()
        else:
            self.file.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def _resolve_collision(target: dict, seed: int, seen: set):
    """An entrapment for *target* whose (sequence as il_form, charge) is not
    in *seen*, from further seeds, or None."""
    for seed_offset in range(_MAX_COLLISION_RETRIES, _MAX_COLLISION_RETRIES * 2):
        result = _entrapment_worker((target, seed + seed_offset))
        if result is not None and (il_form(result["mod_seq"]), int(result["prec_z"])) not in seen:
            return result
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Generate entrapment spectral library by shuffling peptide sequences"
    )
    parser.add_argument("input", help="Input spectral library (DIA-NN TSV, or DIA-NN 2 parquet)")
    parser.add_argument("-o", "--output", required=True, help="Output path (.parquet writes parquet, else TSV)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("-j", "--jobs", type=int, default=None,
                        help="Number of worker threads (default: all CPUs)")
    parser.add_argument("--tag", choices=_RT_TAGS, default="LF",
                        help="RT model tag (default: LF)")
    parser.add_argument("--keep-rt", action="store_true",
                        help="Keep original iRT values instead of predicting new ones")
    parser.add_argument("--chunk-size", type=int, default=200_000,
                        help="Precursors read, shuffled and written at a time (default: 200000)")
    args = parser.parse_args()

    print(f"Loading library: {args.input}")
    if args.input.endswith(".parquet"):
        import pyarrow.parquet as pq

        target_keys = parquet_target_keys(args.input)
        n_targets = len(target_keys)
        seen = {(il_form(m), z) for m, z in target_keys}
        del target_keys
        chunks = iter_parquet_library(args.input, args.chunk_size)
        has_protein_ids = "Protein.Ids" in pq.ParquetFile(args.input).schema_arrow.names
    else:
        library = load_tsv_library(args.input)
        n_targets = len(library)
        seen = {(il_form(e["mod_seq"]), int(e["prec_z"])) for e in library}
        chunks = (library[i:i + args.chunk_size] for i in range(0, len(library), args.chunk_size))
        has_protein_ids = any(e["protein_ids"] for e in library)
    print(f"  {n_targets} target precursors")
    columns = DIANN_NAMES + (["ProteinID"] if has_protein_ids else [])

    # Shuffles must not land on a target's modified sequence (any charge), nor
    # on another precursor's (sequence, charge): *seen* grows as entrapments
    # are made.  Both with I read as L (il_form)
    _init_worker(frozenset(mod_seq for mod_seq, _ in seen))
    predict = None if args.keep_rt else rt_predictor(args.tag)
    if args.keep_rt:
        print("Keeping original iRT values")

    from multiprocessing.pool import ThreadPool

    n_workers = args.jobs or multiprocessing.cpu_count()
    writer = LibraryWriter(args.output, columns)
    n_pairs = n_dropped = n_no_shuffle = n_resolved = n_target_frags = n_entrap_frags = 0
    print(f"Generating entrapment library (seed={args.seed}, jobs={n_workers}) -> {args.output}")
    with ThreadPool(n_workers) as pool, tqdm.tqdm(total=n_targets, desc="Generating entrapments") as bar:
        for chunk in chunks:
            tagged = [entry for entry in chunk if entry.pop("tagged", False)]
            if tagged:
                pool.map(recompute_mz, tagged, chunksize=256)
            entrapment = pool.map(_entrapment_worker, [(entry, args.seed) for entry in chunk], chunksize=256)
            pairs = []
            for target, entrap in zip(chunk, entrapment):
                if entrap is None:
                    n_no_shuffle += 1   # dropped with its target, so the pairs stay aligned
                    continue
                key = (il_form(entrap["mod_seq"]), int(entrap["prec_z"]))
                if key in seen:
                    entrap = _resolve_collision(target, args.seed, seen)
                    if entrap is None:
                        n_dropped += 1   # and its target, so the pairs stay aligned
                        continue
                    n_resolved += 1
                    key = (il_form(entrap["mod_seq"]), int(entrap["prec_z"]))
                seen.add(key)
                pairs.append((target, entrap))

            if predict is not None:
                seqs = list({t["mod_seq"] for t, _ in pairs} | {e["mod_seq"] for _, e in pairs})
                seq_to_irt = dict(zip(seqs, predict(seqs)))
                for target, entrap in pairs:
                    target["iRT"] = float(seq_to_irt[target["mod_seq"]])
                    entrap["iRT"] = float(seq_to_irt[entrap["mod_seq"]])

            for target, entrap in pairs:
                for field in ("protein_group", "protein_name", "genes", "protein_ids"):
                    target[field] = label_accessions(target.get(field, ""), 0)
                target["entrapment_group_id"], entrap["entrapment_group_id"] = 0, 1
                target["precursor_idx"] = entrap["precursor_idx"] = n_pairs
                n_pairs += 1
                n_target_frags += len(target["frags"])
                n_entrap_frags += len(entrap["frags"])
            writer.write([t for t, _ in pairs] + [e for _, e in pairs])
            bar.update(len(chunk))
    writer.close()

    if n_resolved:
        print(f"  {n_resolved} entrapment collisions resolved with further seeds")
    if n_dropped:
        print(f"  {n_dropped} entrapments dropped due to unresolvable collisions, with their targets")
    if n_no_shuffle:
        print(f"  {n_no_shuffle} targets dropped: none of {_MAX_COLLISION_RETRIES} shuffles was new "
              f"with I read as L")
    print(f"  {n_pairs} target + {n_pairs} entrapment precursors")
    print(f"  {n_target_frags} target + {n_entrap_frags} entrapment fragments")
    print("Done.")


if __name__ == "__main__":
    main()
