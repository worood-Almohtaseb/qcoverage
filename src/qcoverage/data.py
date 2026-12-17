"""Data loading and the data contract.

Every input passes through explicit checks before any analysis runs. A violated
check raises ContractError with a message that says what is wrong and where,
so bad data stops the pipeline instead of silently producing wrong numbers.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LABELS = {"related": 1, "unrelated": 0}
STAGE1_LABELS = {"yes": 1, "no": 0}


class ContractError(ValueError):
    """Raised when an input file violates the data contract."""


@dataclass
class Config:
    raw: dict
    root: Path

    @property
    def data_dir(self) -> Path:
        return (self.root / self.raw["data_dir"]).resolve()

    @property
    def output_dir(self) -> Path:
        return (self.root / self.raw["output_dir"]).resolve()

    @property
    def items(self) -> list[int]:
        return list(self.raw["items"])

    @property
    def configs(self) -> dict[str, int]:
        return dict(self.raw["configs"])

    def prediction_path(self, item: int, shots: int) -> Path:
        return find_file(self.data_dir, self.raw["prediction_pattern"].format(item=item, shots=shots))

    def human_path(self, item: int) -> Path:
        return find_file(self.data_dir, self.raw["human_pattern"].format(item=item))

    def __getitem__(self, key: str):
        return self.raw[key]


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw, root=path.parent)


def item_name(item: int) -> str:
    return f"Q{item}"


TABLE_SUFFIXES = (".csv", ".xlsx")


def find_file(root: Path, pattern: str) -> Path:
    """Find exactly one file matching `pattern` anywhere under `root`.

    Subfolders are searched, macOS metadata is ignored, and both .csv and .xlsx are
    accepted. A pattern without extension matches either. Zero matches returns the
    expected path (so require_file reports it); several matches is a contract error.
    """
    stem_pattern = pattern
    for suf in TABLE_SUFFIXES:
        stem_pattern = stem_pattern.removesuffix(suf)
    hits = sorted(
        f for f in root.rglob(stem_pattern + ".*")
        if f.suffix.lower() in TABLE_SUFFIXES and "__MACOSX" not in f.parts
        and not f.name.startswith("._")
    )
    if len(hits) > 1:
        raise ContractError(f"several files match {pattern!r}: {[str(h.relative_to(root)) for h in hits]}")
    return hits[0] if hits else root / pattern


def read_table(path: Path) -> pd.DataFrame:
    """Read .csv or .xlsx; drop fully empty rows and unnamed spreadsheet columns."""
    df = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    df = df.dropna(how="all")
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_file(path: Path) -> Path:
    if not path.exists():
        raise ContractError(f"Missing input file: {path.name} (looked in {path.parent})")
    return path


def require_columns(df: pd.DataFrame, cols: list[str], source: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ContractError(f"{source}: missing columns {missing}; found {list(df.columns)}")


def to_binary(values: pd.Series, mapping: dict[str, int], source: str) -> np.ndarray:
    """Normalise text labels (case, whitespace) and map them to 0/1.

    Any value outside the allowed set is a contract violation, reported with counts.
    """
    norm = values.astype(str).str.strip().str.lower()
    bad = norm[~norm.isin(mapping)]
    if len(bad):
        raise ContractError(
            f"{source}: {len(bad)} labels outside {sorted(mapping)}: "
            f"{bad.value_counts().head(5).to_dict()}"
        )
    return norm.map(mapping).to_numpy(dtype=np.int8)


def dedup_keep_longest(df: pd.DataFrame, log: list[str], source: str) -> pd.DataFrame:
    """Keep one row per Post_ID: the one with the longest Post_Content."""
    dup_ids = df.loc[df["Post_ID"].duplicated(keep=False), "Post_ID"].unique()
    if len(dup_ids) == 0:
        return df
    length = df["Post_Content"].fillna("").astype(str).str.len()
    out = (
        df.assign(_len=length)
        .sort_values(["Post_ID", "_len"], ascending=[True, False], kind="stable")
        .drop_duplicates("Post_ID", keep="first")
        .drop(columns="_len")
        .sort_index()
    )
    log.append(f"{source}: duplicate Post_IDs {sorted(dup_ids)} -> kept longest version")
    return out


@dataclass
class Dataset:
    """Everything the analyses need, after validation."""

    meta: pd.DataFrame                    # index Post_ID: User_ID, created_at
    matrices: dict[str, pd.DataFrame]     # config -> A (posts x items), 0/1, index Post_ID
    matrices_original: dict[str, pd.DataFrame]  # same, with the original answer parsing
    human: pd.DataFrame | None            # index Post_ID, columns Q1.. (0/1), may be partial
    stage1_all: pd.DataFrame
    hashes: dict[str, str] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    @property
    def item_names(self) -> list[str]:
        return list(next(iter(self.matrices.values())).columns)


def load_stage1(cfg: Config, log: list[str], hashes: dict[str, str]):
    p_all = require_file(find_file(cfg.data_dir, cfg["stage1_all"]))
    p_pers = require_file(find_file(cfg.data_dir, cfg["stage1_personal"]))
    hashes[p_all.name], hashes[p_pers.name] = sha256(p_all), sha256(p_pers)

    s_all = read_table(p_all)
    require_columns(s_all, ["Post_ID", "User_ID", "Personal_Experience_Label"], p_all.name)
    s_all["stage1"] = to_binary(s_all["Personal_Experience_Label"], STAGE1_LABELS, p_all.name)

    pers = read_table(p_pers)
    require_columns(pers, ["Post_ID", "User_ID", "Date", "Time", "Post_Content"], p_pers.name)
    n_raw = len(pers)
    pers = dedup_keep_longest(pers, log, p_pers.name)
    created = pd.to_datetime(
        pers["Date"].astype(str) + " " + pers["Time"].astype(str), format="mixed", errors="coerce"
    )
    if created.isna().any():
        bad = pers.loc[created.isna(), "Post_ID"].tolist()[:5]
        raise ContractError(f"{p_pers.name}: unparseable Date/Time for posts {bad}")
    meta = pd.DataFrame(
        {"User_ID": pers["User_ID"].astype(str).values, "created_at": created.values},
        index=pd.Index(pers["Post_ID"].astype(str), name="Post_ID"),
    )
    return s_all, meta, n_raw


EXPLICIT_ANSWER = r"answer\s*:?\s*(?:1\s*[.)]\s*)?(unrelated|related)\b"


def load_prediction_file(path: Path, log: list[str], unclear_policy: str = "fail",
                         ) -> tuple[pd.Series, pd.Series]:
    """LLM labels -> 0/1. Returns (labels used in the analysis, labels as originally parsed).

    `unclear_policy` decides what an 'unclear' answer becomes:
      'reparse'   read the explicit answer ("Answer: 1. related") from the stored model
                  output; answers with no identifiable label become unrelated
      'unrelated' every 'unclear' becomes unrelated (the original parsing)
      'fail'      stop the pipeline
    The second series always uses the original parsing; the audit uses it to check
    that the input files are the ones behind the original Table 3.
    """
    df = read_table(path)
    require_columns(df, ["Post_ID", "User_ID", "Post_Content", "Related_Question_Label"], path.name)
    df = dedup_keep_longest(df, log, path.name)
    idx = pd.Index(df["Post_ID"].astype(str), name="Post_ID")
    labels = df["Related_Question_Label"].astype(str).str.strip().str.lower()
    unclear = labels == "unclear"
    original = labels.where(~unclear, "unrelated")
    if unclear.any() and unclear_policy == "fail":
        to_binary(labels, LABELS, path.name)          # raises with counts
    if unclear.any() and unclear_policy == "reparse":
        require_columns(df, ["Explanation"], path.name)
        found = (df.loc[unclear, "Explanation"].astype(str)
                 .str.extract(EXPLICIT_ANSWER, flags=re.IGNORECASE)[0].str.lower())
        labels = labels.copy()
        labels.loc[unclear] = found.fillna("unrelated")
        log.append(f"{path.name}: {int(unclear.sum())} 'unclear' answers -> "
                   f"{int((found == 'related').sum())} related, "
                   f"{int((found == 'unrelated').sum())} unrelated (explicit answer), "
                   f"{int(found.isna().sum())} unrelated (no answer)")
    elif unclear.any():
        labels = original
        log.append(f"{path.name}: {int(unclear.sum())} 'unclear' answers recoded as unrelated")
    y = pd.Series(to_binary(labels, LABELS, path.name), index=idx)
    y0 = pd.Series(to_binary(original, LABELS, path.name), index=idx)
    return y, y0


def load_human_file(path: Path, log: list[str]) -> pd.Series:
    df = read_table(path)
    require_columns(df, ["Post_ID", "True_Label"], path.name)
    if "Post_Content" in df.columns:
        df = dedup_keep_longest(df, log, path.name)
    elif df["Post_ID"].duplicated().any():
        raise ContractError(f"{path.name}: duplicate Post_IDs and no Post_Content to resolve them")
    y = to_binary(df["True_Label"], LABELS, path.name)
    return pd.Series(y, index=pd.Index(df["Post_ID"].astype(str), name="Post_ID"))


def load_dataset(cfg: Config, items: list[int] | None = None) -> Dataset:
    """Load and validate all inputs. `items` restricts to a subset (for partial runs)."""
    items = items or cfg.items
    log: list[str] = []
    hashes: dict[str, str] = {}
    s_all, meta, _ = load_stage1(cfg, log, hashes)
    post_ids = meta.index

    matrices: dict[str, pd.DataFrame] = {}
    originals: dict[str, pd.DataFrame] = {}
    for conf, shots in cfg.configs.items():
        cols, cols0 = {}, {}
        for it in items:
            path = require_file(cfg.prediction_path(it, shots))
            hashes[path.name] = sha256(path)
            s, s0 = load_prediction_file(path, log, cfg.raw.get("unclear_policy", "fail"))
            if set(s.index) != set(post_ids):
                extra = sorted(set(s.index) - set(post_ids))[:5]
                missing = sorted(set(post_ids) - set(s.index))[:5]
                raise ContractError(
                    f"{path.name}: post set differs from Stage 1 output "
                    f"(extra {extra}, missing {missing})"
                )
            cols[item_name(it)] = s.reindex(post_ids)
            cols0[item_name(it)] = s0.reindex(post_ids)
        matrices[conf] = pd.DataFrame(cols).astype(np.int8)
        originals[conf] = pd.DataFrame(cols0).astype(np.int8)

    human_cols = {}
    for it in items:
        path = cfg.human_path(it)
        if not path.exists():
            log.append(f"human labels for {item_name(it)} not found ({path.name}); skipped")
            continue
        hashes[path.name] = sha256(path)
        s = load_human_file(path, log)
        unknown = sorted(set(s.index) - set(post_ids))
        if unknown:
            raise ContractError(f"{path.name}: {len(unknown)} posts not in Stage 1 output")
        human_cols[item_name(it)] = s
    human = pd.DataFrame(human_cols) if human_cols else None

    return Dataset(meta=meta, matrices=matrices, matrices_original=originals, human=human,
                   stage1_all=s_all,
                   hashes=hashes, log=log)
