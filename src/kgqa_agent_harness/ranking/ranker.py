from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Iterable

import numpy as np
import pyarrow.parquet as pq

from ..policy.models import AgentStateSignature, JointActionCandidate
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, feature_schema
from .models import ActionFeatureVector, RankerTrainingOptions, RankingCandidate


_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def _lightgbm() -> Any:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError(
            "LightGBM is required for train-action-ranker; install the ranking extra: "
            "pip install -e '.[ranking]'"
        ) from exc
    return lgb


def _stable_fold(value: str, folds: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % max(1, folds)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class _GroupRange:
    group_id: str
    start: int
    stop: int
    parent_id: str
    dataset: str


@dataclass(frozen=True)
class RankedActionPrediction:
    candidate: JointActionCandidate | RankingCandidate
    total_score: float
    global_score: float
    residual_score: float


def _load_groups(path: Path) -> dict[str, dict[str, Any]]:
    table = pq.read_table(path)
    return {
        str(row["group_id"]): row
        for row in table.to_pylist()
    }


def _group_ranges(group_ids: list[str], metadata: dict[str, dict[str, Any]]) -> list[_GroupRange]:
    result: list[_GroupRange] = []
    start = 0
    while start < len(group_ids):
        group_id = group_ids[start]
        stop = start + 1
        while stop < len(group_ids) and group_ids[stop] == group_id:
            stop += 1
        row = metadata[group_id]
        result.append(
            _GroupRange(
                group_id=group_id,
                start=start,
                stop=stop,
                parent_id=str(row["parent_sample_id"]),
                dataset=str(row["dataset"]),
            )
        )
        start = stop
    return result


def _encode_table(
    table: Any,
    vocabularies: dict[str, list[str]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, list[str]]]:
    numeric_columns = [f"n_{name}" for name in NUMERIC_FEATURES]
    categorical_columns = [f"c_{name}" for name in CATEGORICAL_FEATURES]
    matrix = np.empty((table.num_rows, len(numeric_columns) + len(categorical_columns)), dtype=np.float32)
    for index, column in enumerate(numeric_columns):
        matrix[:, index] = np.asarray(table[column].combine_chunks().to_numpy(zero_copy_only=False), dtype=np.float32)
    encoded_vocabularies: dict[str, list[str]] = {
        key: list(values) for key, values in (vocabularies or {}).items()
    }
    for offset, column in enumerate(categorical_columns, len(numeric_columns)):
        values = [str(value or "") for value in table[column].combine_chunks().to_pylist()]
        name = column[2:]
        vocabulary = encoded_vocabularies.get(name)
        if vocabulary is None:
            vocabulary = sorted(set(values))
            encoded_vocabularies[name] = vocabulary
        mapping = {value: index + 1 for index, value in enumerate(vocabulary)}
        matrix[:, offset] = np.fromiter(
            (mapping.get(value, 0) for value in values),
            dtype=np.float32,
            count=len(values),
        )
    labels = np.asarray(table["label"].combine_chunks().to_numpy(zero_copy_only=False), dtype=np.int8)
    group_ids = [str(value) for value in table["group_id"].combine_chunks().to_pylist()]
    return matrix, labels, group_ids, encoded_vocabularies


def _subset(
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: list[_GroupRange],
    selected: Iterable[int],
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    group_indices = list(selected)
    row_indices = np.concatenate(
        [np.arange(groups[index].start, groups[index].stop) for index in group_indices]
    ) if group_indices else np.empty(0, dtype=np.int64)
    sizes = [groups[index].stop - groups[index].start for index in group_indices]
    return matrix[row_indices], labels[row_indices], sizes, row_indices.tolist()


def _rank_metrics(scores: np.ndarray, labels: np.ndarray, sizes: list[int], k: int = 5) -> tuple[float, float]:
    offset = 0
    hits = 0.0
    ndcg = 0.0
    for size in sizes:
        local_scores = scores[offset : offset + size]
        local_labels = labels[offset : offset + size]
        order = np.argsort(-local_scores, kind="stable")
        ranked = local_labels[order]
        hits += float(np.any(ranked[:k] > 0))
        gains = ranked[:10].astype(np.float64)
        discounts = 1.0 / np.log2(np.arange(2, 2 + len(gains)))
        dcg = float(np.sum(gains * discounts))
        ideal = np.sort(local_labels)[::-1][:10].astype(np.float64)
        idcg = float(np.sum(ideal * discounts[: len(ideal)]))
        ndcg += dcg / idcg if idcg else 0.0
        offset += size
    count = len(sizes)
    return (hits / count if count else 0.0, ndcg / count if count else 0.0)


def _params(seed: int, threads: int, estimators: int = 2000) -> dict[str, Any]:
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [1, 5, 10],
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_estimators": estimators,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "random_state": seed,
        "n_jobs": threads,
        "verbosity": -1,
    }


def _fit_ranker(
    lgb: Any,
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: list[_GroupRange],
    train_indices: list[int],
    valid_indices: list[int],
    *,
    seed: int,
    threads: int,
    init_scores: np.ndarray | None = None,
    row_weights: np.ndarray | None = None,
    estimators: int = 2000,
) -> Any:
    train_x, train_y, train_sizes, train_rows = _subset(matrix, labels, groups, train_indices)
    model = lgb.LGBMRanker(**_params(seed, threads, estimators))
    kwargs: dict[str, Any] = {
        "group": train_sizes,
        "categorical_feature": list(
            range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
        ),
    }
    if init_scores is not None:
        kwargs["init_score"] = init_scores[np.asarray(train_rows, dtype=np.int64)]
    if row_weights is not None:
        kwargs["sample_weight"] = row_weights[np.asarray(train_rows, dtype=np.int64)]
    if valid_indices:
        valid_x, valid_y, valid_sizes, valid_rows = _subset(matrix, labels, groups, valid_indices)
        kwargs.update(
            {
                "eval_set": [(valid_x, valid_y)],
                "eval_group": [valid_sizes],
                "callbacks": [lgb.early_stopping(100, verbose=False)],
            }
        )
        if init_scores is not None:
            kwargs["eval_init_score"] = [
                init_scores[np.asarray(valid_rows, dtype=np.int64)]
            ]
    model.fit(train_x, train_y, **kwargs)
    return model


def train_action_ranker(options: RankerTrainingOptions) -> dict[str, Any]:
    lgb = _lightgbm()
    data_dir = Path(options.ranking_data).expanduser().resolve()
    output_dir = Path(options.output_dir).expanduser().resolve()
    validation_data_dir = (
        Path(options.validation_ranking_data).expanduser().resolve()
        if options.validation_ranking_data
        else data_dir
    )
    candidates_path = data_dir / "candidates_train.parquet"
    validation_path = validation_data_dir / "candidates_validation.parquet"
    groups_path = data_dir / "groups.parquet"
    validation_groups_path = validation_data_dir / "groups.parquet"
    schema_path = data_dir / "feature_schema.json"
    for source_path in (candidates_path, groups_path):
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
    if options.validation_ranking_data:
        for source_path in (validation_path, validation_groups_path):
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    partial = output_dir.with_name(output_dir.name + ".partial")
    if partial.exists():
        raise FileExistsError(partial)
    partial.mkdir(parents=True)

    table = pq.read_table(candidates_path)
    group_metadata = _load_groups(groups_path)
    if validation_groups_path != groups_path and validation_groups_path.is_file():
        group_metadata.update(_load_groups(validation_groups_path))
    matrix, labels, group_ids, vocabularies = _encode_table(table)
    groups = _group_ranges(group_ids, group_metadata)
    if not groups or not np.any(labels > 0):
        raise ValueError("ranking data has no eligible positive groups")
    dataset_group_counts = Counter(group.dataset for group in groups)
    row_weights = np.zeros(len(labels), dtype=np.float64)
    for group in groups:
        group_size = group.stop - group.start
        weight = 1.0 / (dataset_group_counts[group.dataset] * group_size)
        row_weights[group.start : group.stop] = weight
    row_weights *= len(groups) / max(float(np.sum(row_weights)), 1e-12)
    folds = max(2, options.oof_folds)
    fold_by_group = [
        _stable_fold(group.parent_id, folds, options.seed) for group in groups
    ]
    oof = np.zeros(len(labels), dtype=np.float64)
    best_iterations: list[int] = []
    all_indices = list(range(len(groups)))
    for fold in range(folds):
        valid_indices = [index for index, value in enumerate(fold_by_group) if value == fold]
        train_indices = [index for index, value in enumerate(fold_by_group) if value != fold]
        model = _fit_ranker(
            lgb,
            matrix,
            labels,
            groups,
            train_indices,
            valid_indices,
            seed=options.seed + fold,
            threads=options.num_threads,
            row_weights=row_weights,
        )
        valid_x, _, _, valid_rows = _subset(matrix, labels, groups, valid_indices)
        oof[np.asarray(valid_rows, dtype=np.int64)] = model.predict(
            valid_x, raw_score=True, num_iteration=model.best_iteration_
        )
        best_iterations.append(int(model.best_iteration_ or 2000))
    final_iterations = max(1, int(statistics.median(best_iterations)))
    global_model = _fit_ranker(
        lgb,
        matrix,
        labels,
        groups,
        all_indices,
        [],
        seed=options.seed,
        threads=options.num_threads,
        row_weights=row_weights,
        estimators=final_iterations,
    )
    global_model.booster_.save_model(str(partial / "global.txt"))

    validation_matrix = np.empty((0, matrix.shape[1]), dtype=np.float32)
    validation_labels = np.empty(0, dtype=np.int8)
    validation_groups: list[_GroupRange] = []
    global_validation_scores = np.empty(0, dtype=np.float64)
    if validation_path.is_file():
        validation_table = pq.read_table(validation_path)
        if validation_table.num_rows:
            (
                validation_matrix,
                validation_labels,
                validation_group_ids,
                _,
            ) = _encode_table(validation_table, vocabularies)
            validation_groups = _group_ranges(
                validation_group_ids, group_metadata
            )
            global_validation_scores = np.asarray(
                global_model.predict(validation_matrix, raw_score=True),
                dtype=np.float64,
            )

    domain_reports: dict[str, Any] = {}
    for dataset in (
        sorted({group.dataset for group in groups})
        if options.scope == "global-and-domain"
        else []
    ):
        domain_indices = [index for index, group in enumerate(groups) if group.dataset == dataset]
        official_validation_indices = [
            index
            for index, group in enumerate(validation_groups)
            if group.dataset == dataset
        ]
        if official_validation_indices:
            validation_protocol = "official_dev"
            training_indices = domain_indices
            validation_indices = [
                len(groups) + index for index in official_validation_indices
            ]
            combined_matrix = np.vstack((matrix, validation_matrix))
            combined_labels = np.concatenate((labels, validation_labels))
            combined_groups = [
                *groups,
                *(
                    _GroupRange(
                        group_id=group.group_id,
                        start=group.start + len(labels),
                        stop=group.stop + len(labels),
                        parent_id=group.parent_id,
                        dataset=group.dataset,
                    )
                    for group in validation_groups
                ),
            ]
            combined_init_scores = np.concatenate(
                (oof, global_validation_scores)
            )
            combined_weights = np.concatenate(
                (row_weights, np.ones(len(validation_labels), dtype=np.float64))
            )
        else:
            validation_protocol = "parent_hash_20_percent"
            validation_indices = [
                index
                for index in domain_indices
                if _stable_fold(groups[index].parent_id, 5, options.seed) == 0
            ]
            validation_set = set(validation_indices)
            training_indices = [
                index for index in domain_indices if index not in validation_set
            ]
            combined_matrix = matrix
            combined_labels = labels
            combined_groups = groups
            combined_init_scores = oof
            combined_weights = row_weights
        if not validation_indices or not training_indices:
            domain_reports[dataset] = {"beta": 0.0, "reason": "insufficient_validation_groups"}
            continue
        provisional = _fit_ranker(
            lgb,
            combined_matrix,
            combined_labels,
            combined_groups,
            training_indices,
            validation_indices,
            seed=options.seed,
            threads=options.num_threads,
            init_scores=combined_init_scores,
            row_weights=combined_weights,
        )
        valid_x, valid_y, valid_sizes, valid_rows = _subset(
            combined_matrix,
            combined_labels,
            combined_groups,
            validation_indices,
        )
        valid_rows_array = np.asarray(valid_rows, dtype=np.int64)
        residual_scores = provisional.predict(
            valid_x, raw_score=True, num_iteration=provisional.best_iteration_
        )
        global_scores = combined_init_scores[valid_rows_array]
        global_r5, global_ndcg = _rank_metrics(global_scores, valid_y, valid_sizes)
        candidates: list[tuple[float, float, float]] = []
        for beta in _BETAS:
            recall, ndcg = _rank_metrics(
                global_scores + beta * residual_scores, valid_y, valid_sizes
            )
            candidates.append((recall, ndcg, beta))
        candidates.sort(key=lambda value: (-value[0], -value[1], value[2]))
        best_recall, best_ndcg, beta = candidates[0]
        if best_recall < global_r5 or (
            best_recall == global_r5 and best_ndcg <= global_ndcg
        ):
            beta = 0.0
        residual_iterations = int(provisional.best_iteration_ or 2000)
        residual = _fit_ranker(
            lgb,
            matrix,
            labels,
            groups,
            domain_indices,
            [],
            seed=options.seed,
            threads=options.num_threads,
            init_scores=oof,
            row_weights=row_weights,
            estimators=residual_iterations,
        )
        residual.booster_.save_model(str(partial / f"residual_{dataset}.txt"))
        domain_only = _fit_ranker(
            lgb,
            matrix,
            labels,
            groups,
            domain_indices,
            [],
            seed=options.seed,
            threads=options.num_threads,
            row_weights=row_weights,
            estimators=residual_iterations,
        )
        domain_only.booster_.save_model(str(partial / f"domain_{dataset}.txt"))
        domain_reports[dataset] = {
            "beta": beta,
            "groups": len(domain_indices),
            "validation_groups": len(validation_indices),
            "global_joint_recall_at_5": global_r5,
            "global_ndcg_at_10": global_ndcg,
            "hybrid_joint_recall_at_5": best_recall,
            "hybrid_ndcg_at_10": best_ndcg,
            "residual_iterations": residual_iterations,
            "validation_protocol": validation_protocol,
        }

    configuration = {
        "schema_version": "1",
        "feature_schema": feature_schema(),
        "vocabularies": vocabularies,
        "global_iterations": final_iterations,
        "domains": domain_reports,
        "fallback_order": ["global+residual", "global", "heuristic"],
        "scope": options.scope,
    }
    (partial / "ranker_config.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "ranking_data": str(data_dir),
        "validation_ranking_data": str(validation_data_dir),
        "input_hashes": {
            str(path): _sha256(path)
            for path in (
                candidates_path,
                groups_path,
                *((schema_path,) if schema_path.is_file() else ()),
                *((validation_path,) if validation_path.is_file() else ()),
                *(
                    (validation_groups_path,)
                    if validation_groups_path != groups_path
                    and validation_groups_path.is_file()
                    else ()
                ),
            )
        },
        "rows": len(labels),
        "groups": len(groups),
        "positive_rows": int(np.sum(labels > 0)),
        "oof_folds": folds,
        "global_iterations": final_iterations,
        "official_validation_groups": len(validation_groups),
        "domains": domain_reports,
        "dataset_group_weights": {
            dataset: 1.0 / count for dataset, count in sorted(dataset_group_counts.items())
        },
    }
    (partial / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    partial.replace(output_dir)
    return report


class RankerBundle:
    def __init__(
        self,
        path: Path,
        config: dict[str, Any],
        global_model: Any,
        residuals: dict[str, Any],
        domain_models: dict[str, Any],
    ) -> None:
        self.path = path
        self.config = config
        self.global_model = global_model
        self.residuals = residuals
        self.domain_models = domain_models

    @classmethod
    def open(cls, path: str | Path) -> "RankerBundle":
        lgb = _lightgbm()
        resolved = Path(path).expanduser().resolve()
        config_path = resolved / "ranker_config.json"
        global_path = resolved / "global.txt"
        if not config_path.is_file() or not global_path.is_file():
            raise FileNotFoundError(f"incomplete ranker bundle: {resolved}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("feature_schema") != feature_schema():
            raise ValueError("ranker feature schema is incompatible with this runtime")
        residuals = {
            path.stem.removeprefix("residual_"): lgb.Booster(model_file=str(path))
            for path in resolved.glob("residual_*.txt")
        }
        domain_models = {
            path.stem.removeprefix("domain_"): lgb.Booster(model_file=str(path))
            for path in resolved.glob("domain_*.txt")
        }
        return cls(
            resolved,
            config,
            lgb.Booster(model_file=str(global_path)),
            residuals,
            domain_models,
        )

    def _matrix(self, features: list[ActionFeatureVector]) -> np.ndarray:
        matrix = np.empty(
            (len(features), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)),
            dtype=np.float32,
        )
        for row_index, feature in enumerate(features):
            for column_index, name in enumerate(NUMERIC_FEATURES):
                matrix[row_index, column_index] = float(feature.numeric.get(name, 0.0))
            for offset, name in enumerate(CATEGORICAL_FEATURES, len(NUMERIC_FEATURES)):
                vocabulary = self.config["vocabularies"].get(name, [])
                value = str(feature.categorical.get(name, ""))
                try:
                    encoded = vocabulary.index(value) + 1
                except ValueError:
                    encoded = 0
                matrix[row_index, offset] = encoded
        return matrix

    def rank(
        self,
        dataset: str,
        state: AgentStateSignature,
        candidates: Iterable[RankingCandidate | tuple[JointActionCandidate, ActionFeatureVector]],
    ) -> list[RankedActionPrediction]:
        del state
        values = list(candidates)
        candidate_objects: list[JointActionCandidate | RankingCandidate] = []
        features: list[ActionFeatureVector] = []
        for value in values:
            if isinstance(value, RankingCandidate):
                candidate_objects.append(value)
                features.append(value.features)
            else:
                candidate, feature = value
                candidate_objects.append(candidate)
                features.append(feature)
        if not features:
            return []
        scores = self.score_modes(dataset, features)
        global_scores = scores["global"]
        residual_scores = scores["residual"]
        total = scores["hybrid"]
        result = [
            RankedActionPrediction(
                candidate=candidate,
                total_score=float(total[index]),
                global_score=float(global_scores[index]),
                residual_score=float(residual_scores[index]),
            )
            for index, candidate in enumerate(candidate_objects)
        ]
        result.sort(
            key=lambda item: (
                -item.total_score,
                getattr(item.candidate, "candidate_id", ""),
            )
        )
        return result

    def score_modes(
        self, dataset: str, features: Iterable[ActionFeatureVector]
    ) -> dict[str, np.ndarray]:
        feature_values = list(features)
        if not feature_values:
            empty = np.empty(0, dtype=np.float64)
            return {
                "global": empty,
                "residual": empty,
                "domain_only": empty,
                "hybrid": empty,
            }
        matrix = self._matrix(feature_values)
        global_scores = np.asarray(
            self.global_model.predict(matrix, raw_score=True), dtype=np.float64
        )
        residual_model = self.residuals.get(dataset)
        residual_scores = (
            np.asarray(residual_model.predict(matrix, raw_score=True), dtype=np.float64)
            if residual_model is not None
            else np.zeros(len(feature_values), dtype=np.float64)
        )
        domain_model = self.domain_models.get(dataset)
        domain_scores = (
            np.asarray(domain_model.predict(matrix, raw_score=True), dtype=np.float64)
            if domain_model is not None
            else global_scores.copy()
        )
        beta = float(self.config.get("domains", {}).get(dataset, {}).get("beta", 0.0))
        return {
            "global": global_scores,
            "residual": residual_scores,
            "domain_only": domain_scores,
            "hybrid": global_scores + beta * residual_scores,
        }


__all__ = [
    "RankedActionPrediction",
    "RankerBundle",
    "train_action_ranker",
]
