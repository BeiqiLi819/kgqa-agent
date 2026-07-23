from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import numpy as np

from kgqa_agent_harness.agent.grounding import SlotRelationGrounder
from kgqa_agent_harness.agent.models import RelationOption, RelationSlot
from kgqa_agent_harness.policy import (
    AgentStateSignature,
    JointAction,
    JointActionEnumerator,
    joint_action_matches,
)
from kgqa_agent_harness.ranking import (
    ActionFeatureVector,
    RankerEvaluationOptions,
    RankerBundle,
    RankerTrainingOptions,
    RankingExportOptions,
    export_action_ranking_data,
    evaluate_action_ranker,
    feature_schema,
    train_action_ranker,
)
from kgqa_agent_harness.ranking.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from test_policy_memory import _artifacts


def test_joint_action_enumerator_is_gold_free_and_cvt_is_not_penalized() -> None:
    slot = RelationSlot(
        slot_id="step_1",
        role="set_relation",
        phrase="government leader",
        direction="forward",
    )
    direct = RelationOption(
        option_id="direct",
        relation_path=("people.person.nationality",),
        directions=("forward",),
        relation_names=("nationality",),
        output_kind="entity",
        source_coverage=1.0,
        edge_count=10,
    )
    cvt = RelationOption(
        option_id="cvt",
        relation_path=("government.government_position_held.office_holder",),
        directions=("forward",),
        relation_names=("government position held office holder",),
        output_kind="cvt",
        source_coverage=1.0,
        edge_count=10,
    )
    state = AgentStateSignature(
        pattern="chain",
        slot_id=slot.slot_id,
        slot_role=slot.role,
        slot_phrase=slot.phrase,
        input_arity=1,
        source_kinds=("entity",),
    )
    candidates = JointActionEnumerator().enumerate(
        state, ((0, slot),), (direct, cvt)
    )
    paths = {candidate.action.relation_path for candidate in candidates}
    assert direct.relation_path in paths
    assert cvt.relation_path in paths
    grounding = SlotRelationGrounder().ground(slot, (direct, cvt), top_k=0)
    scores = {candidate.option.option_id: candidate.total_score for candidate in grounding.candidates}
    assert scores["cvt"] > 0.0


def test_joint_action_match_normalizes_equivalent_temporal_value_types() -> None:
    candidate = JointAction(
        tool="filter_by_time",
        slot_role="constraint_relation",
        relation_path=("government.government_position_held.from",),
        directions=("forward",),
        operator="<=",
        value_type="date",
        output_kind="literal",
        target_type="type.datetime",
    )
    gold = JointAction(
        tool="filter_by_time",
        slot_role="constraint_relation",
        relation_path=candidate.relation_path,
        directions=candidate.directions,
        operator="<=",
        value_type="xsd:dateTime",
        output_kind="literal",
        target_type="type.datetime",
        allow_missing=True,
    )
    assert joint_action_matches(candidate, gold)


def test_ranking_export_keeps_complete_and_sampled_views(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, _, policy, dev_execution, train_execution = _artifacts(
        compact_databases, tmp_path, include_train_execution=True
    )
    output = tmp_path / "ranking"
    report = export_action_ranking_data(
        RankingExportOptions(
            manifest=str(manifest),
            policy_memory=str(policy / "policy_memory.sqlite"),
            executions=(str(train_execution),),
            validation_executions=(str(dev_execution),),
            output_dir=str(output),
            plan_top_k=5,
            candidate_pool=20,
            step_memory_top_k=10,
            max_ordinary_negatives=1,
            seed=17,
        )
    )
    assert report["counts"]["groups"] == 2
    assert report["counts"]["validation_groups"] == 1
    assert report["candidate_generation_coverage"] == 1.0
    all_rows = pq.read_table(output / "candidates_all.parquet").to_pylist()
    train_rows = pq.read_table(output / "candidates_train.parquet").to_pylist()
    validation_rows = pq.read_table(
        output / "candidates_validation.parquet"
    ).to_pylist()
    assert len(all_rows) >= len(train_rows) >= 1
    assert any(row["label"] == 1 for row in train_rows)
    assert any(row["label"] == 1 for row in validation_rows)
    assert all(row["partition"] == "validation" for row in validation_rows)
    assert not any(key.startswith(("n_", "c_")) for key in all_rows[0])
    assert any(key.startswith("n_") for key in train_rows[0])
    assert any(key.startswith("c_") for key in validation_rows[0])
    assert report["counts"]["feature_candidates"] == len(train_rows) + len(
        validation_rows
    )
    assert report["counts"]["audit_only_candidates"] == len(all_rows) - len(
        train_rows
    ) - len(validation_rows)
    assert all(not key.startswith("n_relation_id") for key in all_rows[0])
    feature_schema = json.loads((output / "feature_schema.json").read_text())
    assert feature_schema["contains_raw_relation_id"] is False
    payload = json.dumps(
        {key: value for key, value in all_rows[0].items() if key.startswith(("n_", "c_"))}
    )
    assert "m.c" not in payload
    assert '"11"' not in payload


def test_ranker_bundle_adds_dataset_residual_without_relation_id_features() -> None:
    class FakeModel:
        def __init__(self, values: tuple[float, ...]) -> None:
            self.values = values

        def predict(self, matrix: np.ndarray, raw_score: bool = True) -> np.ndarray:
            assert raw_score
            return np.asarray(self.values[: len(matrix)], dtype=np.float64)

    features = [
        ActionFeatureVector(
            numeric={name: 0.0 for name in NUMERIC_FEATURES},
            categorical={name: "" for name in CATEGORICAL_FEATURES},
        ),
        ActionFeatureVector(
            numeric={name: 1.0 for name in NUMERIC_FEATURES},
            categorical={name: "" for name in CATEGORICAL_FEATURES},
        ),
    ]
    bundle = RankerBundle(
        Path("."),
        {
            "vocabularies": {name: [""] for name in CATEGORICAL_FEATURES},
            "domains": {"cwq": {"beta": 0.5}},
        },
        FakeModel((0.0, 1.0)),
        {"cwq": FakeModel((4.0, 0.0))},
        {"cwq": FakeModel((2.0, 3.0))},
    )
    scores = bundle.score_modes("cwq", features)
    assert scores["global"].tolist() == [0.0, 1.0]
    assert scores["domain_only"].tolist() == [2.0, 3.0]
    assert scores["hybrid"].tolist() == [2.0, 1.0]


def test_lightgbm_global_ranker_smoke(tmp_path: Path) -> None:
    data = tmp_path / "ranking-data"
    data.mkdir()
    groups: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []
    validation_candidates: list[dict[str, object]] = []
    for group_index in range(20):
        group_id = f"group-{group_index:02d}"
        groups.append(
            {
                "group_id": group_id,
                "dataset": "cwq",
                "parent_sample_id": f"parent-{group_index:02d}",
            }
        )
        for candidate_index in range(4):
            row: dict[str, object] = {
                "group_id": group_id,
                "label": int(candidate_index == group_index % 4),
            }
            row.update(
                {
                    f"n_{name}": float(candidate_index == group_index % 4)
                    if name == "phrase_overlap"
                    else float(candidate_index) / 4.0
                    for name in NUMERIC_FEATURES
                }
            )
            row.update(
                {
                    f"c_{name}": (
                        "cwq" if name == "dataset" else f"value-{candidate_index % 2}"
                    )
                    for name in CATEGORICAL_FEATURES
                }
            )
            candidates.append(row)
    for group_index in range(4):
        group_id = f"validation-{group_index:02d}"
        groups.append(
            {
                "group_id": group_id,
                "dataset": "cwq",
                "parent_sample_id": f"dev-parent-{group_index:02d}",
            }
        )
        for candidate_index in range(4):
            row = {
                "group_id": group_id,
                "label": int(candidate_index == group_index % 4),
            }
            row.update(
                {
                    f"n_{name}": float(candidate_index == group_index % 4)
                    if name == "phrase_overlap"
                    else float(candidate_index) / 4.0
                    for name in NUMERIC_FEATURES
                }
            )
            row.update(
                {
                    f"c_{name}": (
                        "cwq" if name == "dataset" else f"value-{candidate_index % 2}"
                    )
                    for name in CATEGORICAL_FEATURES
                }
            )
            validation_candidates.append(row)
    pq.write_table(__import__("pyarrow").Table.from_pylist(groups), data / "groups.parquet")
    pq.write_table(
        __import__("pyarrow").Table.from_pylist(candidates),
        data / "candidates_train.parquet",
    )
    pq.write_table(
        __import__("pyarrow").Table.from_pylist(validation_candidates),
        data / "candidates_validation.parquet",
    )
    (data / "feature_schema.json").write_text(json.dumps(feature_schema()))
    output = tmp_path / "ranker"
    report = train_action_ranker(
        RankerTrainingOptions(
            ranking_data=str(data),
            output_dir=str(output),
            scope="global-and-domain",
            oof_folds=2,
            num_threads=1,
            seed=17,
        )
    )
    assert report["groups"] == 20
    assert report["official_validation_groups"] == 4
    assert report["domains"]["cwq"]["validation_protocol"] == "official_dev"
    assert (output / "global.txt").is_file()
    assert (output / "residual_cwq.txt").is_file()
    assert (output / "domain_cwq.txt").is_file()
    bundle = RankerBundle.open(output)
    feature = ActionFeatureVector(
        numeric={name: 0.0 for name in NUMERIC_FEATURES},
        categorical={name: "cwq" if name == "dataset" else "" for name in CATEGORICAL_FEATURES},
    )
    assert len(bundle.score_modes("cwq", [feature])["global"]) == 1


def test_action_ranker_evaluator_uses_shared_candidates(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    test_lightgbm_global_ranker_smoke(tmp_path)
    manifest, runtime, policy, dev_execution = _artifacts(compact_databases, tmp_path)
    report = evaluate_action_ranker(
        RankerEvaluationOptions(
            manifest=str(manifest),
            runtime_db=str(runtime),
            policy_memory=str(policy / "policy_memory.sqlite"),
            ranker_dir=str(tmp_path / "ranker"),
            queries=(str(dev_execution),),
            output=str(tmp_path / "ranker-evaluation.json"),
            top_k=(1, 5),
            plan_top_k=5,
            candidate_pool=20,
            step_memory_top_k=10,
            bootstrap_samples=20,
        )
    )
    assert report["diagnostics"]["teacher_replay_errors"] == 0
    assert report["candidate_action_coverage"] == 1.0
    assert set(report["comparison"]) == {
        "heuristic",
        "step_memory",
        "global",
        "domain_only",
        "hybrid",
    }
