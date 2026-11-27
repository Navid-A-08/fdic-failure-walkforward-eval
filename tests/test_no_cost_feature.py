import pandas as pd
import pytest

from src.features import FeatureProtocolError, build_feature_matrix, reject_banned_features
from src.models.logit import LogitModel
from src.protocol import BANNED_FEATURE_FIELDS, LOCKED_MODEL_FEATURES


def _frame_with_banned_columns() -> pd.DataFrame:
    data = {name: [1.0, 2.0] for name in LOCKED_MODEL_FEATURES}
    data["COST"] = [100.0, 200.0]
    data["QBFDEP"] = [50.0, 60.0]
    data["QBFASSET"] = [70.0, 80.0]
    data["ASSET"] = [1000.0, 1100.0]
    return pd.DataFrame(data)


def test_banned_fields_rejected_from_feature_list():
    for banned in BANNED_FEATURE_FIELDS:
        with pytest.raises(FeatureProtocolError, match="Banned failure-file fields"):
            reject_banned_features([*LOCKED_MODEL_FEATURES, banned])


def test_feature_matrix_builder_raises_if_banned_field_requested():
    frame = _frame_with_banned_columns()
    # Presence of banned columns in the source frame is allowed for descriptive tables,
    # but requesting them as model features must fail.
    matrix = build_feature_matrix(frame, LOCKED_MODEL_FEATURES)
    assert "COST" not in matrix.columns
    assert "QBFDEP" not in matrix.columns
    assert "QBFASSET" not in matrix.columns
    with pytest.raises(FeatureProtocolError):
        build_feature_matrix(frame, list(LOCKED_MODEL_FEATURES) + ["COST"])
    with pytest.raises(FeatureProtocolError):
        build_feature_matrix(frame, ["QBFDEP", "EQR"])
    with pytest.raises(FeatureProtocolError):
        build_feature_matrix(frame, ["QBFASSET"])


def test_logit_model_refuses_banned_features():
    with pytest.raises(FeatureProtocolError):
        LogitModel(feature_list=["EQR", "COST"])
