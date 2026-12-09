import numpy as np
from sklearn.tree import DecisionTreeClassifier
from claris.cbr.populate_db import initialize_vector_database


def test_populate_db_tags_outcomes_correctly():
    X_train = np.array([[10.0, 1.0], [12.0, 1.0], [1.0, 10.0], [2.0, 11.0]], dtype=np.float32)
    y_train = np.array([1, 1, 0, 0])

    model = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)

    # Inclui propositalmente instâncias que induzem acertos e erros na calibração
    X_val = np.array([[11.0, 1.0], [1.5, 10.5], [11.0, 1.0], [1.5, 10.5]], dtype=np.float32)
    y_val = np.array([1, 0, 0, 1])  # os dois últimos serão FP e FN

    db = initialize_vector_database(
        X_calib=X_val,
        y_calib=y_val,
        feature_names=["f1", "f2"],
        model=model,
        db_dimension=2,
        subgroup_metadata=[{"group": "A"}, {"group": "B"}, {"group": "A"}, {"group": "B"}],
    )

    outcomes = [m["outcome_type"] for m in db.metadata]
    assert outcomes == ["TP", "TN", "FP", "FN"]
    assert [m["is_correct"] for m in db.metadata] == [True, True, False, False]
    assert db.metadata[2]["subgroups"]["group"] == "A"