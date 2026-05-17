import json

import numpy as np

from app.services.anchor_index import AnchorIndex


def test_anchor_index_uses_weighted_label_voting(tmp_path) -> None:
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    embeddings_path = tmp_path / "anchor_embeddings.npy"
    labels_path = tmp_path / "anchor_labels.json"
    np.save(embeddings_path, embeddings)
    labels_path.write_text(json.dumps(["phone", "phone", "desk"]), encoding="utf-8")

    result = AnchorIndex(embeddings_path, labels_path).search(np.array([1.0, 0.0], dtype=np.float32), k=3)

    assert result["label"] == "phone"
    assert result["top_labels"][0][0] == "phone"
