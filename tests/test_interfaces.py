"""Unfinished interfaces must never produce tensors, losses or fabricated metrics."""

from pathlib import Path

import pytest
import torch

from arxiv_mrl.data.dataset import PaperDataset
from arxiv_mrl.evaluation.metrics import classification_metrics, hierarchical_consistency
from arxiv_mrl.evaluation.retrieval import retrieval_metrics
from arxiv_mrl.models.classification_heads import ClassificationHeads
from arxiv_mrl.models.encoder import BiGRUAttentionEncoder
from arxiv_mrl.models.mrl import PaperClassifier
from arxiv_mrl.training.losses import ClassificationLoss
from arxiv_mrl.utils.config import load_config


def test_model_loss_dataset_and_metrics_fail_explicitly() -> None:
    from arxiv_mrl.data.taxonomy import Taxonomy, TaxonomyNode

    config = load_config(Path(__file__).resolve().parents[1], "hierarchy_mrl")
    taxonomy = Taxonomy(
        [TaxonomyNode("g:cs", "group", None), TaxonomyNode("cs.LG", "category", "g:cs")]
    )
    encoder = BiGRUAttentionEncoder(config.model, vocab_size=10)
    heads = ClassificationHeads(config.experiment.active_dimensions, {"category": 2})
    classifier = PaperClassifier(encoder, heads, config.experiment.active_dimensions)
    label_maps = {"group": {"g:cs": 0}, "archive": {}, "category": {"cs.LG": 0}}
    tokens = torch.ones((1, 3), dtype=torch.long)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    with pytest.raises(NotImplementedError):
        encoder(tokens, mask)
    with pytest.raises(NotImplementedError):
        heads({512: torch.zeros(1, 512)})
    with pytest.raises(NotImplementedError):
        classifier(tokens, mask)
    with pytest.raises(NotImplementedError):
        PaperDataset(
            [],
            vocabulary={"<pad>": 0, "<unk>": 1},
            label_maps=label_maps,
            taxonomy=taxonomy,
            max_tokens=config.data.max_tokens,
        )[0]
    with pytest.raises(NotImplementedError):
        ClassificationLoss(config.experiment, taxonomy, label_maps=label_maps)({}, {})
    with pytest.raises(NotImplementedError):
        classification_metrics(torch.zeros(1), torch.zeros(1), num_classes=2)
    with pytest.raises(NotImplementedError):
        hierarchical_consistency([], taxonomy)
    with pytest.raises(NotImplementedError):
        retrieval_metrics(
            torch.zeros(1, 32), torch.zeros(2, 32), torch.zeros(1), torch.zeros(2), ks=(1,)
        )
