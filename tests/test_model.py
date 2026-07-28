import torch
import pytest

from p2m.data.datamodule import DataInfo
from p2m.models.p2m import GatedFusion, P2MModel


MODEL_CONFIG = {
    "hidden_dim": 16,
    "persona_hidden_dim": 16,
    "persona_latent_dim": 8,
    "dropout": 0.0,
    "distinctness_threshold": 0.3,
}
LOSS_WEIGHTS = {
    "emotion": 1.0,
    "sentiment": 0.5,
    "speaker": 0.8,
    "struct": 0.2,
    "dist": 0.05,
    "cons": 0.1,
    "kl": 0.1,
}


def data_info():
    return DataInfo(
        dataset_name="iemocap",
        feature_dims=(4, 5, 6),
        num_emotions=6,
        num_sentiments=3,
        speaker_names=["a", "b", "c"],
        persona_distributions=torch.tensor(
            [[0.5, 0.1, 0.1, 0.1, 0.1, 0.1], [0.1, 0.5, 0.1, 0.1, 0.1, 0.1], [0.2] * 5 + [0.0]]
        ),
        persona_valid_mask=torch.tensor([True, True, False]),
        emotion_counts=torch.tensor([100, 40, 30, 20, 8, 5], dtype=torch.float32),
    )


def batch():
    values = {
        "sample_id": ["a", "b", "c", "d"],
        "text_features": torch.randn(4, 4),
        "audio_features": torch.randn(4, 5),
        "visual_features": torch.randn(4, 6),
        "modality_mask": torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=torch.bool),
        "emotion_labels": torch.tensor([0, 1, 2, 3]),
        "sentiment_labels": torch.tensor([1, 2, 0, 2]),
        "speaker_ids": torch.tensor([0, 0, 1, -1]),
        "conversation_ids": torch.tensor([0, 0, 0, 1]),
        "utterance_mask": torch.ones(4, dtype=torch.bool),
    }
    values["context_text_features"] = torch.randn(4, 5, 4)
    values["context_audio_features"] = torch.randn(4, 5, 5)
    values["context_visual_features"] = torch.randn(4, 5, 6)
    values["context_mask"] = torch.ones(4, 5, dtype=torch.bool)
    values["context_modality_mask"] = torch.ones(4, 5, 3, dtype=torch.bool)
    return values


def test_gated_fusion_masks_missing_modalities():
    fusion = GatedFusion((4, 5, 6), hidden_dim=8, dropout=0.0)
    inputs = (torch.randn(2, 4), torch.randn(2, 5), torch.randn(2, 6))
    _, weights = fusion(inputs, torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=torch.bool))
    assert weights[0, 1].item() == 0.0
    assert weights[1, 2].item() == 0.0
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))


def test_full_model_loss_is_finite_and_eval_is_deterministic():
    model = P2MModel(data_info(), MODEL_CONFIG, "full")
    inputs = batch()
    model.eval()
    first = model(inputs)
    second = model(inputs)
    torch.testing.assert_close(first.emotion_logits, second.emotion_logits)
    # Zero-initialized FiLM starts as the identity.
    torch.testing.assert_close(first.fused, first.modulated)
    total, losses = model.compute_loss(first, inputs, LOSS_WEIGHTS)
    assert torch.isfinite(total)
    assert set(losses) == {"emotion", "sentiment", "speaker", "struct", "dist", "cons", "kl"}


def test_no_persona_has_no_regularization_and_backpropagates():
    model = P2MModel(data_info(), MODEL_CONFIG, "no_persona")
    inputs = batch()
    output = model(inputs)
    total, losses = model.compute_loss(output, inputs, LOSS_WEIGHTS)
    total.backward()
    assert all(losses[name].item() == 0.0 for name in ("struct", "dist", "cons", "kl"))
    assert model.fusion.projections[0][0].weight.grad is not None


def test_persona_fallback_sampling_and_analytic_regularizers():
    model = P2MModel(data_info(), MODEL_CONFIG, "full")
    table, global_prior, _ = model.persona_table()
    torch.testing.assert_close(table[2], global_prior[0])
    inputs = batch()
    model.train()
    first = model(inputs)
    second = model(inputs)
    torch.testing.assert_close(first.persona_mean, second.persona_mean)
    assert not torch.equal(first.persona_latent, second.persona_latent)
    model.eval()
    output = model(inputs)
    torch.testing.assert_close(output.persona_latent, output.persona_mean)
    regularizers = model.persona_regularizers(output, inputs)
    latent_similarity = torch.nn.functional.normalize(output.valid_persona_latent, dim=-1)
    latent_similarity = latent_similarity @ latent_similarity.T
    prior_similarity = torch.nn.functional.normalize(output.valid_persona_prior, dim=-1)
    prior_similarity = prior_similarity @ prior_similarity.T
    off_diagonal = ~torch.eye(latent_similarity.shape[0], dtype=torch.bool)
    expected_struct = (
        latent_similarity[off_diagonal] - prior_similarity[off_diagonal]
    ).square().mean() + model.mapping_residual.square().sum()
    expected_dist = torch.relu(
        latent_similarity[off_diagonal] - model.distinctness_threshold
    ).mean()
    torch.testing.assert_close(regularizers["struct"], expected_struct)
    torch.testing.assert_close(regularizers["dist"], expected_dist)
    expected_cons = torch.linalg.vector_norm(output.modulated[0] - output.modulated[1])
    torch.testing.assert_close(regularizers["cons"], expected_cons)
    mean, logvar = output.valid_persona_mean, output.valid_persona_logvar
    expected_kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(dim=-1).mean()
    torch.testing.assert_close(regularizers["kl"], expected_kl)


def test_masked_direct_persona_override_only_changes_selected_prior():
    model = P2MModel(data_info(), MODEL_CONFIG, "full").eval()
    inputs = batch()
    baseline = model(inputs)
    inputs["persona_prior_override"] = torch.full((4, 5), 0.95)
    inputs["persona_override_mask"] = torch.tensor([False, True, False, True])
    overridden = model(inputs)
    torch.testing.assert_close(overridden.persona_prior[0], baseline.persona_prior[0])
    torch.testing.assert_close(overridden.persona_prior[2], baseline.persona_prior[2])
    torch.testing.assert_close(
        overridden.persona_prior[1], torch.full((5,), 0.95)
    )
    torch.testing.assert_close(
        overridden.persona_prior[3], torch.full((5,), 0.95)
    )


def test_external_persona_table_uses_rated_values_and_global_fallback():
    info = data_info()
    info.external_persona_priors = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4, 0.5], [0.9, 0.8, 0.7, 0.6, 0.5], [0.0] * 5]
    )
    model = P2MModel(info, MODEL_CONFIG, "full")
    table, global_prior, valid = model.persona_table()
    torch.testing.assert_close(table[:2], info.external_persona_priors[:2])
    torch.testing.assert_close(table[2], global_prior[0])
    torch.testing.assert_close(valid, info.external_persona_priors[:2])


@pytest.mark.parametrize("variant", ["full", "no_persona"])
def test_model_state_dict_round_trip(tmp_path, variant):
    original = P2MModel(data_info(), MODEL_CONFIG, variant).eval()
    inputs = batch()
    expected = original(inputs).emotion_logits
    path = tmp_path / f"{variant}.pt"
    torch.save(original.state_dict(), path)
    restored = P2MModel(data_info(), MODEL_CONFIG, variant).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(restored(inputs).emotion_logits, expected)


def test_enhanced_context_and_balanced_focal_backpropagate():
    config = {
        **MODEL_CONFIG,
        "enhanced": {
            "context_window": 2,
            "context_layers": 1,
            "context_heads": 4,
            "context_ff_dim": 32,
            "class_weight_power": 0.5,
            "class_weight_cap": 2.5,
            "focal_gamma": 1.0,
            "label_smoothing": 0.03,
        },
    }
    model = P2MModel(data_info(), config, "enhanced")
    inputs = batch()
    output = model(inputs)
    total, _ = model.compute_loss(output, inputs, LOSS_WEIGHTS)
    total.backward()
    assert torch.isfinite(total)
    assert model.context_encoder.layers[0].self_attn.in_proj_weight.grad is not None
    assert model.emotion_class_weights[-1] > model.emotion_class_weights[0]
    assert model.supervised_contrastive_loss(
        output.modulated, torch.tensor([0, 0, 1, 1])
    ).item() >= 0.0
    assert model.soft_macro_f1_loss(
        output.emotion_logits, torch.tensor([0, 1, 2, 3])
    ).item() >= 0.0


def test_logit_adjustment_changes_training_loss_only():
    base = {
        **MODEL_CONFIG,
        "enhanced": {
            "context_window": 2,
            "context_layers": 1,
            "context_heads": 4,
            "context_ff_dim": 32,
            "class_weight_power": 0.0,
            "focal_gamma": 0.0,
            "label_smoothing": 0.0,
            "logit_adjustment_tau": 0.5,
        },
    }
    model = P2MModel(data_info(), base, "enhanced")
    logits = torch.zeros(4, 6)
    labels = torch.tensor([0, 1, 4, 5])
    adjusted = model.class_balanced_focal_loss(logits, labels)
    model.logit_adjustment_tau = 0.0
    unadjusted = model.class_balanced_focal_loss(logits, labels)
    assert not torch.isclose(adjusted, unadjusted)
