"""P4-T3: Student losses and Hungarian set matching (PROJECT_PLAN §10, §11)."""

import math

import pytest

torch = pytest.importorskip("torch")

from alce.model.hungarian_set import (  # noqa: E402
    generalized_box_iou,
    match_queries_to_targets,
)
from alce.model.losses import (  # noqa: E402
    LossWeights,
    StudentLoss,
    StudentTargets,
    categorical_kl_divergence,
    huber_loss,
    masked_mean,
    pinball_loss,
    poisson_kl_divergence,
    poisson_loss,
    ranknet_loss,
    sigmoid_focal_loss,
)
from alce.model.student import Student, StudentConfiguration, example_inputs  # noqa: E402

# ---- pinball ---------------------------------------------------------------------------------


def test_pinball_known_values():
    target = torch.tensor([2.0])
    assert float(pinball_loss(torch.tensor([1.0]), target, 0.9)) == pytest.approx(0.9)
    assert float(pinball_loss(torch.tensor([3.0]), target, 0.9)) == pytest.approx(0.1)
    assert float(pinball_loss(target, target, 0.9)) == 0.0


def test_pinball_minimum_is_the_quantile():
    targets = torch.arange(1.0, 101.0)  # 1 ... 100
    candidates = torch.linspace(0, 101, 1011)
    losses = torch.stack([pinball_loss(value.expand(100), targets, 0.9) for value in candidates])
    best = float(candidates[losses.argmin()])
    assert 90.0 <= best <= 91.0


def test_huber_is_quadratic_then_linear():
    zero = torch.tensor([0.0])
    assert float(huber_loss(torch.tensor([0.1]), zero, 0.3)) == pytest.approx(0.5 * 0.01)
    assert float(huber_loss(torch.tensor([1.0]), zero, 0.3)) == pytest.approx(0.3 * (1 - 0.15))


# ---- RankNet ---------------------------------------------------------------------------------


def test_ranknet_prefers_the_right_order():
    targets = torch.tensor([3.0, 2.0, 1.0])
    right = ranknet_loss(torch.tensor([3.0, 2.0, 1.0]), targets)
    wrong = ranknet_loss(torch.tensor([1.0, 2.0, 3.0]), targets)
    assert float(right) < float(wrong)
    # one pair, scores equal -> log 2
    single = ranknet_loss(torch.tensor([0.0, 0.0]), torch.tensor([1.0, 0.0]))
    assert float(single) == pytest.approx(math.log(2))


def test_ranknet_margin_groups_and_mask():
    scores = torch.tensor([0.0, 5.0], requires_grad=True)
    close = ranknet_loss(scores, torch.tensor([1.00, 0.98]), margin=0.05)
    assert float(close.detach()) == 0.0  # difference 0.02 below the margin: no pair
    close.backward()  # still part of the graph
    targets = torch.tensor([2.0, 1.0])
    other_annotators = ranknet_loss(scores, targets, groups=torch.tensor([0, 1]))
    assert float(other_annotators) == 0.0
    same_annotator = ranknet_loss(scores, targets, groups=torch.tensor([4, 4]))
    assert float(same_annotator) == pytest.approx(math.log1p(math.exp(5.0)))
    masked = ranknet_loss(scores, targets, mask=torch.tensor([True, False]))
    assert float(masked) == 0.0


# ---- Poisson + KL ----------------------------------------------------------------------------


def test_poisson_matches_formula_and_is_minimal_at_the_count():
    counts = torch.tensor([[3.0]])
    log_rate = torch.tensor([[0.5]])
    expected = math.exp(0.5) - 3.0 * 0.5
    assert float(poisson_loss(log_rate, counts)) == pytest.approx(expected)
    log_rate = torch.tensor([[math.log(3.0)]], requires_grad=True)
    poisson_loss(log_rate, counts).backward()
    assert float(log_rate.grad.abs().max()) < 1e-6


def test_kl_divergences_are_zero_only_when_equal():
    teacher = torch.tensor([[0.7, 0.2, 0.1]])
    assert float(categorical_kl_divergence(teacher.log(), teacher)) == pytest.approx(0, abs=1e-6)
    assert float(categorical_kl_divergence(torch.zeros(1, 3), teacher)) > 0
    rates = torch.tensor([0.0, 2.0])
    same = poisson_kl_divergence(torch.log(torch.tensor([1e-8, 2.0])), rates)
    assert float(same.abs().max()) < 1e-6
    assert float(poisson_kl_divergence(torch.tensor([0.0, 0.0]), rates).min()) > 0


def test_focal_loss_reduces_to_weighted_bce():
    logits, targets = torch.tensor([0.3, -1.2]), torch.tensor([1.0, 0.0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    focal = sigmoid_focal_loss(logits, targets, alpha=0.5, gamma=0.0)
    torch.testing.assert_close(focal, 0.5 * bce)


def test_masked_mean_ignores_nan_in_masked_slots():
    values = torch.tensor([1.0, float("nan"), 3.0])
    assert float(masked_mean(values, torch.tensor([True, False, True]))) == 2.0
    assert float(masked_mean(values, torch.tensor([False, False, False]))) == 0.0


# ---- GIoU + Hungarian ------------------------------------------------------------------------


def test_generalized_box_iou_cases():
    unit = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    assert float(generalized_box_iou(unit, unit)) == pytest.approx(1.0)
    half = torch.tensor([[0.0, 0.0, 0.5, 1.0]])
    assert float(generalized_box_iou(unit, half)) == pytest.approx(0.5)
    far = torch.tensor([[2.0, 0.0, 3.0, 1.0]])  # IoU 0, enclosing area 3, union 2
    assert float(generalized_box_iou(unit, far)) == pytest.approx(-1 / 3)


def test_matching_recovers_a_permutation():
    targets = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.7, 0.5, 0.2, 0.3], [0.5, 0.8, 0.1, 0.05]])
    target_classes = torch.tensor([2, 0, 9])
    order = torch.tensor([3, 0, 1])  # query 3 <- target 0, query 0 <- target 1, ...
    boxes = torch.full((5, 4), 0.5)
    boxes[order] = targets
    class_logits = torch.zeros(5, 11)
    objectness = torch.zeros(5)
    query_index, target_index = match_queries_to_targets(
        objectness, class_logits, boxes, targets, target_classes
    )
    pairs = zip(target_index.tolist(), query_index.tolist(), strict=True)
    assert dict(pairs) == {0: 3, 1: 0, 2: 1}


def test_matching_with_more_targets_than_queries_and_none():
    targets = torch.rand(6, 4) * 0.5 + 0.1
    query_index, target_index = match_queries_to_targets(
        torch.zeros(4), torch.zeros(4, 11), torch.rand(4, 4), targets, torch.zeros(6).long()
    )
    assert len(query_index) == len(target_index) == 4 and len(set(query_index.tolist())) == 4
    query_index, target_index = match_queries_to_targets(
        torch.zeros(4), torch.zeros(4, 11), torch.rand(4, 4), torch.zeros(0, 4), torch.zeros(0)
    )
    assert len(query_index) == len(target_index) == 0


# ---- full loss on Student outputs ------------------------------------------------------------

CONFIGURATION = StudentConfiguration.from_configuration()
BATCH, BOXES, QUERIES = 3, 6, CONFIGURATION.false_negative_queries


def full_targets() -> StudentTargets:
    generator = torch.Generator().manual_seed(0)
    box_mask = torch.ones(BATCH, BOXES, dtype=torch.bool)
    box_mask[0, 3:] = False
    slot_mask = torch.zeros(BATCH, 4, dtype=torch.bool)
    slot_mask[0, :2] = True
    slot_mask[1, :4] = True  # image 2 has no missed object
    verdicts = torch.rand(BATCH, BOXES, 5, generator=generator)
    return StudentTargets(
        quality=torch.rand(BATCH, generator=generator),
        time_log1p=torch.log1p(torch.tensor([20.0, 45.0, 90.0])),
        time_group=torch.tensor([0, 0, 1]),
        time_manual_log1p=torch.tensor([float("nan"), 5.0, float("nan")]),
        time_manual_mask=torch.tensor([False, True, False]),
        error_counts=torch.tensor([[1.0, 2.0, 0.0, 1.0], [0.0, 4.0, 1.0, 0.0], [3, 0, 0, 0.0]]),
        box_true_positive=(torch.rand(BATCH, BOXES, generator=generator) > 0.5).float(),
        box_iou=torch.rand(BATCH, BOXES, generator=generator),
        box_class_swapped=torch.zeros(BATCH, BOXES),
        box_mask=box_mask,
        box_matched_mask=box_mask,
        false_negative_boxes=torch.rand(BATCH, 4, 4, generator=generator) * 0.3 + 0.1,
        false_negative_classes=torch.randint(0, 10, (BATCH, 4), generator=generator),
        false_negative_slot_mask=slot_mask,
        attributes={
            "occlusion_level": torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0.5, 0.5, 0]]),
            "lighting": torch.tensor([[1.0, 0, 0, 0]] * BATCH),
        },
        attribute_mask=torch.tensor([True, True, False]),
        box_verdict_distribution=verdicts / verdicts.sum(dim=-1, keepdim=True),
        missed_per_cell=torch.rand(BATCH, 3, 3, generator=generator) * 2,
        distillation_weight=torch.tensor([1.0, 0.5, 0.0]),
    )


@pytest.fixture(scope="module")
def student():
    torch.manual_seed(0)
    return Student(CONFIGURATION)


def test_full_loss_is_finite_and_reaches_every_head(student):
    outputs = student(**example_inputs(CONFIGURATION, BATCH, BOXES))
    loss = StudentLoss.from_configuration("train_stage1")
    result = loss(outputs, full_targets())
    assert set(result.terms) == {
        "time",
        "ranking",
        "quality",
        "error_counts",
        "per_box",
        "false_negative_queries",
        "attributes",
        "distillation",
    }
    assert torch.isfinite(result.total)
    student.zero_grad()
    result.total.backward()
    gradients = [p.grad for p in student.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert student.quality_head.weight.grad.abs().sum() > 0
    assert student.false_negative_block.box_head[-1].weight.grad.abs().sum() > 0
    assert student.missed_per_cell_head.weight.grad.abs().sum() > 0


def test_stage2_only_time_terms_with_nan_masked_out(student):
    outputs = student(**example_inputs(CONFIGURATION, BATCH, BOXES))
    loss = StudentLoss.from_configuration("train_stage2")
    targets = StudentTargets(
        time_log1p=torch.tensor([3.0, float("nan"), 4.0]),
        time_mask=torch.tensor([True, False, True]),
        time_group=torch.tensor([7, 7, 7]),
    )
    result = loss(outputs, targets)
    assert set(result.terms) == {"time", "ranking"}
    student.zero_grad()
    result.total.backward()
    assert all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None)


def test_false_negative_loss_is_lower_for_a_perfect_prediction(student):
    targets = full_targets()
    outputs = {
        key: value.detach()
        for key, value in student(**example_inputs(CONFIGURATION, BATCH, BOXES)).items()
    }
    loss = StudentLoss()
    random_value = loss.false_negative_term(outputs, targets)
    perfect = dict(outputs)
    boxes = outputs["false_negative_boxes"].clone()
    objectness = torch.full((BATCH, QUERIES), -8.0)
    class_logits = torch.full((BATCH, QUERIES, 11), -8.0)
    class_logits[..., 10] = 8.0
    for image in range(BATCH):
        slots = targets.false_negative_slot_mask[image]
        count = int(slots.sum())
        boxes[image, :count] = targets.false_negative_boxes[image][slots]
        objectness[image, :count] = 8.0
        class_logits[image, :count, :] = -8.0
        class_logits[image, torch.arange(count), targets.false_negative_classes[image][slots]] = 8.0
    perfect.update(
        false_negative_boxes=boxes,
        false_negative_objectness_logit=objectness,
        false_negative_class_logits=class_logits,
    )
    perfect_value = loss.false_negative_term(perfect, targets)
    assert float(perfect_value) < 0.01 < float(random_value)


def test_loss_weights_from_configuration():
    stage2 = LossWeights.from_mapping({"time": 1.0, "ranking": 0.5, "auxiliary": 0.15})
    assert stage2.quality == stage2.per_box == stage2.attributes == 0.15
    assert stage2.distillation == LossWeights().distillation  # not auxiliary
    with pytest.raises(KeyError):
        LossWeights.from_mapping({"tiem": 1.0})
