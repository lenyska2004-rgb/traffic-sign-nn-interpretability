"""Концептна голова як вбудоване пояснення (розд. 3.5).
Різниця між цим рівнем і рештою - принципова. Grad-CAM чи IG **оцінюють**
поведінку моделі ззовні: вони припускають, будують наближення, і їхню вірність
доводиться окремо вимірювати. Концептна голова (CBM) нічого не наближає -
клас у ній буквально обчислюється з ймовірностей концептів:
    логіт(клас) = Σ_k p(концепт_k) · W[клас, k] + b[клас]
Отже, внесок концепту - це **точна декомпозиція логіта**, а не оцінка. Її
можна перевірити арифметикою (``tests/test_tsnet.py``) і, головне, перевірити
причинно: змінити значення концепту й подивитись, чи зміниться клас
(``interventions.py``).
Ціна вбудованості - точність: клас мусить бути виводимим із ~20 нормативних
властивостей. Розмір цієї плати вимірює гіпотеза H6.
Зонна проєкція будується через ``ontology.concept_zones``: концепт
``border:red`` говорить про облямівку, ``pictogram:number`` - про піктограму.
Саме цей місток ставить концептне пояснення в один ряд із піксельними
картами, як того вимагає розд. 3.1.
"""
from __future__ import annotations
import numpy as np
import torch
from app.explain.engine import register
from app.explain.types import (
    ZONES,
    ConceptVector,
    CostClass,
    ExplainContext,
    Explanation,
    ExplanationLevel,
    Zone,
    ZoneProjection,
)
def zone_projection_from_contributions(
    contributions: dict[str, float], ontology, sign
) -> ZoneProjection:
    """Зводить внески концептів до зонної проєкції.
    Нормуються лише **додатні** внески - тим самим правилом ``A⁺``, що й для
    піксельних карт (розд. 3.4), інакше рівні були б непорівнянні.
    Контекст завжди нульовий, і це змістовне твердження: концепти описують сам
    знак, тож концептне пояснення за побудовою не може послатись на те, що
    лежить поза знаком. Якщо модель насправді спирається на контекст,
    концептна голова цього не покаже - покажуть піксельні методи, і розбіжність
    між ними стане сигналом (розд. 3.9).
    """
    present = set(sign.zones())
    totals: dict[Zone, float] = {zone: 0.0 for zone in ZONES}
    for name, value in contributions.items():
        zone = ontology.concept_zones[name]
        if zone in present:
            totals[zone] += max(value, 0.0)
    total = sum(totals.values())
    values: dict[Zone, float | None] = {}
    for zone in ZONES:
        if zone not in present:
            values[zone] = None
        elif zone is Zone.CONTEXT:
            values[zone] = 0.0
        else:
            values[zone] = (totals[zone] / total) if total > 0 else 0.0
    return ZoneProjection(values)
@register
class ConceptBottleneck:
    """Внесок кожного нормативного концепту в логіт класу."""
    key = "cbm"
    level = ExplanationLevel.CONCEPT
    supports_contrast = True
    cost = CostClass.INSTANT
    @torch.no_grad()
    def explain(self, ctx: ExplainContext) -> Explanation:
        names = ctx.ontology.concept_names
        output = ctx.model(ctx.tensor)
        weights = ctx.model.concept_to_class.weight  # (C, K)
        probabilities = output.concept_probs[0]  # (K,)
        contribution = probabilities * weights[ctx.target_index]
        contrast_index = ctx.contrast_index
        if contrast_index is not None:
            # «Чому A, а не B» на рівні концептів: різниця ваг показує, які
            # саме властивості схиляють рішення до A проти B - і це та сама
            # точна декомпозиція, лише для різниці логітів.
            contribution = probabilities * (weights[ctx.target_index] - weights[contrast_index])
        probs = {name: float(probabilities[i]) for i, name in enumerate(names)}
        contributions = {name: float(contribution[i]) for i, name in enumerate(names)}
        bias = float(ctx.model.concept_to_class.bias[ctx.target_index])
        if contrast_index is not None:
            bias -= float(ctx.model.concept_to_class.bias[contrast_index])
        explanation = Explanation(
            explainer=self.key,
            level=self.level,
            payload=ConceptVector(probabilities=probs, contributions=contributions),
            zone_projection=zone_projection_from_contributions(
                contributions, ctx.ontology, ctx.sign
            ),
            model_id=ctx.model_id,
            head=ctx.head,
            target=ctx.target,
            contrast=ctx.contrast,
            params={"concepts": len(names)},
        )
        explanation.local_metrics = {
            # Декомпозиція точна, тож розрив має бути машинним нулем. Величина
            # зберігається як запобіжник: ненульове значення означало б, що
            # голову змінили, а пояснення цього не помітило.
            "decomposition_gap": float(
                abs(sum(contributions.values()) + bias - _target_logit(output, ctx))
            ),
            "concept_agreement": _agreement_with_ontology(probs, ctx),
        }
        return explanation
def _target_logit(output, ctx: ExplainContext) -> float:
    logits = output.concept_class_logits[0]
    value = float(logits[ctx.target_index])
    if ctx.contrast_index is not None:
        value -= float(logits[ctx.contrast_index])
    return value
def _agreement_with_ontology(probabilities: dict[str, float], ctx: ExplainContext) -> float:
    """Частка концептів, у яких модель згодна з ДСТУ для цільового класу.
    Низьке значення - сигнал для ExplDetector (розд. 5.2): модель називає
    клас, властивостей якого сама не бачить.
    """
    expected = ctx.ontology.concept_vector(ctx.target)
    names = ctx.ontology.concept_names
    predicted = np.array([probabilities[name] >= 0.5 for name in names], dtype=float)
    return float((predicted == np.array(expected)).mean())
