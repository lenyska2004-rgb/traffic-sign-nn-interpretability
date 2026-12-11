"""Консенсус і розбіжність методів (розд. 3.9).
    C = Σ_m w_m · rank_norm(A_m)
Три рішення, закладені у формулу, і кожне з них - відповідь на конкретну
хибу простого усереднення карт:
1. **Ранги, не значення.** Сирі величини різних методів непорівнянні за
   масштабом, тож середнє по них визначав би метод із найбільшими числами.
2. **Вага - локальна вірність, не константа.** ``w_m`` береться з Deletion AUC
   **на цьому зображенні** (розд. 4.1): метод, що добре пояснює один знак,
   може провалитись на іншому, і середня по датасету вага цього не побачить.
   Саме в цьому суть гіпотези H7.
3. **Провалений sanity check - вага рівно нуль.** Метод, чия карта майже не
   змінюється після рандомізації ваг моделі (розд. 4.4), не пояснює модель
   узагалі; усереднювати його з рештою означало б розбавляти сигнал шумом.
Поряд із консенсусом завжди рахується **карта розбіжності** - стандартне
відхилення нормованих рангів по методах. Вона не прикрашає результат, а
показує, де саме методи не домовились, і в UI йде поруч, а не замість.
"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import numpy as np
from app.evaluation import faithfulness as faith
from app.evaluation.agreement import (
    AgreementMatrix,
    agreement_matrix,
    align,
    rank_normalise,
    zone_agreement_matrix,
)
from app.explain.types import (
    ExplainContext,
    Explanation,
    ExplanationLevel,
    ZoneProjection,
)
from app.explain.zones import project
class ConsensusUndefined(ValueError):
    """Консенсус побудувати неможливо - і це відповідь, а не збій."""
@dataclass
class ConsensusResult:
    """Карта консенсусу, карта розбіжності й усе, що пояснює, як вони вийшли."""
    consensus: np.ndarray  # (H, W) у [0, 1]
    disagreement: np.ndarray  # (H, W) - σ нормованих рангів по методах
    zone_projection: ZoneProjection
    weights: Mapping[str, float]  # нормовані ваги, сума = 1
    raw_faithfulness: Mapping[str, float]  # до нормування й обнулення
    excluded: Mapping[str, str]  # метод → причина виключення
    agreement: AgreementMatrix | None = None
    zone_agreement: AgreementMatrix | None = None
    methods: Sequence[str] = field(default_factory=tuple)
    @property
    def mean_disagreement(self) -> float:
        """Наскільки методи розходяться загалом - ознака для ExplDetector (розд. 5.2)."""
        return float(self.disagreement.mean())
    @property
    def max_disagreement(self) -> float:
        return float(self.disagreement.max())
    def to_json(self) -> dict[str, object]:
        return {
            "methods": list(self.methods),
            "weights": dict(self.weights),
            "raw_faithfulness": dict(self.raw_faithfulness),
            "excluded": dict(self.excluded),
            "zone_projection": self.zone_projection.to_json(),
            "mean_disagreement": self.mean_disagreement,
            "max_disagreement": self.max_disagreement,
            "agreement": self.agreement.to_json() if self.agreement else None,
        }
# --------------------------------------------------------------------------- #
def faithfulness_weights(
    ctx: ExplainContext,
    explanations: Sequence[Explanation],
    *,
    sanity: Mapping[str, bool] | None = None,
    steps: int = 20,
) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    """Ваги методів для консенсусу.
    Returns:
        ``(нормовані ваги, сира локальна вірність, виключені з причинами)``.
        Сира вірність повертається окремо, щоб UI міг показати, *чому* метод
        отримав саме таку вагу, а не лише підсумок.
    """
    raw: dict[str, float] = {}
    excluded: dict[str, str] = {}
    for explanation in explanations:
        key = explanation.explainer
        if sanity is not None and not sanity.get(key, True):
            excluded[key] = "не пройшов sanity checks (розд. 4.4)"
            raw[key] = 0.0
            continue
        attribution = explanation.payload.data
        if not np.any(attribution > 0):
            # Вироджена карта: ранжувати нічого, і deletion дав би сталу криву.
            excluded[key] = "карта не містить додатної атрибуції"
            raw[key] = 0.0
            continue
        raw[key] = faith.local_faithfulness(ctx, attribution, steps=steps)
    total = sum(raw.values())
    if total <= 0:
        raise ConsensusUndefined(
            "жоден метод не отримав додатної ваги: "
            + (
                "; ".join(f"{k} - {v}" for k, v in excluded.items())
                or "локальна вірність усіх методів нульова"
            )
        )
    weights = {key: value / total for key, value in raw.items()}
    return weights, raw, excluded
def consensus(
    ctx: ExplainContext,
    explanations: Sequence[Explanation],
    *,
    sanity: Mapping[str, bool] | None = None,
    weights: Mapping[str, float] | None = None,
    steps: int = 20,
    with_matrices: bool = True,
) -> ConsensusResult:
    """Карта консенсусу й карта розбіжності для набору піксельних пояснень.
    Args:
        explanations: пояснення **піксельного** рівня для того самого рішення.
        sanity: ``метод → чи пройшов``; методи, що не пройшли, дістають вагу 0.
        weights: готові ваги (для відтворення збереженого прогону); якщо не
            задані - рахуються з локальної вірності.
    Raises:
        ConsensusUndefined: менше двох придатних методів або всі ваги нульові.
            Консенсус одного методу - це просто той метод, і видавати його за
            консенсус було б підміною.
    """
    pixel = [e for e in explanations if e.level is ExplanationLevel.PIXEL]
    if len(pixel) < 2:
        raise ConsensusUndefined(
            f"для консенсусу потрібно щонайменше два піксельні методи, є {len(pixel)}"
        )
    keys = [e.explainer for e in pixel]
    duplicates = {k for k in keys if keys.count(k) > 1}
    if duplicates:
        raise ConsensusUndefined(f"методи повторюються: {sorted(duplicates)}")
    if weights is None:
        weights, raw, excluded = faithfulness_weights(
            ctx, pixel, sanity=sanity, steps=steps
        )
    else:
        raw, excluded = dict(weights), {}
        total = sum(weights.values())
        if total <= 0:
            raise ConsensusUndefined("сума заданих ваг не додатна")
        weights = {k: v / total for k, v in weights.items()}
    aligned = align([e.payload.data for e in pixel])
    ranked = {key: rank_normalise(m) for key, m in zip(keys, aligned, strict=True)}
    shape = aligned[0].shape
    consensus_map = np.zeros(shape, dtype=np.float64)
    for key, ranks in ranked.items():
        # Кожна карта спершу зводиться до розподілу (сума = 1), і лише потім
        # зважується. Без цього змішувались би не *твердження* методів, а
        # їхні сумарні маси: метод, що розмазав атрибуцію по великій зоні,
        # перемагав би метод, який вказав на маленьку, просто за площею, і
        # зонна проєкція консенсусу перестала б відповідати вагам.
        # Після нормування проєкція консенсусу = зважене середнє проєкцій.
        total = float(ranks.sum())
        if total <= 0:
            continue
        consensus_map += weights.get(key, 0.0) * (ranks / total)
    # Розбіжність міряється по ВСІХ методах, з однаковою вагою: питання «де
    # методи не домовились» не залежить від того, кому ми більше віримо.
    stacked = np.stack(list(ranked.values()))
    disagreement = stacked.std(axis=0)
    agreement = zones_agreement = None
    if with_matrices:
        agreement = agreement_matrix(dict(zip(keys, aligned, strict=True)))
        zones_agreement = zone_agreement_matrix(
            {e.explainer: e.zone_projection for e in pixel}
        )
    return ConsensusResult(
        consensus=consensus_map.astype(np.float32),
        disagreement=disagreement.astype(np.float32),
        zone_projection=project(consensus_map, ctx.zone_masks),
        weights=weights,
        raw_faithfulness=raw,
        excluded=excluded,
        agreement=agreement,
        zone_agreement=zones_agreement,
        methods=tuple(keys),
    )
