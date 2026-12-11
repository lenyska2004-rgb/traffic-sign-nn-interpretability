"""Інтервенції в концепти (розд. 3.5; оцінювання - розд. 4.5).
Тут концептне пояснення перестає бути описом і стає **перевіркою причинності**.
Питання не «які концепти корелюють із класом», а «якщо виправити помилковий
концепт, чи виправиться клас?». Відповідь можна отримати експериментом, бо
клас обчислюється з концептів явно.
Дві ролі:
* **інтерактивна** - користувач пересуває значення концепту в UI й бачить, як
  переїжджає розподіл класів (екран 4, розд. 12.2);
* **метрична** - *повнота інтервенцій*: частка випадків, де виправлення хибно
  розпізнаного концепту до нормативного значення виправляє й клас. Низька
  повнота означає, що вузьке місце протікає: клас береться не з концептів, а
  повз них.
"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import numpy as np
import torch
from app.core.ontology import Ontology
from app.explain.types import ExplainContext
@dataclass(frozen=True)
class InterventionResult:
    """Наслідок зміни концептів для одного зображення."""
    concepts: Mapping[str, float]  # що саме змінили
    before_class: str
    after_class: str
    before_probability: float
    after_probability: float
    target: str
    @property
    def changed(self) -> bool:
        return self.before_class != self.after_class
    @property
    def corrected(self) -> bool:
        """Інтервенція привела рішення до цільового класу."""
        return self.after_class == self.target and self.before_class != self.target
    def to_json(self) -> dict[str, object]:
        return {
            "concepts": dict(self.concepts),
            "before_class": self.before_class,
            "after_class": self.after_class,
            "before_probability": self.before_probability,
            "after_probability": self.after_probability,
            "changed": self.changed,
            "corrected": self.corrected,
        }
@torch.no_grad()
def intervene(
    ctx: ExplainContext, overrides: Mapping[str, float], *, target: str | None = None
) -> InterventionResult:
    """Замінює значення концептів і перераховує клас.
    Args:
        overrides: ``ім'я концепту → нове значення`` в [0, 1].
        target: клас, до якого мала б привести інтервенція; за замовчуванням
            ``ctx.target``.
    """
    ontology: Ontology = ctx.ontology
    unknown = set(overrides) - set(ontology.concept_names)
    if unknown:
        raise KeyError(f"невідомі концепти: {sorted(unknown)}")
    for name, value in overrides.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"значення концепту «{name}» має бути в [0, 1], отримано {value}"
            )
    by_index = {ontology.concept_index(name): value for name, value in overrides.items()}
    before = ctx.model(ctx.tensor).concept_class_logits
    after = ctx.model.intervene(ctx.tensor, by_index)
    before_probs = torch.softmax(before, dim=-1)[0]
    after_probs = torch.softmax(after, dim=-1)[0]
    before_index = int(before_probs.argmax())
    after_index = int(after_probs.argmax())
    return InterventionResult(
        concepts=dict(overrides),
        before_class=ontology.class_keys[before_index],
        after_class=ontology.class_keys[after_index],
        before_probability=float(before_probs[before_index]),
        after_probability=float(after_probs[after_index]),
        target=target or ctx.target,
    )
def repair_to_ontology(ctx: ExplainContext, *, target: str | None = None) -> InterventionResult:
    """Виставляє **всі** концепти на нормативні значення цільового класу.
    Найсильніша можлива інтервенція, і тому найінформативніша: якщо навіть
    вона не приводить до цільового класу, лінійний шар концепт → клас не
    відтворює онтологію, і концептне пояснення втрачає підстави.
    """
    key = target or ctx.target
    expected = ctx.ontology.concept_vector(key)
    overrides = dict(zip(ctx.ontology.concept_names, expected, strict=True))
    return intervene(ctx, overrides, target=key)
@torch.no_grad()
def mismatched_concepts(ctx: ExplainContext, *, threshold: float = 0.5) -> tuple[str, ...]:
    """Концепти, де модель розходиться з онтологією цільового класу.
    Саме їх має сенс виправляти в першу чергу - і саме вони є кандидатами на
    пояснення помилки («модель не побачила червоної облямівки»).
    """
    probabilities = ctx.model(ctx.tensor).concept_probs[0]
    expected = ctx.ontology.concept_vector(ctx.target)
    return tuple(
        name
        for index, name in enumerate(ctx.ontology.concept_names)
        if (float(probabilities[index]) >= threshold) != bool(expected[index])
    )
def repair_mismatched(ctx: ExplainContext, *, target: str | None = None) -> InterventionResult:
    """Виправляє лише ті концепти, які модель визначила всупереч онтології.
    М'якший варіант ``repair_to_ontology``: чіпає мінімум, тож ближчий до того,
    що зробила б людина в UI.
    """
    key = target or ctx.target
    expected = dict(zip(ctx.ontology.concept_names, ctx.ontology.concept_vector(key), strict=True))
    wrong = mismatched_concepts(ctx)
    if not wrong:
        return intervene(ctx, {}, target=key)
    return intervene(ctx, {name: expected[name] for name in wrong}, target=key)
# --------------------------------------------------------------------------- #
# Метрика повноти (розд. 4.5)
# --------------------------------------------------------------------------- #
@dataclass
class CompletenessReport:
    """Повнота інтервенцій по вибірці."""
    attempted: int
    corrected: int
    already_correct: int
    results: Sequence[InterventionResult] = ()
    @property
    def completeness(self) -> float:
        """Частка помилок, які виправляє приведення концептів до норми."""
        return self.corrected / self.attempted if self.attempted else 0.0
    def to_json(self) -> dict[str, object]:
        return {
            "attempted": self.attempted,
            "corrected": self.corrected,
            "already_correct": self.already_correct,
            "completeness": self.completeness,
        }
def intervention_completeness(
    contexts: Sequence[ExplainContext], *, keep_results: bool = False
) -> CompletenessReport:
    """Повнота інтервенцій (розд. 4.5) по набору зображень.
    Приклади, де модель і без втручання давала правильний клас, рахуються
    окремо й **не** входять у знаменник: вони нічого не кажуть про здатність
    інтервенції щось виправити.
    """
    attempted = 0
    corrected = 0
    already = 0
    results: list[InterventionResult] = []
    for ctx in contexts:
        result = repair_to_ontology(ctx)
        if result.before_class == result.target:
            already += 1
        else:
            attempted += 1
            corrected += int(result.corrected)
        if keep_results:
            results.append(result)
    return CompletenessReport(
        attempted=attempted,
        corrected=corrected,
        already_correct=already,
        results=tuple(results),
    )
@torch.no_grad()
def concept_sensitivity(
    ctx: ExplainContext, *, steps: int = 11
) -> dict[str, list[tuple[float, float]]]:
    """Як імовірність цільового класу залежить від кожного концепту окремо.
    Дані для «повзунків» на екрані концептів (розд. 12.2, екран 4): для
    кожного концепту - крива «значення → ймовірність цільового класу» за
    незмінних інших. Крута крива означає, що рішення справді тримається на
    цьому концепті; пласка - що концепт для цього класу декоративний.
    """
    grid = np.linspace(0.0, 1.0, steps)
    index_of = {name: ctx.ontology.concept_index(name) for name in ctx.ontology.concept_names}
    target_index = ctx.target_index
    out: dict[str, list[tuple[float, float]]] = {}
    for name, index in index_of.items():
        curve: list[tuple[float, float]] = []
        for value in grid:
            logits = ctx.model.intervene(ctx.tensor, {index: float(value)})
            probability = float(torch.softmax(logits, dim=-1)[0, target_index])
            curve.append((float(value), probability))
        out[name] = curve
    return out
