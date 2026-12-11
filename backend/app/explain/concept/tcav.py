"""TCAV - Testing with Concept Activation Vectors (розд. 3.5).
CBM (``cbm.py``) пояснює концептами голову, яку **збудовано** з концептів. Це
чесно, але тавтологічно: концепти там є, бо їх туди поклали. Цікавіше інше
питання - чи користується нормативними концептами ДСТУ «чорна скринька», тобто
звичайна класифікаційна голова, яку ніхто концептів не вчив.
TCAV відповідає так:
1. у просторі активацій шару (layer3/layer4) навчається лінійний класифікатор
   «є концепт / немає» - його нормаль і є **вектором концепту** (CAV);
2. міряється напрямна похідна логіта класу вздовж CAV;
3. TCAV-оцінка - частка прикладів класу, де ця похідна додатна.
Оцінка 0,9 означає: підсилити «червону облямівку» в активаціях майже завжди
підсилює цей клас, тобто модель неявно користується концептом.
**Статистична значущість обов'язкова.** Випадковий напрям у просторі високої
вимірності дає оцінку близько 0,5, але з великою дисперсією, тож окреме
значення 0,8 саме по собі нічого не доводить. Тому CAV порівнюється з
щонайменше 20 випадковими CAV за t-критерієм (розд. 3.5). Метод без цієї
перевірки регулярно «відкриває» концепти, яких немає.
Модуль навмисно **не** є плагіном реєстру: TCAV - глобальна властивість пари
«концепт × клас», а не пояснення конкретного зображення, і зонної проєкції в
нього немає. Контракт ``Explanation`` (розд. 3.1) описує per-image пояснення;
глобальні аналізи живуть окремо й мають власні ендпойнти ``/api/v1/global/*``.
"""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import SGDClassifier
from torch import Tensor, nn
#: Мінімум випадкових CAV за розд. 3.5.
DEFAULT_RANDOM_RUNS = 20
DEFAULT_SIGNIFICANCE = 0.05
class TcavError(ValueError):
    """TCAV порахувати неможливо."""
@dataclass(frozen=True)
class ConceptActivationVector:
    """Нормаль до гіперплощини «концепт присутній / відсутній»."""
    concept: str
    layer: str
    vector: np.ndarray
    accuracy: float
    held_out: int = 0
    @property
    def separable(self) -> bool:
        """Чи вдалося взагалі розділити приклади.
        Поріг **не** фіксований, і це принципово. На відкладеній вибірці з
        ``n`` прикладів точність випадкового класифікатора коливається навколо
        0,5 зі стандартною похибкою ``√(0,25/n)``: при n = 36 це 0,083, тож
        0,61 на чистому шумі - звичайна річ. Будь-яка стала на кшталт «0,6»
        або пропускала б шум при малих вибірках, або відкидала б справжні
        концепти при великих.
        Тому вимагається перевищення випадковості на дві стандартні похибки,
        і окремо - мінімум 0,6, щоб на дуже великих вибірках не проходили
        статистично значущі, але змістовно нікчемні напрями.
        """
        if self.held_out <= 0:
            return self.accuracy > 0.6
        standard_error = float(np.sqrt(0.25 / self.held_out))
        return self.accuracy > max(0.6, 0.5 + 2.0 * standard_error)
@dataclass(frozen=True)
class TcavResult:
    """Оцінка TCAV для пари «концепт × клас» зі статистикою значущості."""
    concept: str
    class_key: str
    layer: str
    score: float
    random_scores: tuple[float, ...]
    p_value: float
    cav_accuracy: float
    significance: float = DEFAULT_SIGNIFICANCE
    @property
    def significant(self) -> bool:
        """Чи відрізняється оцінка від випадкового напряму."""
        return self.p_value < self.significance
    @property
    def uses_concept(self) -> bool:
        """Модель неявно користується концептом: оцінка висока **і** значуща."""
        return self.significant and self.score > 0.5
    def to_json(self) -> dict[str, object]:
        return {
            "concept": self.concept,
            "class": self.class_key,
            "layer": self.layer,
            "score": self.score,
            "p_value": self.p_value,
            "significant": self.significant,
            "uses_concept": self.uses_concept,
            "cav_accuracy": self.cav_accuracy,
            "random_mean": float(np.mean(self.random_scores)) if self.random_scores else 0.0,
        }
# --------------------------------------------------------------------------- #
# Активації
# --------------------------------------------------------------------------- #
def collect_activations(model: nn.Module, layer: str, batch: Tensor) -> Tensor:
    """Активації шару, зведені до вектора на приклад (``(N, D)``)."""
    captured: list[Tensor] = []
    def hook(_module, _inputs, output: Tensor) -> None:
        captured.append(output.detach())
    handle = model.layer(layer).register_forward_hook(hook)
    try:
        with torch.no_grad():
            model.logits_for(batch)
    finally:
        handle.remove()
    if not captured:
        raise TcavError(f"шар «{layer}» не спрацював під час прямого проходу")
    activations = captured[0]
    return activations.flatten(1)
def train_cav(
    positive: Tensor | np.ndarray,
    negative: Tensor | np.ndarray,
    *,
    concept: str,
    layer: str,
    seed: int = 0,
) -> ConceptActivationVector:
    """Лінійний класифікатор між активаціями «з концептом» і «без».
    Використовується ``SGDClassifier`` із гінж-втратою - той самий лінійний
    SVM, що й в оригінальній роботі, але без квадратичної складності за
    кількістю прикладів.
    """
    pos = _as_matrix(positive)
    neg = _as_matrix(negative)
    if pos.shape[1] != neg.shape[1]:
        raise TcavError(
            f"розмірності активацій не збігаються: {pos.shape[1]} проти {neg.shape[1]}"
        )
    if len(pos) < 2 or len(neg) < 2:
        raise TcavError(
            f"для навчання CAV потрібно щонайменше по два приклади, "
            f"отримано {len(pos)} і {len(neg)}"
        )
    features = np.vstack([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    # Точність міряється на **відкладеній** частині. Навчальна точність тут
    # завела б в оману: у просторі активацій вимірність висока, а прикладів
    # мало, тож лінійний класифікатор розділяє навіть чистий шум. Саме на цю
    # пастку спирається перевірка ``separable``.
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(features))
    split = max(2, int(0.7 * len(features)))
    train, held_out = shuffled[:split], shuffled[split:]
    classifier = SGDClassifier(
        loss="hinge", alpha=0.01, max_iter=2000, tol=1e-4, random_state=seed
    )
    classifier.fit(features[train], labels[train])
    vector = np.asarray(classifier.coef_[0], dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    accuracy = (
        float(classifier.score(features[held_out], labels[held_out]))
        if held_out.size
        else float(classifier.score(features[train], labels[train]))
    )
    return ConceptActivationVector(
        concept=concept,
        layer=layer,
        vector=vector,
        accuracy=accuracy,
        held_out=int(held_out.size),
    )
# --------------------------------------------------------------------------- #
# Оцінка
# --------------------------------------------------------------------------- #
def directional_derivatives(
    model: nn.Module, layer: str, batch: Tensor, class_index: int, cav: np.ndarray
) -> np.ndarray:
    """Похідна логіта класу вздовж напряму концепту, для кожного прикладу."""
    captured: list[Tensor] = []
    def hook(_module, _inputs, output: Tensor) -> Tensor:
        output.retain_grad()
        captured.append(output)
        return output
    handle = model.layer(layer).register_forward_hook(hook)
    try:
        logits = model.logits_for(batch)
        score = logits[:, class_index].sum()
        model.zero_grad(set_to_none=True)
        score.backward()
    finally:
        handle.remove()
    if not captured or captured[0].grad is None:
        raise TcavError(f"не вдалося отримати градієнти на шарі «{layer}»")
    gradients = captured[0].grad.detach().flatten(1).cpu().numpy()
    return gradients @ cav
def tcav_score(
    model: nn.Module,
    layer: str,
    batch: Tensor,
    class_index: int,
    cav: np.ndarray,
) -> float:
    """Частка прикладів класу, де напрямна похідна додатна."""
    derivatives = directional_derivatives(model, layer, batch, class_index, cav)
    return float((derivatives > 0).mean())
def run_tcav(
    model: nn.Module,
    *,
    layer: str,
    batch: Tensor,
    class_index: int,
    class_key: str,
    concept: str,
    positive: Tensor | np.ndarray,
    negative: Tensor | np.ndarray,
    random_sets: Sequence[Tensor | np.ndarray],
    seed: int = 0,
    significance: float = DEFAULT_SIGNIFICANCE,
) -> TcavResult:
    """Повний TCAV із перевіркою значущості проти випадкових CAV.
    Args:
        positive: активації прикладів, де концепт присутній (відбір за
            онтологією - розд. 3.5).
        negative: активації прикладів, де його немає.
        random_sets: ≥ 21 набір **довільних** прикладів без спільної
            семантики. Сусідні набори утворюють пари, і кожна пара дає
            «випадковий концепт» - напрям, що не означає нічого.
    Як будується нульова гіпотеза - місце, де легко помилитись. Випадковий CAV
    має відокремлювати один довільний набір від іншого довільного. Якщо ж
    навчати його відокремлювати **справжні позитиви** від випадкового набору,
    вийде знову той самий напрям концепту: «випадкові» оцінки збігатимуться з
    реальною, p-значення дорівнюватиме одиниці, і жоден справжній концепт
    ніколи не буде визнаний значущим.
    Гіпотеза: оцінка TCAV для справжнього концепту не відрізняється від оцінок
    для випадкових напрямів. Двобічний t-критерій для однієї вибірки.
    """
    if len(random_sets) < DEFAULT_RANDOM_RUNS + 1:
        raise TcavError(
            f"для перевірки значущості потрібно щонайменше {DEFAULT_RANDOM_RUNS + 1} "
            f"випадкових наборів (вони утворюють {DEFAULT_RANDOM_RUNS} пар), "
            f"отримано {len(random_sets)}"
        )
    cav = train_cav(positive, negative, concept=concept, layer=layer, seed=seed)
    score = tcav_score(model, layer, batch, class_index, cav.vector)
    random_scores: list[float] = []
    for index in range(len(random_sets) - 1):
        random_cav = train_cav(
            random_sets[index],
            random_sets[index + 1],
            concept=f"{concept}::random{index}",
            layer=layer,
            seed=seed + index,
        )
        random_scores.append(tcav_score(model, layer, batch, class_index, random_cav.vector))
    p_value = _one_sample_p_value(score, random_scores)
    return TcavResult(
        concept=concept,
        class_key=class_key,
        layer=layer,
        score=score,
        random_scores=tuple(random_scores),
        p_value=p_value,
        cav_accuracy=cav.accuracy,
        significance=significance,
    )
def _one_sample_p_value(score: float, random_scores: Sequence[float]) -> float:
    """p-значення t-критерію «оцінка дорівнює середньому випадкових»."""
    values = np.asarray(random_scores, dtype=np.float64)
    if values.size < 2:
        return 1.0
    if float(values.std(ddof=1)) < 1e-12:
        # Випадкові напрями дали однакову оцінку. t-критерій тут не визначений;
        # відповідь бінарна й чесна: або збігається з ними, або ні.
        return 1.0 if abs(score - float(values.mean())) < 1e-12 else 0.0
    statistic = stats.ttest_1samp(values, popmean=score)
    return float(statistic.pvalue)
def _as_matrix(values: Tensor | np.ndarray) -> np.ndarray:
    array = (
        values.detach().cpu().numpy() if isinstance(values, Tensor) else np.asarray(values)
    )
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2:
        raise TcavError(f"активації мають бути (N, D), отримано {array.shape}")
    return array
