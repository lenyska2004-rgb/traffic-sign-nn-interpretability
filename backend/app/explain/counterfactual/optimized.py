"""Оптимізаційний контрфактуал у межах зони (розд. 3.6.2).
Шукається збурення δ, що мінімізує
    CE(f(x + M_z ⊙ δ), b) + λ₁·‖δ‖₁ + λ₂·TV(δ),
де ``M_z`` - маска **дозволеної зони**.
Обмеження зоною - не технічна деталь, а власне зміст методу. Без нього вийшла б
звичайна змагальна атака: δ розповзеться по всьому кадру, зачепить фон і
контекст, і відповість на питання «чи можна обдурити модель» (можна, завжди),
а не на питання, заради якого все будується, - **«що треба змінити саме в
піктограмі, щоб модель побачила 80 замість 60»**. Прив'язка до нормативної
зони робить відповідь семантичною.
Роль доданків:
* ``CE`` - веде рішення до цільового класу ``b``;
* ``λ₁‖δ‖₁`` - тисне на розрідженість: змін має бути мало;
* ``λ₂·TV(δ)`` - повна варіація, тисне на **зв'язність**. Без неї δ вироджується
  в розсипаний по зоні піксельний шум: формально мінімальний, візуально
  безглуздий, людині показати нічого.
Ранній вихід при зміні класу (розд. 3.6.2) - навмисна межа: потрібне
*найменше* збурення, що вже працює, а не найвпевненіше.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from app.explain import zones
from app.explain.counterfactual._render import to_image
from app.explain.engine import register
from app.explain.types import (
    CostClass,
    Counterfactual,
    ExplainContext,
    Explanation,
    ExplanationLevel,
    Zone,
)
DEFAULT_STEPS = 200
DEFAULT_LR = 0.02
DEFAULT_L1 = 0.05  # у нормованій шкалі: середня магнітуда δ по зоні
DEFAULT_TV = 0.05
def total_variation(delta: Tensor) -> Tensor:
    """Повна варіація - сума модулів сусідніх різниць.
    Штрафує «рвані» збурення й заохочує суцільні плями, які можна показати
    людині як зміну *елемента* знака, а не як шум.
    """
    horizontal = (delta[..., :, 1:] - delta[..., :, :-1]).abs().sum()
    vertical = (delta[..., 1:, :] - delta[..., :-1, :]).abs().sum()
    return horizontal + vertical
@register
class OptimisedCounterfactual:
    """Мінімальне зв'язне збурення в межах однієї зони."""
    key = "counterfactual_optimized"
    level = ExplanationLevel.COUNTERFACTUAL
    supports_contrast = True
    cost = CostClass.BACKGROUND
    def explain(self, ctx: ExplainContext) -> Explanation:
        if ctx.contrast is None:
            raise ValueError(
                f"«{self.key}» шукає збурення ДО конкретного класу - у контексті "
                f"бракує контрастного класу"
            )
        zone = self._zone(ctx)
        steps = int(ctx.param("steps", DEFAULT_STEPS))
        lr = float(ctx.param("lr", DEFAULT_LR))
        l1 = float(ctx.param("l1", DEFAULT_L1))
        tv = float(ctx.param("tv", DEFAULT_TV))
        # Ранній вихід можна вимкнути, щоб побачити повну траєкторію
        # оптимізації або порівняти вплив λ за однакової кількості кроків:
        # інакше сильніший штраф просто довше йде до цілі, і порівняння
        # норм вимірює момент зупинки, а не розрідженість.
        early_exit = bool(ctx.param("early_exit", True))
        allowed = self._zone_mask(ctx, zone)
        if float(allowed.sum()) == 0:
            raise ValueError(f"зона «{zone.uk}» порожня на цьому зображенні")
        delta, path, success, used_steps = self._optimise(
            ctx, allowed, steps=steps, lr=lr, l1=l1, tv=tv, early_exit=early_exit
        )
        perturbed = (ctx.tensor + allowed * delta).clamp(0.0, 1.0)
        change = (allowed * delta)[0].abs().sum(dim=0).detach().cpu().numpy()
        counterfactual = Counterfactual(
            kind="optimized",
            image=self._to_image(perturbed),
            mask=change > (change.max() * 0.1 if change.max() > 0 else np.inf),
            success=success,
            target_class=ctx.contrast,
            minimality=float(delta.abs().mean().item()),
            probability_path=path,
        )
        explanation = Explanation(
            explainer=self.key,
            level=self.level,
            payload=counterfactual,
            # Проєкція по магнітуді збурення. Вона зосереджена в дозволеній
            # зоні за побудовою - і це сама по собі корисна перевірка, що
            # обмеження справді діє.
            zone_projection=zones.project(change, ctx.zone_masks),
            model_id=ctx.model_id,
            head=ctx.head,
            target=ctx.target,
            contrast=ctx.contrast,
            params={
                "zone": zone.value,
                "steps": steps,
                "l1": l1,
                "tv": tv,
                "early_exit": early_exit,
            },
        )
        explanation.local_metrics = {
            "success": float(success),
            "steps_used": float(used_steps),
            "l1_norm": float(delta.abs().sum().item()),
            "mean_abs_delta": counterfactual.minimality,
        }
        return explanation
    # ------------------------------------------------------------------ #
    def _optimise(
        self,
        ctx: ExplainContext,
        allowed: Tensor,
        *,
        steps: int,
        lr: float,
        l1: float,
        tv: float,
        early_exit: bool = True,
    ) -> tuple[Tensor, list[dict[str, float]], bool, int]:
        target_index = ctx.contrast_index
        assert target_index is not None
        label = torch.tensor([target_index], device=ctx.tensor.device)
        allowed_elements = float(allowed.sum().item()) * ctx.tensor.shape[1]
        allowed_elements = max(allowed_elements, 1.0)
        delta = torch.zeros_like(ctx.tensor, requires_grad=True)
        optimiser = torch.optim.Adam([delta], lr=lr)
        path: list[dict[str, float]] = []
        best = delta.detach().clone()
        success = False
        used = 0
        for step in range(steps):
            used = step + 1
            optimiser.zero_grad()
            perturbed = (ctx.tensor + allowed * delta).clamp(0.0, 1.0)
            logits = ctx.model.logits_for(perturbed, head=ctx.head.value)
            # Обидва штрафи нормуються на кількість дозволених елементів.
            # Розд. 3.6.2 записує їх як суми, але тоді їхня величина залежить
            # від площі зони: у піктограмі (256 px) та сама λ₁ тисне вдесятеро
            # слабше, ніж у контексті, і δ там просто зникає. Після нормування
            # λ₁ означає «середня по зоні магнітуда» і працює однаково для
            # будь-якої зони - інакше кожну зону довелося б калібрувати окремо.
            masked = allowed * delta
            loss = (
                F.cross_entropy(logits, label)
                + l1 * masked.abs().sum() / allowed_elements
                + tv * total_variation(masked) / allowed_elements
            )
            loss.backward()
            optimiser.step()
            with torch.no_grad():
                probabilities = torch.softmax(logits, dim=-1)[0]
                path.append(
                    {
                        "step": float(step),
                        "target": float(probabilities[ctx.target_index]),
                        "contrast": float(probabilities[target_index]),
                        "loss": float(loss.item()),
                    }
                )
                best = delta.detach().clone()
                if int(torch.argmax(probabilities)) == target_index:
                    success = True
                    if early_exit:
                        # Потрібне найменше збурення, що вже працює, а не
                        # найвпевненіше (розд. 3.6.2).
                        break
        return best, path, success, used
    def _zone(self, ctx: ExplainContext) -> Zone:
        """Дозволена зона: явно задана або виведена з онтології.
        За замовчуванням береться **очікувана розрізнювальна зона** пари
        класів (розд. 4.2): саме там стандарт розміщує різницю між ними, тож
        це найзмістовніше місце, де шукати контрфактуал.
        """
        requested = ctx.param("zone")
        if requested is not None:
            zone = Zone(requested) if not isinstance(requested, Zone) else requested
            if ctx.zone_masks[zone] is None:
                raise ValueError(f"зона «{zone.uk}» відсутня на цьому зображенні")
            return zone
        expected = ctx.ontology.expected_zone(ctx.target, ctx.contrast)
        if expected is not None and ctx.zone_masks[expected] is not None:
            return expected
        return Zone.PICTOGRAM
    @staticmethod
    def _zone_mask(ctx: ExplainContext, zone: Zone) -> Tensor:
        height, width = int(ctx.tensor.shape[-2]), int(ctx.tensor.shape[-1])
        masks = ctx.zone_masks.resized_to((height, width))
        array = masks[zone]
        if array is None:
            raise ValueError(f"зона «{zone.uk}» відсутня на цьому зображенні")
        return (
            torch.from_numpy(array.astype(np.float32))
            .to(ctx.tensor.device)
            .view(1, 1, height, width)
        )
    @staticmethod
    def _to_image(tensor: Tensor) -> np.ndarray:
        return to_image(tensor)
