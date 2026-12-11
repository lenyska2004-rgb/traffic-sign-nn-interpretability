"""Мінімальна оклюзія (розд. 3.6.1).
Контрфактичний рівень відповідає на питання, якого не ставить жоден інший:
**що найменше треба змінити, щоб рішення стало іншим?** Карта атрибуції каже,
куди модель дивилася; контрфактуал каже, від чого рішення насправді залежить.
Це різні твердження, і друге сильніше: воно перевіряється експериментом, а не
довірою до методу.
Жадібний пошук: на кожному кроці перебираються всі ще не закриті суперпікселі,
закривається той, що найсильніше просуває рішення до цілі, і так доти, доки
клас не зміниться. Результат - маска й кількість пікселів у ній.
Чому жадібно, а не оптимально. Мінімальна множина сегментів, що перевертає
рішення, - задача покриття, NP-важка; при 50 сегментах точний перебір це 2⁵⁰
варіантів. Жадібний пошук дає **верхню оцінку** мінімальної площі за O(M²)
прямих проходів, і саме як верхню оцінку її й слід читати: «достатньо змінити
стільки», а не «менше неможливо».
Метод модельно-агностичний - потрібні лише прямі проходи, тож він працює там,
де градієнти недоступні або оманливі.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import Tensor
from app.explain import zones
from app.explain.baselines import make_baseline
from app.explain.counterfactual._render import to_image
from app.explain.engine import register
from app.explain.superpixels import build_segments, resize_segments, segment_masks
from app.explain.types import (
    CostClass,
    Counterfactual,
    ExplainContext,
    Explanation,
    ExplanationLevel,
)
DEFAULT_SEGMENTS = 50
#: Частка площі, понад яку пошук припиняється: «щоб змінити рішення, треба
#: закрити пів знака» - це вже не контрфактуал, а знищення входу.
DEFAULT_BUDGET = 0.5
#: Мінімальний приріст, що вважається прогресом - нижче цього пошук зупиняється.
PROGRESS_EPSILON = 1e-6
@register
class MinimalOcclusion:
    """Найменший набір суперпікселів, заміна яких змінює клас."""
    key = "counterfactual_occlusion"
    level = ExplanationLevel.COUNTERFACTUAL
    #: Контраст задає, **до якого** класу треба перевести рішення; без нього
    #: приймається будь-яка зміна класу.
    supports_contrast = True
    cost = CostClass.INTERACTIVE
    def explain(self, ctx: ExplainContext) -> Explanation:
        segment_count = int(ctx.param("segments", DEFAULT_SEGMENTS))
        budget = float(ctx.param("budget", DEFAULT_BUDGET))
        segments = build_segments(ctx.image, segment_count)
        count = int(segments.max()) + 1
        height, width = int(ctx.tensor.shape[-2]), int(ctx.tensor.shape[-1])
        masks = segment_masks(segments, count, (height, width), ctx.tensor.device)
        baseline = make_baseline(ctx.tensor, "blur")
        occluded, path, success = self._search(ctx, masks, baseline, count, budget)
        keep = self._keep_mask(masks, occluded, height, width, ctx.tensor.device)
        changed = (1.0 - keep)[0, 0].detach().cpu().numpy()
        composite = ctx.tensor * keep + baseline * (1 - keep)
        segment_map = resize_segments(segments, (height, width))
        pixels = int(sum(int((segment_map == index).sum()) for index in occluded))
        counterfactual = Counterfactual(
            kind="min_occlusion",
            image=self._to_image(composite),
            mask=changed > 0.5,
            success=success,
            target_class=ctx.contrast,
            minimality=pixels / float(height * width),
            probability_path=path,
        )
        explanation = Explanation(
            explainer=self.key,
            level=self.level,
            payload=counterfactual,
            # Проєкція будується по **масці зміни**: вона відповідає на питання
            # «у якій зоні знака лежить те, від чого залежало рішення», і тим
            # самим лишається порівнянною з картами атрибуції (розд. 3.1).
            zone_projection=zones.project(changed, ctx.zone_masks),
            model_id=ctx.model_id,
            head=ctx.head,
            target=ctx.target,
            contrast=ctx.contrast,
            params={"segments": count, "budget": budget},
        )
        explanation.local_metrics = {
            "success": float(success),
            "occluded_segments": float(len(occluded)),
            "occluded_pixels": float(pixels),
            "area_fraction": counterfactual.minimality,
        }
        return explanation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _search(
        self,
        ctx: ExplainContext,
        masks: Tensor,
        baseline: Tensor,
        count: int,
        budget: float,
    ) -> tuple[list[int], list[dict[str, float]], bool]:
        """Жадібне нарощування набору закритих сегментів."""
        height, width = int(ctx.tensor.shape[-2]), int(ctx.tensor.shape[-1])
        target = ctx.target_index
        contrast = ctx.contrast_index
        max_segments = max(1, int(budget * count))
        chosen: list[int] = []
        remaining = list(range(count))
        path: list[dict[str, float]] = []
        probabilities = self._probabilities(ctx, ctx.tensor)
        path.append(self._step_record(ctx, probabilities, 0))
        if self._flipped(probabilities, target, contrast):
            # Рішення вже й так не на цільовому класі - змінювати нічого.
            return chosen, path, True
        best_score = self._score(probabilities, target, contrast)[0]
        while remaining and len(chosen) < max_segments:
            candidates = torch.cat(
                [
                    ctx.tensor * keep + baseline * (1 - keep)
                    for keep in (
                        self._keep_mask(masks, [*chosen, index], height, width, ctx.tensor.device)
                        for index in remaining
                    )
                ],
                dim=0,
            )
            probs = self._probabilities(ctx, candidates)
            # Найкращий кандидат - той, що найсильніше збиває цільовий клас
            # (або, якщо ціль задана, найсильніше піднімає контрастний).
            scores = self._score(probs, target, contrast)
            best = int(torch.argmax(scores))
            # Зупинка, коли жоден кандидат уже нічого не змінює. Без неї
            # жадібний пошук продовжував би додавати сегменти, що не впливають
            # на рішення (наприклад, з контексту), і повернута маска
            # перестала б бути мінімальною - вона б відповідала на питання
            # «що ще можна закрити», а не «чого достатньо».
            if float(scores[best]) <= best_score + PROGRESS_EPSILON:
                return chosen, path, False
            best_score = float(scores[best])
            chosen.append(remaining.pop(best))
            step_probs = probs[best : best + 1]
            path.append(self._step_record(ctx, step_probs, len(chosen)))
            if self._flipped(step_probs, target, contrast):
                return chosen, path, True
        return chosen, path, False
    @staticmethod
    def _score(probabilities: Tensor, target: int, contrast: int | None) -> Tensor:
        """Наскільки стан просунувся до цілі. Більше - краще."""
        if contrast is not None:
            return probabilities[:, contrast] - probabilities[:, target]
        return -probabilities[:, target]
    @staticmethod
    def _keep_mask(
        masks: Tensor, occluded: list[int], height: int, width: int, device
    ) -> Tensor:
        keep = torch.ones((1, 1, height, width), device=device)
        for index in occluded:
            keep = keep * (1.0 - masks[index])
        return keep.clamp(0, 1)
    @staticmethod
    def _probabilities(ctx: ExplainContext, batch: Tensor) -> Tensor:
        logits = ctx.model.logits_for(batch, head=ctx.head.value)
        return torch.softmax(logits, dim=-1)
    @staticmethod
    def _flipped(probabilities: Tensor, target: int, contrast: int | None) -> bool:
        winner = int(torch.argmax(probabilities[0]))
        return winner == contrast if contrast is not None else winner != target
    @staticmethod
    def _step_record(ctx: ExplainContext, probabilities: Tensor, step: int) -> dict[str, float]:
        row = probabilities[0]
        record = {
            "step": float(step),
            "target": float(row[ctx.target_index]),
            "top": float(row.max()),
            "top_index": float(int(torch.argmax(row))),
        }
        if ctx.contrast_index is not None:
            record["contrast"] = float(row[ctx.contrast_index])
        return record
    @staticmethod
    def _to_image(tensor: Tensor) -> np.ndarray:
        return to_image(tensor)
