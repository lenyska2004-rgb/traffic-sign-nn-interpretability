"""CAM для окремого концепту (розд. 3.5).
Відповідає на питання, якого не ставить жоден інший рівень: **де саме** модель
побачила «трикутник», «червону облямівку» чи «цифри».
Це прямий спосіб упіймати правильну відповідь із неправильних підстав. Модель
може впевнено визначати концепт ``border:red`` і при цьому дивитися на червону
машину за знаком; класифікаційна точність цього не покаже, концептна точність
теж - покаже лише карта концепту, зіставлена з нормативною зоною цього
концепту (``ontology.concept_zones``).
"""
from __future__ import annotations
import numpy as np
from pytorch_grad_cam import HiResCAM, LayerCAM
from torch import Tensor, nn
from app.explain import zones
from app.explain.engine import register
from app.explain.types import (
    CostClass,
    ExplainContext,
    Explanation,
    ExplanationLevel,
    PixelMap,
)
class _ConceptHead(nn.Module):
    """Вихід моделі, зведений до логіта одного концепту."""
    def __init__(self, model: nn.Module, concept_index: int) -> None:
        super().__init__()
        self.model = model
        self.concept_index = concept_index
    def forward(self, x: Tensor) -> Tensor:
        return self.model(x).concept_logits[:, self.concept_index].unsqueeze(1)
class _Target:
    def __call__(self, model_output: Tensor) -> Tensor:
        return model_output[0]
class ConceptCamBase:
    """Спільна основа карт концептів."""
    key = ""
    level = ExplanationLevel.CONCEPT
    #: Контраст між класами тут не визначений: ціль - логіт концепту, а не класу.
    supports_contrast = False
    cost = CostClass.INSTANT
    cam_class = HiResCAM
    default_layer = "layer4"
    def explain(self, ctx: ExplainContext) -> Explanation:
        if ctx.concept is None:
            raise ValueError(
                f"«{self.key}» пояснює конкретний концепт - у контексті бракує поля concept; "
                f"доступні: {', '.join(ctx.ontology.concept_names)}"
            )
        concept_index = ctx.ontology.concept_index(ctx.concept)
        layer_name = ctx.layer or self.default_layer
        target_layer = ctx.model.layer(layer_name)
        wrapper = _ConceptHead(ctx.model, concept_index)
        with self.cam_class(model=wrapper, target_layers=[target_layer]) as cam:
            grayscale = cam(input_tensor=ctx.tensor, targets=[_Target()])
        attribution = np.asarray(grayscale[0], dtype=np.float32)
        projection = zones.project(attribution, ctx.zone_masks)
        expected_zone = ctx.ontology.concept_zones[ctx.concept]
        explanation = Explanation(
            explainer=self.key,
            level=self.level,
            payload=PixelMap(attribution),
            zone_projection=projection,
            model_id=ctx.model_id,
            head=ctx.head,
            target=ctx.target,
            concept=ctx.concept,
            layer=layer_name,
            params={"layer": layer_name, "concept": ctx.concept},
        )
        share = projection[expected_zone]
        explanation.local_metrics = {
            # Чи шукає модель концепт там, де його розміщує стандарт. Аналог
            # OZA, але для концепту, а не для пари класів.
            "expected_zone_share": float(share) if share is not None else 0.0,
            "energy_in_mask": projection.in_sign,
        }
        return explanation
@register
class ConceptHiResCam(ConceptCamBase):
    key = "concept_cam"
    cam_class = HiResCAM
@register
class ConceptLayerCam(ConceptCamBase):
    key = "concept_layer_cam"
    cam_class = LayerCAM
