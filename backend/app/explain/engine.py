"""Реєстр пояснювачів і їх виконання (розд. 3.1, 3.12).
Пояснювач додається одним файлом-плагіном у ``app/explain/<рівень>/`` і
позначається декоратором ``@register``. Далі він автоматично з'являється в
``GET /api/v1/explainers``, у порівнянні методів, у консенсусі, в оцінюванні
та в UI - жодних змін у решті коду не потрібно.
Engine відповідає за три речі, яких не має робити кожен метод окремо:
дисципліну контракту (зонна проєкція обов'язкова й коректна), вимірювання часу
та ключ кешу.
"""
from __future__ import annotations
import hashlib
import importlib
import json
import pkgutil
import time
from collections.abc import Iterable, Mapping
from typing import Any, TypeVar
import numpy as np
from app.explain.types import (
    ZONES,
    CostClass,
    ExplainContext,
    Explainer,
    Explanation,
    ExplanationLevel,
)
E = TypeVar("E", bound=Explainer)
#: Пакети, у яких engine шукає плагіни при автозавантаженні.
PLUGIN_PACKAGES: tuple[str, ...] = (
    "app.explain.pixel",
    "app.explain.zonal",
    "app.explain.concept",
    "app.explain.counterfactual",
    "app.explain.example",
    "app.explain.global_",
)
class ExplainerRegistry:
    """Реєстр пояснювачів за ключем."""
    def __init__(self) -> None:
        self._explainers: dict[str, Explainer] = {}
        self._loaded = False
    # ------------------------------------------------------------------ #
    def register(self, explainer: E) -> E:
        """Реєструє пояснювач. Використовується як декоратор класу-плагіна."""
        instance = explainer() if isinstance(explainer, type) else explainer
        key = instance.key
        if not key:
            raise ValueError(f"{type(instance).__name__}: порожній ключ пояснювача")
        if key in self._explainers and type(self._explainers[key]) is not type(instance):
            raise ValueError(
                f"ключ пояснювача «{key}» уже зайнятий класом "
                f"{type(self._explainers[key]).__name__}"
            )
        if not isinstance(instance, Explainer):
            raise TypeError(f"«{key}» не реалізує протокол Explainer")
        self._explainers[key] = instance
        return explainer
    def discover(self) -> None:
        """Імпортує всі модулі-плагіни, щоб спрацювали декоратори ``@register``."""
        if self._loaded:
            return
        self._loaded = True
        for package_name in PLUGIN_PACKAGES:
            try:
                package = importlib.import_module(package_name)
            except ModuleNotFoundError:
                continue
            for module in pkgutil.iter_modules(package.__path__):
                if module.name.startswith("_"):
                    continue
                importlib.import_module(f"{package_name}.{module.name}")
    # ------------------------------------------------------------------ #
    def get(self, key: str) -> Explainer:
        self.discover()
        try:
            return self._explainers[key]
        except KeyError:
            known = ", ".join(sorted(self._explainers)) or "жодного"
            raise KeyError(f"невідомий пояснювач «{key}»; зареєстровані: {known}") from None
    def all(
        self,
        *,
        level: ExplanationLevel | None = None,
        cost: CostClass | Iterable[CostClass] | None = None,
        contrastive: bool | None = None,
    ) -> tuple[Explainer, ...]:
        """Пояснювачі з фільтрами - основа порівняння методів і консенсусу."""
        self.discover()
        costs = {cost} if isinstance(cost, CostClass) else (set(cost) if cost else None)
        out = [
            e
            for e in self._explainers.values()
            if (level is None or e.level is level)
            and (costs is None or e.cost in costs)
            and (contrastive is None or e.supports_contrast == contrastive)
        ]
        return tuple(sorted(out, key=lambda e: e.key))
    def keys(self) -> tuple[str, ...]:
        self.discover()
        return tuple(sorted(self._explainers))
    def __contains__(self, key: str) -> bool:
        self.discover()
        return key in self._explainers
    def __len__(self) -> int:
        self.discover()
        return len(self._explainers)
#: Глобальний реєстр процесу.
registry = ExplainerRegistry()
def register[T: Explainer](explainer: T) -> T:
    """Декоратор реєстрації плагіна."""
    return registry.register(explainer)
# --------------------------------------------------------------------------- #
# Виконання
# --------------------------------------------------------------------------- #
class ContractError(RuntimeError):
    """Пояснювач порушив контракт ``Explanation`` (розд. 3.1)."""
def run(key: str, ctx: ExplainContext) -> Explanation:
    """Виконує пояснювач і перевіряє контракт результату.
    Перевірка тут, а не в кожному методі: зонна проєкція - єдине, на чому
    тримається порівнянність методів, тож порушення має падати гучно, а не
    тихо спотворювати консенсус і OZA.
    """
    explainer = registry.get(key)
    if ctx.contrast is not None and not explainer.supports_contrast:
        raise ContractError(
            f"пояснювач «{key}» не підтримує контрастивних пояснень, "
            f"але передано контрастний клас «{ctx.contrast}»"
        )
    started = time.perf_counter()
    explanation = explainer.explain(ctx)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    _validate(explanation, explainer, ctx)
    if not explanation.compute_ms:
        explanation.compute_ms = elapsed_ms
    return explanation
def _validate(explanation: Explanation, explainer: Explainer, ctx: ExplainContext) -> None:
    if explanation.explainer != explainer.key:
        raise ContractError(
            f"пояснювач «{explainer.key}» повернув результат із чужим ключем "
            f"«{explanation.explainer}»"
        )
    if explanation.level is not explainer.level:
        raise ContractError(
            f"«{explainer.key}»: рівень результату {explanation.level.value} не збігається "
            f"з оголошеним {explainer.level.value}"
        )
    projection = explanation.zone_projection
    expected_zones = set(ctx.sign.zones())
    for zone in ZONES:
        value = projection[zone]
        if zone in expected_zones and value is None:
            raise ContractError(
                f"«{explainer.key}»: зона «{zone.uk}» наявна в класі «{ctx.target}», "
                f"але відсутня в зонній проєкції"
            )
        if zone not in expected_zones and value is not None:
            raise ContractError(
                f"«{explainer.key}»: зона «{zone.uk}» відсутня в класі «{ctx.target}», "
                f"але має значення {value}"
            )
        if value is not None and not (0.0 <= value <= 1.0 + 1e-5):
            raise ContractError(
                f"«{explainer.key}»: частка атрибуції в зоні «{zone.uk}» поза межами "
                f"[0, 1]: {value}"
            )
    total = sum(projection.present.values())
    # Нуль - легальний вироджений випадок: додатної атрибуції немає зовсім.
    if total > 1e-5 and abs(total - 1.0) > 1e-3:
        raise ContractError(
            f"«{explainer.key}»: сума зонної проєкції {total:.4f}, очікувалось 1.0"
        )
# --------------------------------------------------------------------------- #
# Ключ кешу (розд. 3.12)
# --------------------------------------------------------------------------- #
def image_digest(image: np.ndarray) -> str:
    """SHA-256 від сирих пікселів - стабільний ідентифікатор зображення."""
    array = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()
def cache_key(key: str, ctx: ExplainContext, *, image_sha: str | None = None) -> str:
    """Ключ кешу пояснення.
    Складові за розд. 3.12: зображення + модель + голова + метод + параметри +
    цільовий і контрастний клас. Додано шар і концепт - без них CAM з layer2 і
    layer4 ділили б один запис.
    """
    payload: Mapping[str, Any] = {
        "image": image_sha or image_digest(ctx.image),
        "model": ctx.model_id,
        "head": ctx.head.value,
        "explainer": key,
        "layer": ctx.layer,
        "target": ctx.target,
        "contrast": ctx.contrast,
        "concept": ctx.concept,
        "params": _canonical(ctx.params),
        "seed": ctx.seed,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
def _canonical(params: Mapping[str, Any]) -> Any:
    """Приводить параметри до форми, придатної для стабільного хешування."""
    if isinstance(params, Mapping):
        return {str(k): _canonical(v) for k, v in sorted(params.items(), key=lambda kv: str(kv[0]))}
    if isinstance(params, (list, tuple)):
        return [_canonical(v) for v in params]
    if isinstance(params, np.ndarray):
        return params.tolist()
    if isinstance(params, (str, int, float, bool)) or params is None:
        return params
    return str(params)


