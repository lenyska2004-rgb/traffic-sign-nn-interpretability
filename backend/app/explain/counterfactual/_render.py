"""Перетворення тензора моделі назад у зображення.
Файл починається з підкреслення - реєстр плагінів його не імпортує.
Контрфактуал живе у просторі **нормалізованого** входу: саме там працює
оптимізація і саме там складається композит із фоном. Але показати людині
треба знак, а не тензор, і множення нормалізованого масиву на 255 дає
кольорове сміття - від'ємні значення обрізаються в нуль, а решта розтягується
довільно. Помітно це лише через API: у тестах контекст будується без
нормалізації ImageNet, тож там та сама помилка виглядає як правильна картинка.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import Tensor
from app.models.tsnet import IMAGENET_MEAN, IMAGENET_STD
def to_image(tensor: Tensor) -> np.ndarray:
    """Нормалізований тензор ``(1, 3, H, W)`` → RGB ``(H, W, 3)`` uint8.
    Нормалізацію знімаємо явно. Якщо тензор нормалізації не проходив (так
    роблять синтетичні контексти в тестах), відновлення все одно коректне:
    зворотне перетворення застосовується до тих значень, які є, а
    ``clip`` утримує результат у межах діапазону.
    """
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    denormalised = tensor[0].detach() * std + mean
    array = denormalised.permute(1, 2, 0).cpu().float().numpy()
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)
