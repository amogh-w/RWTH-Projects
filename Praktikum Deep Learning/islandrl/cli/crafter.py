from dataclasses import dataclass


@dataclass
class CrafterArgs:
    area: tuple[int, int] = (64, 64)
    view: tuple[int, int] = (9, 9)
    size: tuple[int, int] = (64, 64)
