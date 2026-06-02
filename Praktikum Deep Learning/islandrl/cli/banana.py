from dataclasses import dataclass


@dataclass
class BananaArgs:
    """
    Banana-specific environment arguments.
    """

    size: int = 5
    """The size of the grid world. Hieght and width are the same value. Defaults to 5."""
