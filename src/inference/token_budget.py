"""Qwen2.5-VL image grids and per-video token matching."""

from dataclasses import dataclass
from math import ceil, floor

from src.preprocessing import NUM_FRAMES

FACTOR = 28  # patch_size 14 × spatial merge 2
MATCH_TOLERANCE = 0.05


@dataclass(frozen=True)
class Budget:
    full: int = 112
    crop: int = 28

    def __post_init__(self):
        if any(type(limit) is not int or limit < 4 for limit in (self.full, self.crop)):
            raise ValueError("Use integer token caps of at least 4 per image")


def grid_sizes(size: tuple[int, int]):
    """Enumerate grids reachable by uniform scaling and rounding each side to 28."""
    width, height = size
    ratio = height / width
    for x in range(1, width // FACTOR + 1):
        # The two rounding intervals must intersect at a common scale.
        low = max(1, floor((x - 0.5) * ratio - 0.5) + 1)
        high = min(height // FACTOR, ceil((x + 0.5) * ratio + 0.5) - 1)
        for y in range(low, high + 1):
            if x * y >= 4:
                yield x, y


def capped_size(size: tuple[int, int], cap: int) -> tuple[int, int]:
    candidates = [(x, y) for x, y in grid_sizes(size) if x * y <= cap]
    if not candidates:
        raise ValueError(f"No valid 28-pixel grid for {size} with cap {cap}")
    x, y = max(candidates, key=lambda pair: pair[0] * pair[1])
    return x * FACTOR, y * FACTOR


def match_size(
    source: tuple[int, int], base: tuple[int, int], b_tokens: int
) -> tuple[int, int] | None:
    """Find the nearest feasible C′ grid above A, bounded by the source pixels."""
    if b_tokens <= 0:
        raise ValueError("B token target must be positive")
    candidates = []
    for x, y in grid_sizes(source):
        size = (x * FACTOR, y * FACTOR)
        if size[0] < base[0] or size[1] < base[1] or size == base:
            continue
        gap = abs(NUM_FRAMES * x * y - b_tokens)
        aspect_error = abs(x / y - source[0] / source[1])
        candidates.append((gap, aspect_error, size))
    return min(candidates)[2] if candidates else None


def count_visual_tokens(inputs, processor, image_count: int) -> int:
    """Count actual image placeholders and cross-check every merged image grid."""
    grid = inputs["image_grid_thw"]
    merge = processor.image_processor.merge_size
    if len(grid) != image_count or (grid[:, 1:] % merge).any().item():
        raise ValueError("Missing images or invalid spatial grid")
    expected = (grid.prod(dim=1) // (merge**2)).sum().item()
    actual = (inputs["input_ids"] == processor.image_token_id).sum().item()
    if actual != expected or actual <= 0:
        raise ValueError(f"Visual token mismatch: {actual} placeholders, {expected} from grid")
    return actual
