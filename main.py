import os
import sys
from heapq import nlargest

sys.setrecursionlimit(10000)


def minimum_cover(universe_size, subsets):
    """Exact minimum set cover size for one instance, or -1."""
    everything = (1 << universe_size) - 1
    covered_by_someone = 0
    for subset in subsets:
        covered_by_someone |= subset
    if covered_by_someone != everything:
        return -1

    # Drop empty and repeated subsets, then any subset contained in
    # another one: swapping it for the larger subset never hurts.
    unique = sorted({s for s in subsets if s}, key=int.bit_count, reverse=True)
    masks = []
    for candidate in unique:
        if not any(candidate | kept == kept for kept in masks):
            masks.append(candidate)
    if masks[0] == everything:
        return 1

    # Which subsets contain each element, and which elements can share
    # a subset with it (used for the packing lower bound below).
    containing = [[] for _ in range(universe_size)]
    neighbours = [0] * universe_size
    for mask in masks:
        rest = mask
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            containing[element].append(mask)
            neighbours[element] |= mask
            rest ^= low

    # Rarest elements first: they branch the least, and a packing that
    # starts from them tends to be large.
    rarest_first = sorted(
        range(universe_size), key=lambda e: (len(containing[e]), e)
    )
    sizes = sorted((mask.bit_count() for mask in masks), reverse=True)
    largest = sizes[0]
    size_prefix = [0]
    for size in sizes:
        size_prefix.append(size_prefix[-1] + size)

    def packing_bound(uncovered):
        # Elements no two of which share a subset each need their own
        # subset, so any such packing bounds the answer from below.
        bound = 0
        rest = uncovered
        for element in rarest_first:
            if rest >> element & 1:
                bound += 1
                rest &= ~neighbours[element]
                if not rest:
                    break
        return bound

    # Greedy cover: an upper bound the exact search only has to beat
    # or match.
    upper = 0
    left = everything
    while left:
        best_mask = max(masks, key=lambda m: (m & left).bit_count())
        left &= ~best_mask
        upper += 1

    lower = packing_bound(everything)
    while size_prefix[lower] < universe_size:
        lower += 1

    if lower == upper:
        return upper

    failed = {}

    def can_cover(uncovered, budget):
        if not uncovered:
            return True
        if budget == 0:
            return False
        if failed.get(uncovered, -1) >= budget:
            return False
        needed = uncovered.bit_count()
        if size_prefix[budget] < needed or packing_bound(uncovered) > budget:
            failed[uncovered] = budget
            return False
        # Even the budget subsets covering the most still-uncovered
        # elements must between them reach every uncovered element.
        best_gains = nlargest(
            budget, ((mask & uncovered).bit_count() for mask in masks)
        )
        if sum(best_gains) < needed:
            failed[uncovered] = budget
            return False

        branch_element = next(
            e for e in rarest_first if uncovered >> e & 1
        )
        if budget == 1:
            possible = any(
                mask & uncovered == uncovered
                for mask in containing[branch_element]
            )
            if not possible:
                failed[uncovered] = budget
            return possible

        gains = sorted(
            (mask & uncovered for mask in containing[branch_element]),
            key=int.bit_count,
            reverse=True,
        )
        tried_gains = []
        for gain in gains:
            # A gain contained in one already tried cannot do better.
            if any(gain | tried == tried for tried in tried_gains):
                continue
            tried_gains.append(gain)
            if can_cover(uncovered & ~gain, budget - 1):
                return True
        failed[uncovered] = budget
        return False

    for budget in range(lower, upper):
        if can_cover(everything, budget):
            return budget
    return upper


def solve_batch(numbers):
    answers = []
    for _ in range(next(numbers)):
        universe_size = next(numbers)
        subset_count = next(numbers)
        subsets = []
        for _ in range(subset_count):
            mask = 0
            for _ in range(next(numbers)):
                mask |= 1 << next(numbers)
            subsets.append(mask)
        answers.append(str(minimum_cover(universe_size, subsets)))
    return answers


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    entry_name = next(
        name for name in os.listdir(input_dir) if name.endswith(".in")
    )
    with open(os.path.join(input_dir, entry_name), "rb") as handle:
        numbers = iter(map(int, handle.read().split()))
    answers = solve_batch(numbers)
    output_path = os.path.join(
        output_dir, entry_name[: -len(".in")] + ".out"
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(answers) + "\n")
    os.chmod(output_path, 0o644)


if __name__ == "__main__":
    main()
