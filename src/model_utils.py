# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

from flax.traverse_util import flatten_dict, unflatten_dict


def load_matching_weights(target_params, source_params, verbose=True):
    """
    Loads weights from source_params into target_params only if names and shapes match.

    Args:
        target_params: The params dict of the model you are building (destination).
        source_params: The params dict of the trained model (source).
        verbose: If True, prints which weights were loaded and which were skipped.

    Returns:
        A new FrozenDict with matching weights loaded and non-matching weights
        retaining their original initialization from target_params.
    """
    # 1. Flatten both dictionaries to handle nested structures easily
    # keep_empty_nodes=True ensures we don't lose structure if there are empty dicts
    flat_target = flatten_dict(target_params, keep_empty_nodes=True)
    flat_source = flatten_dict(source_params, keep_empty_nodes=True)

    merged_params = {}
    loaded_count = 0
    skipped_count = 0

    for key, target_array in flat_target.items():
        # Check if the exact key path exists in the source
        if key in flat_source:
            source_array = flat_source[key]

            # Check if both have shape attribute (e.g. are arrays and not _EmptyNode)
            if hasattr(source_array, "shape") and hasattr(target_array, "shape"):
                if source_array.shape == target_array.shape:
                    merged_params[key] = source_array
                    loaded_count += 1
                else:
                    # Shape mismatch: Keep original target initialization
                    merged_params[key] = target_array
                    skipped_count += 1
                    if verbose:
                        print(
                            f"Shape Mismatch for {key}: Target {target_array.shape} vs Source {source_array.shape}"
                        )
            else:
                # Not an array (e.g. flax.traverse_util._EmptyNode)
                merged_params[key] = target_array
        else:
            # Key missing in source: Keep original target initialization
            merged_params[key] = target_array
            skipped_count += 1

    if verbose:
        print("--- Load Summary ---")
        print(f"Weights loaded: {loaded_count}")
        print(f"Weights skipped (kept initial): {skipped_count}")

    # 3. Unflatten back to the original nested structure
    return unflatten_dict(merged_params)
