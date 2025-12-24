from typing import List
from utils.types import Codebook, CodebookProposal, codebook_to_text, codebooks_equal


class MediatorAgent:
    """Deterministic agent that mediates codebook update discussions."""

    def mediate(self, proposals: List[CodebookProposal]) -> Codebook:
        """
        Deterministically merges codebook proposals.

        Strategy:
        1. If all proposals are identical, return that codebook
        2. If proposals differ, merge by:
           - Keeping the title from the first proposal
           - Merging instructions (take longest/most detailed)
           - For categories: keep all unique categories, merge descriptions
           - Vote on conflicting changes
        """
        if not proposals:
            raise ValueError("No proposals provided")

        # If only one proposal, return it
        if len(proposals) == 1:
            return proposals[0]["codebook"]

        # Check if all proposals are identical
        first_codebook = proposals[0]["codebook"]
        if all(codebooks_equal(prop["codebook"], first_codebook) for prop in proposals):
            return first_codebook

        # Merge proposals deterministically
        merged = self._merge_codebooks([prop["codebook"] for prop in proposals])
        return merged

    def _merge_codebooks(self, codebooks: List[Codebook]) -> Codebook:
        """Merge multiple codebooks into one."""
        if not codebooks:
            raise ValueError("No codebooks to merge")

        # Use the first codebook as base
        base = codebooks[0]

        # Merge title (use first non-empty)
        title = base["title"]
        for cb in codebooks:
            if cb["title"]:
                title = cb["title"]
                break

        # Merge instructions (use longest)
        instructions = max([cb["instructions"] for cb in codebooks], key=len)

        # Merge categories
        # Group by category number
        category_map = {}
        for cb in codebooks:
            for cat in cb["categories"]:
                num = cat["number"]
                if num not in category_map:
                    category_map[num] = []
                category_map[num].append(cat)

        # Merge categories: take the one with longest description
        merged_categories = []
        for num in sorted(category_map.keys()):
            cats = category_map[num]
            # Use the category with the longest description
            best_cat = max(cats, key=lambda c: len(c["description"]))

            # Merge examples from all proposals for this category
            all_examples = []
            for cat in cats:
                all_examples.extend(cat["examples"])
            # Remove duplicates while preserving order
            unique_examples = []
            seen = set()
            for ex in all_examples:
                ex_lower = ex.lower().strip()
                if ex_lower not in seen:
                    seen.add(ex_lower)
                    unique_examples.append(ex)

            merged_cat = {
                "number": best_cat["number"],
                "name": best_cat["name"],
                "description": best_cat["description"],
                "examples": unique_examples[:5],  # Limit to 5 examples
            }
            merged_categories.append(merged_cat)

        return Codebook(
            title=title, instructions=instructions, categories=merged_categories
        )
