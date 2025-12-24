"""Type definitions for structured agent responses and codebooks."""
from typing import TypedDict, List, Optional
from enum import Enum
import json
import re


class CodingResponse(TypedDict):
    """Structured response from coding a text entry."""
    code: int  # Numerical code (1, 2, 3, etc.)
    reasoning: str  # Explanation for the coding decision


class CodebookCategory(TypedDict):
    """A single category in a codebook."""
    number: int
    name: str
    description: str
    examples: List[str]


class Codebook(TypedDict):
    """Structured representation of a codebook."""
    title: str  # e.g., "Sentiment Analysis"
    instructions: str  # How to apply the codebook
    categories: List[CodebookCategory]


class CodebookProposal(TypedDict):
    """Structured codebook update proposal."""
    codebook: Codebook
    changes_made: bool
    change_summary: str


class ReviewResponse(TypedDict):
    """Structured response when reviewing a mediated codebook."""
    agrees: bool
    reasoning: str
    suggested_changes: Optional[str]  # None if agrees, otherwise suggestions


def parse_coding_response(response_text: str) -> CodingResponse:
    """
    Parse a coding response from text, extracting code and reasoning.
    Handles both JSON and free-form text responses.
    """
    # Try to parse as JSON first
    try:
        # Look for JSON in the response
        json_match = re.search(r'\{[^}]+\}', response_text, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            if 'code' in parsed and 'reasoning' in parsed:
                return CodingResponse(
                    code=int(parsed['code']),
                    reasoning=parsed['reasoning']
                )
    except (json.JSONDecodeError, KeyError, ValueError):
        pass
    
    # Fallback: extract code from text (look for numbers 1-9)
    code_match = re.search(r'\b([1-9])\b', response_text)
    if code_match:
        code = int(code_match.group(1))
        # Use the full response as reasoning
        reasoning = response_text.strip()
        return CodingResponse(code=code, reasoning=reasoning)
    
    # If no code found, raise error
    raise ValueError(f"Could not extract code from response: {response_text[:100]}")


def parse_codebook_from_text(codebook_text: str) -> Codebook:
    """
    Parse a codebook from its text representation.
    Handles the format: CODEBOOK: Title\n\nInstructions\n\n1. Name: Description...
    """
    if not codebook_text.strip():
        raise ValueError("Empty codebook text provided")
    
    lines = codebook_text.strip().split('\n')
    
    # Extract title
    title = ""
    if lines and lines[0].startswith('CODEBOOK:'):
        title = lines[0].replace('CODEBOOK:', '').strip()
    elif lines:
        # If no CODEBOOK: header, use first line as title
        title = lines[0].strip()
    
    # Find where instructions end and categories begin
    instructions_lines = []
    categories_start_idx = len(lines)
    
    for i, line in enumerate(lines[1:], start=1):
        # Look for numbered categories (1., 2., etc.) - can have spaces before
        if re.match(r'^\s*\d+\.', line):
            categories_start_idx = i
            break
        if line.strip():  # Only add non-empty lines
            instructions_lines.append(line)
    
    instructions = '\n'.join(instructions_lines).strip()
    
    # Parse categories
    categories = []
    current_category = None
    
    for i in range(categories_start_idx, len(lines)):
        line = lines[i]
        # Check if this is a new category (starts with number)
        # Pattern: "    1. Name: Description" or "1. Name: Description"
        category_match = re.match(r'^\s*(\d+)\.\s*(.+?):\s*(.+)$', line)
        if category_match:
            # Save previous category if exists
            if current_category:
                categories.append(current_category)
            
            num = int(category_match.group(1))
            name = category_match.group(2).strip()
            desc = category_match.group(3).strip()
            current_category = CodebookCategory(
                number=num,
                name=name,
                description=desc,
                examples=[]
            )
        elif current_category:
            # Check for examples (lines starting with "o " or containing "Examples:")
            stripped = line.strip()
            if stripped.startswith('o '):
                example_text = re.sub(r'^\s*o\s+', '', stripped)
                if example_text:
                    current_category['examples'].append(example_text)
            elif 'example' in stripped.lower() and ':' in stripped:
                # Handle "Examples: ..." format
                example_part = stripped.split(':', 1)[1].strip()
                if example_part:
                    # Split by commas if multiple examples
                    for ex in example_part.split(','):
                        ex_clean = ex.strip()
                        if ex_clean:
                            current_category['examples'].append(ex_clean)
            elif stripped and not stripped.startswith('CODEBOOK:'):
                # Continue description (but not empty lines or new codebook headers)
                if current_category['description']:
                    current_category['description'] += ' ' + stripped
                else:
                    current_category['description'] = stripped
    
    # Add last category
    if current_category:
        categories.append(current_category)
    
    return Codebook(
        title=title,
        instructions=instructions,
        categories=categories
    )


def codebook_to_text(codebook: Codebook) -> str:
    """Convert a structured Codebook back to text format."""
    lines = [f"CODEBOOK: {codebook['title']}", ""]
    
    if codebook['instructions']:
        lines.append(codebook['instructions'])
        lines.append("")
    
    for cat in codebook['categories']:
        cat_line = f"    {cat['number']}. {cat['name']}: {cat['description']}"
        lines.append(cat_line)
        
        if cat['examples']:
            for example in cat['examples']:
                lines.append(f"        o {example}")
    
    return '\n'.join(lines)


def parse_codebook_proposal(response_text: str, original_codebook: Codebook) -> CodebookProposal:
    """
    Parse a codebook proposal from agent response.
    Returns structured proposal with the codebook and whether changes were made.
    """
    # Try to extract codebook from response
    # Look for CODEBOOK: pattern
    codebook_match = re.search(r'CODEBOOK:.*', response_text, re.DOTALL)
    if codebook_match:
        codebook_text = codebook_match.group(0).strip()
        proposed_codebook = parse_codebook_from_text(codebook_text)
        
        # Compare with original to detect changes
        changes_made = not codebooks_equal(proposed_codebook, original_codebook)
        
        return CodebookProposal(
            codebook=proposed_codebook,
            changes_made=changes_made,
            change_summary=response_text
        )
    
    # If no codebook found, assume no changes
    return CodebookProposal(
        codebook=original_codebook,
        changes_made=False,
        change_summary=response_text
    )


def codebooks_equal(cb1: Codebook, cb2: Codebook) -> bool:
    """Check if two codebooks are equal."""
    if cb1['title'] != cb2['title']:
        return False
    
    if len(cb1['categories']) != len(cb2['categories']):
        return False
    
    for cat1, cat2 in zip(cb1['categories'], cb2['categories']):
        if (cat1['number'] != cat2['number'] or
            cat1['name'] != cat2['name'] or
            cat1['description'] != cat2['description']):
            return False
    
    return True


def parse_review_response(response_text: str) -> ReviewResponse:
    """
    Parse a review response when agents review mediated codebook.
    """
    text_lower = response_text.lower()
    
    # Check for agreement indicators
    agrees = any(word in text_lower for word in ['agree', 'yes', 'accept', 'approve', 'consensus'])
    disagrees = any(word in text_lower for word in ['disagree', 'no', 'reject', 'change', 'modify'])
    
    # If both present, check which comes first or is stronger
    if disagrees and not agrees:
        agrees = False
    elif agrees and not disagrees:
        agrees = True
    else:
        # Default to True if ambiguous
        agrees = True
    
    return ReviewResponse(
        agrees=agrees,
        reasoning=response_text,
        suggested_changes=response_text if not agrees else None
    )

