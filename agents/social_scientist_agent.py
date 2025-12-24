from .base_agent import BaseAgent
from typing import List, Dict, Optional
from utils.types import (
    CodingResponse,
    Codebook,
    CodebookProposal,
    ReviewResponse,
    parse_coding_response,
    parse_codebook_proposal,
    parse_review_response,
    codebook_to_text,
)
import json


class SocialScientistAgent(BaseAgent):
    """Represents an LLM agent emulating a social scientist."""

    def __init__(
        self,
        api_key: str,
        model: str,
        persona: str,
        codebook: Codebook,
        base_url: Optional[str] = None,
    ):
        """
        Initialize a social scientist agent.

        Args:
            api_key: API key for the OpenAI-compatible API
            model: Model name to use
            persona: Persona description for the agent
            codebook: Structured codebook object
            base_url: Optional base URL for OpenAI-compatible API
        """
        self.persona = persona
        self.codebook = codebook
        codebook_text = codebook_to_text(codebook)
        # system_prompt = f"Persona:\n{persona}\n\nCODEBOOK:\n{codebook}\n\nINSTRUCTION:\n{instruction}"
        system_prompt = f"Persona:\n{persona}\n\nCODEBOOK:\n{codebook_text}"
        super().__init__(api_key, model, system_prompt, base_url=base_url)

    def code_text(self, text: str) -> CodingResponse:
        """Codes a single piece of text based on the codebook and persona."""
        coding_prompt = (
            f"TEXT:\n{text}\n\n"
            "Respond with a JSON object containing:\n"
            "- 'code': the numerical code (1, 2, 3, etc.)\n"
            "- 'reasoning': your explanation for this coding decision"
        )
        self.add_user_message(coding_prompt)

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "coding_response",
                "schema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "integer"},
                        "reasoning": {"type": "string"},
                    },
                    "required": ["code", "reasoning"],
                },
            },
        }
        # Request JSON format
        response = self._generate_answer(response_format=response_format)
        self.add_assistant_message(response)

        # Parse and return structured response
        try:
            parsed = json.loads(response)
            return CodingResponse(
                code=int(parsed["code"]), reasoning=parsed.get("reasoning", response)
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback to text parsing
            return parse_coding_response(response)

    def discuss(
        self,
        text: str,
        your_answer: CodingResponse,
        other_answers: List[CodingResponse],
    ) -> CodingResponse:
        """Participates in a discussion to resolve coding disagreements."""
        # Format other answers for display
        other_answers_formatted = "\n\n".join(
            [
                f"Another agent's response:\nCode: {ans['code']}\nReasoning: {ans['reasoning']}"
                for ans in other_answers
            ]
        )
        discussion_prompt = (
            f"TEXT:\n{text}\n\n"
            f"YOUR PREVIOUS ANSWER:\nCode: {your_answer['code']}\nReasoning: {your_answer['reasoning']}\n\n"
            f"RESPONSES FROM OTHERS:\n{other_answers_formatted}\n\n"
            "Respond with a JSON object containing:\n"
            "- 'code': your updated numerical code (1, 2, 3, etc.)\n"
            "- 'reasoning': your updated explanation"
        )

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "coding_response",
                "schema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "integer"},
                        "reasoning": {"type": "string"},
                    },
                },
                "required": ["code", "reasoning"],
            },
        }

        self.add_user_message(discussion_prompt)

        # Request JSON format
        response = self._generate_answer(response_format=response_format)
        self.add_assistant_message(response)

        # Parse and return structured response
        try:
            parsed = json.loads(response)
            return CodingResponse(
                code=int(parsed["code"]), reasoning=parsed.get("reasoning", response)
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback to text parsing
            return parse_coding_response(response)

    def receive_intervention(self, intervention_prompt: str) -> CodingResponse:
        """
        Processes an intervention prompt from a human expert and generates a new response.
        This allows the agent's behavior to be guided mid-task.
        """
        enhanced_prompt = (
            f"{intervention_prompt}\n\n"
            "Respond with a JSON object containing:\n"
            "- 'code': the numerical code (1, 2, 3, etc.)\n"
            "- 'reasoning': your explanation"
        )
        self.add_user_message(enhanced_prompt)

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "coding_response",
                "schema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "integer"},
                        "reasoning": {"type": "string"},
                    },
                    "required": ["code", "reasoning"],
                },
            },
        }

        # Request JSON format
        response = self._generate_answer(response_format=response_format)
        self.add_assistant_message(response)

        # Parse and return structured response
        try:
            parsed = json.loads(response)
            return CodingResponse(
                code=int(parsed["code"]), reasoning=parsed.get("reasoning", response)
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback to text parsing
            return parse_coding_response(response)

    def propose_codebook_update(self, original_codebook: Codebook) -> CodebookProposal:
        """Proposes changes to the codebook based on recent analysis."""
        codebook_text = codebook_to_text(original_codebook)
        update_prompt = (
            f"ORIGINAL CODEBOOK:\n{codebook_text}\n\n"
            "Provide an UPDATED CODEBOOK if changes are needed, or the ORIGINAL CODEBOOK if no changes.\n"
            "Output the complete codebook text following the same format."
        )
        self.add_user_message(update_prompt)
        response = self._generate_answer()
        self.add_assistant_message(response)

        # Parse the proposal
        return parse_codebook_proposal(response, original_codebook)

    def review_mediated_codebook(self, mediator_summary: str) -> ReviewResponse:
        """Reviews the summary from the Mediator and provides a final opinion."""
        review_prompt = (
            f"{mediator_summary}\n\n"
            "Do you agree with this unified CODEBOOK? Respond with:\n"
            "- 'agrees': true or false\n"
            "- 'reasoning': your explanation\n"
            "- 'suggested_changes': any suggested changes (null if you agree)"
        )
        self.add_user_message(review_prompt)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "review_response",
                "schema": {
                    "type": "object",
                    "properties": {
                        "agrees": {"type": "boolean"},
                        "reasoning": {"type": "string"},
                        "suggested_changes": {"type": "string"},
                    },
                    "required": ["agrees", "reasoning", "suggested_changes"],
                },
            },
        }
        # Request JSON format
        response = self._generate_answer(response_format=response_format)
        self.add_assistant_message(response)

        # Parse and return structured response
        try:
            parsed = json.loads(response)
            return ReviewResponse(
                agrees=bool(parsed.get("agrees", True)),
                reasoning=parsed.get("reasoning", response),
                suggested_changes=parsed.get("suggested_changes"),
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            # Fallback to text parsing
            return parse_review_response(response)

    def update_codebook(self, new_codebook: Codebook):
        """Updates the agent's internal codebook and resets the context for the next round."""
        self.codebook = new_codebook
        codebook_text = codebook_to_text(new_codebook)
        self.system_prompt = f"Persona:\n{self.persona}\n\nCODEBOOK:\n{codebook_text}"
        # Resets the context to start fresh with the new system prompt
        self.reset_context()
