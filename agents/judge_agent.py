from typing import List
from utils.types import CodingResponse, ReviewResponse


class JudgeAgent:
    """Deterministic agent that judges whether other agents are in agreement."""
    
    def check_agreement(self, agent_responses: List[CodingResponse]) -> bool:
        """
        Compares agent responses and judges if they are the same.
        Returns True for agreement, False for disagreement.
        
        This is now deterministic - compares the 'code' field directly.
        """
        if not agent_responses:
            return True
        
        # Extract codes from all responses
        codes = [response['code'] for response in agent_responses]
        
        # Check if all codes are the same
        return len(set(codes)) == 1
    
    def check_codebook_agreement(self, review_responses: List[ReviewResponse]) -> bool:
        """
        Checks if agents agree on a codebook proposal.
        Returns True if all agents agree, False otherwise.
        """
        if not review_responses:
            return True
        
        # Check if all agents agree
        return all(response['agrees'] for response in review_responses)
