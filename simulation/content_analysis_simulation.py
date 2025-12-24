import pandas as pd
import os
from typing import List, Dict, Any
from collections import Counter

from agents.social_scientist_agent import SocialScientistAgent
from agents.judge_agent import JudgeAgent
from agents.mediator_agent import MediatorAgent
from agents.human_expert import HumanExpert
from utils.logger import Logger
from utils.config_loader import load_codebook
from utils.types import (
    CodingResponse,
    Codebook,
    CodebookProposal,
    ReviewResponse,
    codebook_to_text,
)


class ContentAnalysisSimulation:
    def __init__(self, config: Dict[str, Any], logger: Logger):
        self.config = config
        self.logger = logger

        # Simulation parameters
        self.num_agents = config["settings"]["agents"]
        self.discussion_rounds = config["settings"]["rounds"]
        self.chunk_size = config["settings"]["chunk_size"]
        self.model = config["settings"]["model"]

        # Load data
        data_file = os.path.join(
            config["paths"]["data_path"], config["dataset_name"], "data.xlsx"
        )
        df = pd.read_excel(data_file)
        self.text_chunks = [
            df["Text"][i : i + self.chunk_size]
            for i in range(0, len(df), self.chunk_size)
        ]

        # Load ground truth labels if available
        # NOTE: This is a preliminary implementation for multi-label support.
        # The actual format detection may need adjustment based on real data formats.
        # Currently supports:
        # - Multi-class: single integer (e.g., 1, 2, 3)
        # - Multi-label: comma-separated string (e.g., "1,3"), list-like strings, or actual lists
        self.ground_truth = {}
        self.is_multi_label = False  # Track if this is a multi-label task
        if "Label" in df.columns:
            # Check first non-null label to determine format
            sample_label = None
            for idx, row in df.iterrows():
                if pd.notna(row["Label"]):
                    sample_label = row["Label"]
                    break

            if sample_label is not None:
                # Detect if multi-label: check if it's a list, set, or comma-separated string
                if isinstance(sample_label, (list, set, tuple)):
                    self.is_multi_label = True
                elif isinstance(sample_label, str) and (
                    "," in sample_label or "[" in sample_label
                ):
                    self.is_multi_label = True

                # Load all labels
                for idx, row in df.iterrows():
                    text_id = f"Text-{idx+1}"
                    label_val = row["Label"]
                    if pd.notna(label_val):
                        if self.is_multi_label:
                            # Parse multi-label: handle various formats
                            if isinstance(label_val, (list, set, tuple)):
                                self.ground_truth[text_id] = set(
                                    int(x) for x in label_val
                                )
                            elif isinstance(label_val, str):
                                # Try to parse comma-separated or list-like strings
                                cleaned = label_val.strip("[](){}")
                                if "," in cleaned:
                                    self.ground_truth[text_id] = set(
                                        int(x.strip()) for x in cleaned.split(",")
                                    )
                                else:
                                    # Single value in string format, treat as multi-class
                                    self.ground_truth[text_id] = {int(cleaned)}
                            else:
                                self.ground_truth[text_id] = {int(label_val)}
                        else:
                            # Multi-class: single integer
                            self.ground_truth[text_id] = int(label_val)
        else:
            self.ground_truth = None

        # Coder Simulation
        self.logger.log("********** Bot Annotation **********\n")
        self.api_key = config["api_key"]
        self.base_url = config.get(
            "base_url", None
        )  # Optional base URL for OpenAI-compatible API
        self.codebook = load_codebook(
            config["dataset_name"], config["paths"]["data_path"]
        )

        self.scientists = self._create_scientists()
        self.judge = JudgeAgent()  # No longer needs API key or model
        self.mediator = MediatorAgent()  # No longer needs API key or model
        self.logger.log(
            f"Initialized {self.num_agents} Social Scientist Agents For {self.config['dataset_name']} Task.\n"
        )

        # Intervention settings
        self.intervention_settings = config["settings"].get("intervention", {})
        self.intervention_enabled = self.intervention_settings.get("enabled", False)
        if self.intervention_enabled:
            self.intervention_scope = self.intervention_settings.get(
                "scope", "targeted"
            )
            self.intervention_authority = self.intervention_settings.get(
                "authority", "collaborative"
            )
            self.human_expert = HumanExpert(
                system_prompt=config["prompt"][self.intervention_authority]
            )
        else:
            self.human_expert = None

    def _create_scientists(self) -> List[SocialScientistAgent]:
        """Initializes the SocialScientistAgent instances."""
        scientists = []
        personas = list(self.config["persona"].values())
        for i in range(self.num_agents):
            agent = SocialScientistAgent(
                api_key=self.api_key,
                model=self.model,
                persona=personas[i],
                codebook=self.codebook,
                base_url=self.base_url,
            )
            scientists.append(agent)
        return scientists

    def _human_intervention(self, phase: str) -> List[CodingResponse]:
        # *** HUMAN INTERVENTION POINT (DISCUSSION) ***
        intervention_prompt = self.human_expert.intervene()
        if intervention_prompt:
            self.logger.log(
                f"!!! {self.intervention_authority.upper()} Intervention on {phase} Activated !!!\n"
            )
            self.logger.log(f"Intervention Prompt:\n{intervention_prompt}\n")
            intervened_responses = [
                agent.receive_intervention(intervention_prompt)
                for agent in self.scientists
            ]
            for k, response in enumerate(intervened_responses):
                self.logger.log(
                    f"Agent {k+1} {phase} (Post-Intervention): Code={response['code']}, Reasoning={response['reasoning'][:100]}...\n"
                )

            return intervened_responses
        else:
            self.logger.log(
                f"No intervention provided for {phase}. Continuing without changes.\n"
            )
            return None

    def run(self):
        """Runs the entire content analysis simulation loop."""
        full_log = []
        for i, chunk in enumerate(self.text_chunks):
            self.logger.log(
                f"===== Processing Chunk {i+1}/{len(self.text_chunks)} =====\n"
            )

            # Bot Annotation
            coding_results, coding_agreements = self._run_coding_phase(chunk)

            # Agent Discussion
            discussion_results, final_answers, final_agreements = (
                self._run_discussion_phase(chunk, coding_results, coding_agreements)
            )

            # Codebook Evolution
            self._run_codebook_evolution_phase()

            # Log results for this chunk
            # Convert structured types to dict for JSON serialization
            chunk_log = {
                "chunk_id": i,
                "coding_phase": {
                    "results": {
                        k: [{"code": r["code"], "reasoning": r["reasoning"]} for r in v]
                        for k, v in coding_results.items()
                    },
                    "agreements": coding_agreements,
                },
                "discussion_phase": {
                    "history": {
                        k: [
                            [
                                {"code": r["code"], "reasoning": r["reasoning"]}
                                for r in round_responses
                            ]
                            for round_responses in v
                        ]
                        for k, v in discussion_results.items()
                    },
                    "results": {
                        k: [{"code": r["code"], "reasoning": r["reasoning"]} for r in v]
                        for k, v in final_answers.items()
                    },
                    "agreements": final_agreements,
                },
                "final_codebook": codebook_to_text(self.codebook),
            }
            full_log.append(chunk_log)
            self.logger.save_json(chunk_log, f"chunk_{i}_results.json")

        self.logger.save_json(full_log, "full_simulation_log.json")
        self.logger.log("===== Simulation Complete =====\n")

        # Run evaluation if ground truth is available
        if self.ground_truth:
            self.logger.log("===== Running Evaluation =====\n")
            evaluation_results = self._evaluate_results(full_log)
            self.logger.save_json(evaluation_results, "evaluation_results.json")
            self._print_evaluation_summary(evaluation_results)

    def _run_coding_phase(self, chunk: pd.Series):
        self.logger.log("********** Bot Annotation **********\n")

        for agent in self.scientists:
            agent.add_user_message(self.config["prompt"]["coding"])

        coding_results = {}
        coding_agreements = {}

        self.logger.log("--- Agents Coding Texts ---\n")
        for i, text in enumerate(chunk):
            text_id = f"Text-{chunk.index[i]+1}"
            self.logger.log(f"--- Coding {text_id} ---\n{text}\n")

            responses = [agent.code_text(text) for agent in self.scientists]
            for j, response in enumerate(responses):
                self.logger.log(
                    f"Agent {j+1}: Code={response['code']}, Reasoning={response['reasoning'][:100]}...\n"
                )

            coding_results[text_id] = responses
            agreement = self.judge.check_agreement(responses)
            coding_agreements[text_id] = agreement
            self.logger.log(
                f"Judge's Verdict: {'Agreement' if agreement else 'Disagreement'}\n"
            )

        return coding_results, coding_agreements

    def _run_discussion_phase(
        self, chunk: pd.Series, coding_results: Dict, coding_agreements: Dict
    ):
        self.logger.log("********** Agent Discussion **********\n")

        for agent in self.scientists:
            agent.add_user_message(self.config["prompt"]["discussion"])

        discussion_results = {}
        final_answers = {}
        final_agreements = {}

        self.logger.log("\n--- Agents Discussing Disagreements ---\n")
        for i, text in enumerate(chunk):
            text_id = f"Text-{chunk.index[i]+1}"
            if not coding_agreements[text_id]:
                self.logger.log(f"\n--- Discussing {text_id} ---\n")
                discussion_history = [coding_results[text_id]]

                for round_num in range(self.discussion_rounds):
                    self.logger.log(f"<Discussion Round {round_num + 1}>\n")
                    current_answers = discussion_history[-1]

                    next_round_answers = [
                        agent.discuss(
                            text,
                            current_answers[j],
                            current_answers[:j] + current_answers[j + 1 :],
                        )
                        for j, agent in enumerate(self.scientists)
                    ]
                    for j, answer in enumerate(next_round_answers):
                        self.logger.log(
                            f"Agent {j+1}: Code={answer['code']}, Reasoning={answer['reasoning'][:100]}...\n"
                        )

                    # *** HUMAN INTERVENTION POINT (DISCUSSION) ***
                    if self.intervention_enabled:
                        intervened_answers = self._human_intervention(
                            phase="discussion"
                        )
                        if intervened_answers:
                            next_round_answers = intervened_answers
                    # *** END INTERVENTION ***

                    discussion_history.append(next_round_answers)
                    agreement = self.judge.check_agreement(next_round_answers)
                    self.logger.log(
                        f"Judge's Verdict: {'Agreement' if agreement else 'Disagreement'}\n"
                    )
                    if agreement:
                        self.logger.log(f"--- Consensus Reached for {text_id} ---\n")
                        break

                final_agreements[text_id] = agreement
                discussion_results[text_id] = discussion_history
                final_answers[text_id] = discussion_history[-1]

        return discussion_results, final_answers, final_agreements

    def _run_codebook_evolution_phase(self):
        self.logger.log("********** Codebook Evolution **********\n")

        # Initial proposal step
        update_prompt = (
            f"{self.config['prompt']['update']}\n\n"
            f"Here is an example of updating CODEBOOK:\n"
            f"Example ORIGINAL CODEBOOK:\n{self.config['codebook_example']['original']}\n\n"
            f"Example UPDATED CODEBOOK:\n{self.config['codebook_example']['updated']}"
        )
        for agent in self.scientists:
            agent.add_user_message(update_prompt)

        self.logger.log("--- Agents Proposing Initial Codebook Updates ---\n")
        proposals = [
            agent.propose_codebook_update(self.codebook) for agent in self.scientists
        ]
        for i, proposal in enumerate(proposals):
            self.logger.log(
                f"Agent {i+1}'s Proposal: Changes={proposal['changes_made']}, Summary={proposal['change_summary'][:100]}...\n"
            )
            self.logger.log(f"Codebook: {codebook_to_text(proposal['codebook'])}\n")

        if self.intervention_enabled and self.intervention_scope == "extensive":
            # Note: Intervention for codebook proposals would need special handling
            # For now, skip intervention at this phase
            pass

        # Multi-round mediation and review loop
        current_proposals = proposals
        final_codebook = ""
        for round_num in range(self.discussion_rounds):
            self.logger.log(f"<Codebook Discussion Round {round_num + 1}>\n")

            self.logger.log("--- Mediator Merging Proposals ---\n")
            mediator_codebook = self.mediator.mediate(current_proposals)
            mediator_message = f"{codebook_to_text(mediator_codebook)}\n\nDo you all agree with the unified CODEBOOK?"
            self.logger.log(f"Mediator's Merged Codebook:\n{mediator_message}\n")

            self.logger.log("--- Agents Reviewing Mediated Codebook ---\n")
            opinions = [
                agent.review_mediated_codebook(mediator_message)
                for agent in self.scientists
            ]
            for i, opinion in enumerate(opinions):
                self.logger.log(
                    f"Agent {i+1}'s Final Opinion: Agrees={opinion['agrees']}, Reasoning={opinion['reasoning'][:100]}...\n"
                )

            final_codebook = mediator_codebook  # Store the latest mediated version

            if self.intervention_enabled and self.intervention_scope == "extensive":
                # Note: Intervention for codebook review would need special handling
                # For now, skip intervention at this phase
                pass

            agreement = self.judge.check_codebook_agreement(opinions)
            self.logger.log(
                f"Codebook Agreement Verdict: {'Yes' if agreement else 'No'}\n"
            )

            if agreement:
                self.logger.log("--- Consensus on Codebook Reached! ---\n")
                break

            # Convert review responses back to proposals for next round
            # If agents disagree, they need to propose new codebooks
            if not agreement:
                # Request new proposals based on their feedback
                for j, agent in enumerate(self.scientists):
                    op = opinions[j]
                    feedback_prompt = (
                        f"Based on your review, please propose an updated CODEBOOK.\n"
                        f"Current mediated CODEBOOK:\n{codebook_to_text(mediator_codebook)}\n\n"
                        f"Your feedback: {op.get('suggested_changes', op['reasoning'])}"
                    )
                    agent.add_user_message(feedback_prompt)

                current_proposals = [
                    agent.propose_codebook_update(mediator_codebook)
                    for agent in self.scientists
                ]
            if round_num == self.discussion_rounds - 1:
                self.logger.log(
                    "--- Max rounds reached. Adopting last mediated codebook. ---\n"
                )

        # Update codebook in all scientist agents for the next chunk
        self.codebook = final_codebook
        for agent in self.scientists:
            agent.update_codebook(self.codebook)
        self.logger.log(f"--- Final Codebook Adopted and Updated for all Agents. ---\n")
        self.logger.log(f"Final Codebook:\n{codebook_to_text(final_codebook)}\n")

    def _calculate_agreement_rate(self, responses: List[Dict[str, int]]) -> bool:
        """Check if all agents agree on the code."""
        if not responses:
            return False
        codes = [r["code"] for r in responses]
        return len(set(codes)) == 1

    def _get_majority_code(self, responses: List[Dict[str, int]]) -> int:
        """Get the majority vote code from agent responses."""
        codes = [r["code"] for r in responses]
        counter = Counter(codes)
        return counter.most_common(1)[0][0]

    def _normalize_label(self, label: Any) -> Any:
        """
        Normalize a label to a set (for multi-label) or int (for multi-class).
        NOTE: This is preliminary and may need adjustment based on actual data formats.
        """
        if self.is_multi_label:
            if isinstance(label, (list, set, tuple)):
                return set(int(x) for x in label)
            elif isinstance(label, str):
                cleaned = label.strip("[](){}")
                if "," in cleaned:
                    return set(int(x.strip()) for x in cleaned.split(","))
                else:
                    return {int(cleaned)}
            else:
                return {int(label)}
        else:
            if isinstance(label, (list, set, tuple)):
                # If multi-class but got a collection, take first element
                return int(list(label)[0])
            return int(label)

    def _calculate_hamming_loss(self, y_true: List[Any], y_pred: List[Any]) -> float:
        """
        Calculate Hamming loss for classification.
        NOTE: This is preliminary and may need adjustment based on actual data formats.

        For multi-class (single-label): Hamming loss = error rate (1 - accuracy)
        For multi-label: Hamming loss = average fraction of labels that are incorrect
        """
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length")

        if not y_true:
            return 0.0

        if self.is_multi_label:
            # Multi-label: calculate average Hamming loss across samples
            # Hamming loss = (1/N) * sum(|y_true XOR y_pred| / |union(y_true, y_pred)|)
            total_loss = 0.0
            all_labels = set()
            for true, pred in zip(y_true, y_pred):
                true_set = (
                    self._normalize_label(true) if not isinstance(true, set) else true
                )
                pred_set = (
                    self._normalize_label(pred) if not isinstance(pred, set) else pred
                )

                # Count incorrect labels (symmetric difference)
                incorrect = len(true_set.symmetric_difference(pred_set))
                # Normalize by union size (or use total number of possible labels)
                union_size = len(true_set.union(pred_set))
                if union_size > 0:
                    total_loss += incorrect / union_size
                else:
                    # Both empty, perfect match
                    total_loss += 0.0

                all_labels.update(true_set)
                all_labels.update(pred_set)

            return total_loss / len(y_true)
        else:
            # Multi-class: simple error rate
            incorrect = sum(1 for true, pred in zip(y_true, y_pred) if true != pred)
            return incorrect / len(y_true)

    def _extract_text_id_number(self, text_id: str) -> int:
        """Extract the numeric ID from text ID string (e.g., 'Text-1' -> 1)."""
        return int(text_id.split("-")[1])

    def _evaluate_results(self, full_log: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate simulation results against ground truth."""
        if not self.ground_truth:
            return {}

        # Collect predictions and agreements
        coding_phase_results = []
        discussion_phase_results = []
        coding_agreements = []
        discussion_agreements = []

        all_text_ids = []
        coding_predictions = {}
        final_predictions = {}

        # Process each chunk
        for chunk_log in full_log:
            # Process coding phase
            coding_results = chunk_log.get("coding_phase", {}).get("results", {})

            for text_id, responses in coding_results.items():
                if text_id not in self.ground_truth:
                    continue

                all_text_ids.append(text_id)
                codes = [r["code"] for r in responses]
                coding_predictions[text_id] = codes

                # Check agreement
                agreement = self._calculate_agreement_rate(responses)
                coding_agreements.append(agreement)
                coding_phase_results.append(
                    {
                        "text_id": text_id,
                        "ground_truth": self.ground_truth[text_id],
                        "predictions": codes,
                        "agreement": agreement,
                        "majority_code": self._get_majority_code(responses),
                    }
                )

            # Process discussion phase
            discussion_results = chunk_log.get("discussion_phase", {}).get(
                "results", {}
            )

            for text_id, responses in discussion_results.items():
                if text_id not in self.ground_truth:
                    continue

                codes = [r["code"] for r in responses]

                # Check agreement
                agreement = self._calculate_agreement_rate(responses)
                discussion_agreements.append(agreement)

                # Use consensus if all agree, otherwise majority vote
                if agreement:
                    final_code = codes[0]
                else:
                    final_code = self._get_majority_code(responses)

                final_predictions[text_id] = final_code

                discussion_phase_results.append(
                    {
                        "text_id": text_id,
                        "ground_truth": self.ground_truth[text_id],
                        "predictions": codes,
                        "agreement": agreement,
                        "final_code": final_code,
                    }
                )

            # For texts without discussion, use coding phase results
            for text_id in coding_predictions:
                if text_id not in final_predictions:
                    final_predictions[text_id] = self._get_majority_code(
                        [{"code": c} for c in coding_predictions[text_id]]
                    )

        # Calculate metrics
        coding_agreement_rate = (
            sum(coding_agreements) / len(coding_agreements)
            if coding_agreements
            else 0.0
        )
        discussion_agreement_rate = (
            sum(discussion_agreements) / len(discussion_agreements)
            if discussion_agreements
            else 0.0
        )

        # Overall agreement rate
        final_agreements = {}
        for result in discussion_phase_results:
            final_agreements[result["text_id"]] = result["agreement"]
        for result in coding_phase_results:
            if result["text_id"] not in final_agreements:
                final_agreements[result["text_id"]] = result["agreement"]

        overall_agreement_rate = (
            sum(final_agreements.values()) / len(final_agreements)
            if final_agreements
            else 0.0
        )

        # Classification accuracy
        # NOTE: For multi-label, this uses subset accuracy (exact match).
        # For multi-class, this is standard accuracy.
        y_true = []
        y_pred = []

        for text_id in sorted(all_text_ids, key=self._extract_text_id_number):
            if text_id in self.ground_truth:
                true_label = self.ground_truth[text_id]
                y_true.append(true_label)

                pred_label = final_predictions.get(
                    text_id,
                    self._get_majority_code(
                        [{"code": c} for c in coding_predictions.get(text_id, [])]
                    ),
                )

                # Normalize prediction to match ground truth format
                if self.is_multi_label:
                    # For multi-label, convert single prediction to set
                    # NOTE: This assumes agents predict single codes even in multi-label tasks.
                    # If agents can predict multiple codes, this would need adjustment.
                    pred_label = {pred_label}
                else:
                    # Ensure it's an integer
                    pred_label = (
                        int(pred_label)
                        if not isinstance(pred_label, int)
                        else pred_label
                    )

                y_pred.append(pred_label)

        # Calculate accuracy based on task type
        if self.is_multi_label:
            # Subset accuracy: exact match of all labels
            accuracy = (
                sum(
                    1
                    for true, pred in zip(y_true, y_pred)
                    if isinstance(true, set) and isinstance(pred, set) and true == pred
                )
                / len(y_true)
                if y_true
                else 0.0
            )
        else:
            # Standard accuracy for multi-class
            accuracy = (
                sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
                / len(y_true)
                if y_true
                else 0.0
            )

        # Hamming loss
        hamming_loss = self._calculate_hamming_loss(y_true, y_pred)
        hamming_score = 1 - hamming_loss

        # Per-class metrics
        # NOTE: For multi-label, this calculates per-label metrics (label appears or not).
        # For multi-class, this is standard per-class metrics.
        if self.is_multi_label:
            # Collect all unique labels across all samples
            all_unique_labels = set()
            for true_label in y_true:
                if isinstance(true_label, set):
                    all_unique_labels.update(true_label)
            for pred_label in y_pred:
                if isinstance(pred_label, set):
                    all_unique_labels.update(pred_label)

            unique_labels = sorted(all_unique_labels)
        else:
            unique_labels = sorted(set(y_true))

        per_class_metrics = {}
        for label in unique_labels:
            if self.is_multi_label:
                # Multi-label: check if label is present in true/pred sets
                true_positives = sum(
                    1
                    for true, pred in zip(y_true, y_pred)
                    if isinstance(true, set)
                    and isinstance(pred, set)
                    and label in true
                    and label in pred
                )
                false_positives = sum(
                    1
                    for true, pred in zip(y_true, y_pred)
                    if isinstance(true, set)
                    and isinstance(pred, set)
                    and label not in true
                    and label in pred
                )
                false_negatives = sum(
                    1
                    for true, pred in zip(y_true, y_pred)
                    if isinstance(true, set)
                    and isinstance(pred, set)
                    and label in true
                    and label not in pred
                )
                support = sum(
                    1 for true in y_true if isinstance(true, set) and label in true
                )
            else:
                # Multi-class: standard per-class metrics
                true_positives = sum(
                    1
                    for true, pred in zip(y_true, y_pred)
                    if true == label and pred == label
                )
                false_positives = sum(
                    1
                    for true, pred in zip(y_true, y_pred)
                    if true != label and pred == label
                )
                false_negatives = sum(
                    1
                    for true, pred in zip(y_true, y_pred)
                    if true == label and pred != label
                )
                support = sum(1 for true in y_true if true == label)

            precision = (
                true_positives / (true_positives + false_positives)
                if (true_positives + false_positives) > 0
                else 0.0
            )
            recall = (
                true_positives / (true_positives + false_negatives)
                if (true_positives + false_negatives) > 0
                else 0.0
            )
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            per_class_metrics[label] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }

        return {
            "summary": {
                "task_type": "multi-label" if self.is_multi_label else "multi-class",
                "total_texts": len(y_true),
                "coding_phase_agreement_rate": coding_agreement_rate,
                "discussion_phase_agreement_rate": discussion_agreement_rate,
                "overall_agreement_rate": overall_agreement_rate,
                "classification_accuracy": accuracy,
                "hamming_loss": hamming_loss,
                "hamming_score": hamming_score,
            },
            "per_class_metrics": per_class_metrics,
            "detailed_results": {
                "coding_phase": coding_phase_results,
                "discussion_phase": discussion_phase_results,
            },
        }

    def _print_evaluation_summary(self, results: Dict[str, Any]):
        """Print a formatted summary of evaluation results."""
        summary = results["summary"]
        per_class = results["per_class_metrics"]

        self.logger.log("\n" + "=" * 70 + "\n")
        self.logger.log("SCALE SIMULATION EVALUATION RESULTS\n")
        self.logger.log("=" * 70 + "\n")

        task_type = summary.get("task_type", "multi-class")
        self.logger.log(f"\nTask Type: {task_type.upper()}\n")
        self.logger.log(f"Total Texts Evaluated: {summary['total_texts']}\n")

        self.logger.log("\n--- Agreement Rates ---\n")
        self.logger.log(
            f"Coding Phase Agreement Rate:     {summary['coding_phase_agreement_rate']:.4f} ({summary['coding_phase_agreement_rate']*100:.2f}%)\n"
        )
        self.logger.log(
            f"Discussion Phase Agreement Rate: {summary['discussion_phase_agreement_rate']:.4f} ({summary['discussion_phase_agreement_rate']*100:.2f}%)\n"
        )
        self.logger.log(
            f"Overall Agreement Rate:          {summary['overall_agreement_rate']:.4f} ({summary['overall_agreement_rate']*100:.2f}%)\n"
        )

        self.logger.log("\n--- Classification Performance ---\n")
        accuracy_label = (
            "Subset Accuracy (exact match)"
            if task_type == "multi-label"
            else "Accuracy"
        )
        self.logger.log(
            f"{accuracy_label:<35} {summary['classification_accuracy']:.4f} ({summary['classification_accuracy']*100:.2f}%)\n"
        )
        self.logger.log(
            f"Hamming Loss:                    {summary['hamming_loss']:.4f}\n"
        )
        self.logger.log(
            f"Hamming Score (1 - Hamming Loss): {summary['hamming_score']:.4f} ({summary['hamming_score']*100:.2f}%)\n"
        )

        if per_class:
            self.logger.log("\n--- Per-Class Metrics ---\n")
            self.logger.log(
                f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}\n"
            )
            self.logger.log("-" * 70 + "\n")
            for label in sorted(per_class.keys()):
                metrics = per_class[label]
                self.logger.log(
                    f"{label:<10} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} {metrics['f1']:<12.4f} {metrics['support']:<10}\n"
                )

        self.logger.log("\n" + "=" * 70 + "\n")
