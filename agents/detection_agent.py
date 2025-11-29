import random
from utils.llm_service import LLMService

class DetectionAgent:
    """
    An agent that detects fraudulent transactions.
    """

    def __init__(self, expert_rules=None, llm_service: LLMService = None):
        """
        Initializes the detection agent.
        """
        self.expert_rules = expert_rules
        self.llm_service = llm_service

    def detect(self, transaction, variant):
        """
        Detects if a transaction is fraudulent.
        """
        if variant == "A":
            return self._pure_llm_reasoning(transaction)
        elif variant == "B":
            return self._hybrid_reasoning(transaction)
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def _pure_llm_reasoning(self, transaction):
        """
        Uses LLM for pure reasoning (or simulates if LLM service is not provided).
        """
        if self.llm_service:
            try:
                # Convert transaction (pd.Series) to a string representation for the LLM
                transaction_str = transaction.to_json()
                prediction_str = self.llm_service.generate_detection_prediction(transaction_str)
                prediction = int(prediction_str)
                # LLMs don't typically provide a confidence score directly,
                # so we can either simulate it or assume high confidence for a direct prediction.
                confidence = 0.9 # Assuming high confidence for a direct LLM prediction
                return prediction, confidence
            except Exception as e:
                print(f"Error calling LLM for detection: {e}")
                # Fallback to random if LLM call fails
                return random.choice([0, 1]), random.random()
        else:
            # Fallback to random simulation if no LLM service is provided
            return random.choice([0, 1]), random.random()

    def _hybrid_reasoning(self, transaction):
        """
        Combines LLM reasoning (or simulation) with expert rules.
        """
        llm_prediction, llm_confidence = self._pure_llm_reasoning(transaction)

        if self.expert_rules:
            rule_prediction, rule_confidence = self.expert_rules(transaction)
            final_prediction = int(round(0.5 * llm_prediction + 0.5 * rule_prediction))
            final_confidence = 0.5 * llm_confidence + 0.5 * rule_confidence
            return final_prediction, final_confidence
        else:
            return llm_prediction, llm_confidence

def expert_rules_creditcard(transaction):
    """
    Expert rules for the creditcard dataset.
    """
    if "scaled_amount" in transaction and transaction["scaled_amount"] > 2.0:
        return 1, 0.7
    if "V17" in transaction and transaction["V17"] < -3.0:
        return 1, 0.8
    if "V14" in transaction and transaction["V14"] < -2.5:
        return 1, 0.8
    return 0, 0.5

def expert_rules_paysim(transaction):
    """
    Placeholder expert rules for the PaySim dataset.
    """
    if transaction.get('type_TRANSFER', 0) == 1 and transaction['newbalanceOrig'] == 0 and transaction['amount'] > 100000:
        return 1, 0.9
    if transaction.get('isFlaggedFraud', 0) == 1:
        return 1, 1.0
    return 0, 0.5

def expert_rules_card_transdata(transaction):
    """
    Placeholder expert rules for the card_transdata dataset.
    """
    # This dataset doesn't have many obvious rule-based features after placeholder preprocessing
    # In a real scenario, we'd use the original categorical features.
    return random.choice([0, 1]), random.random()

def get_expert_rules_function(dataset_name):
    """Returns the appropriate expert rules function for a given dataset."""
    if dataset_name == "creditcard":
        return expert_rules_creditcard
    elif dataset_name == "paysim":
        return expert_rules_paysim
    elif dataset_name == "card_transdata":
        return expert_rules_card_transdata
    else:
        return None
