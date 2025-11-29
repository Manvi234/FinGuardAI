import random
from utils.rag import get_rag_retriever
from utils.llm_service import LLMService
from agents.detection_agent import get_expert_rules_function # To access specific rule logic if needed for numeric breakdown

class ExplanationAgent:
    """
    An agent that generates explanations for flagged transactions.
    """

    def __init__(self, rag_retriever=None, llm_service: LLMService = None, expert_rules_func=None):
        """
        Initializes the explanation agent.
        """
        self.rag_retriever = rag_retriever if rag_retriever else get_rag_retriever()
        self.llm_service = llm_service
        self.expert_rules_func = expert_rules_func

    def explain(self, transaction, variant, detection_result, selected_dataset_name):
        """
        Generates an explanation for a transaction.
        """
        if variant == "C":
            return self._numeric_breakdown(transaction, detection_result, selected_dataset_name)
        elif variant == "D":
            return self._narrative_explanation(transaction, detection_result)
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def _numeric_breakdown(self, transaction, detection_result, selected_dataset_name):
        """
        Generates a numeric risk-factor breakdown.
        """
        prediction, confidence = detection_result
        if not prediction:
            return "No risk detected."

        explanation = "Risk Factor Breakdown:\n"
        
        # Use the specific expert rules function for the current dataset to generate breakdown
        if self.expert_rules_func:
            # We need to call the expert_rules_func to see which rules triggered
            # This is a simplified way; a more robust system might have rules return explanations directly.
            rule_prediction, rule_confidence = self.expert_rules_func(transaction)
            
            if selected_dataset_name == "creditcard":
                if "scaled_amount" in transaction and transaction["scaled_amount"] > 2.0:
                    explanation += f"- High transaction amount: {transaction['scaled_amount']:.2f} (Confidence: 0.7)\n"
                if "V17" in transaction and transaction["V17"] < -3.0:
                    explanation += f"- Suspicious V17 value: {transaction['V17']:.2f} (Confidence: 0.8)\n"
                if "V14" in transaction and transaction["V14"] < -2.5:
                    explanation += f"- Suspicious V14 value: {transaction['V14']:.2f} (Confidence: 0.8)\n"
            elif selected_dataset_name == "paysim":
                if transaction.get('type_TRANSFER', 0) == 1 and transaction['newbalanceOrig'] == 0 and transaction['amount'] > 100000:
                    explanation += f"- Large transfer draining account (Amount: {transaction['amount']:.2f})\n"
                if transaction.get('isFlaggedFraud', 0) == 1:
                    explanation += f"- Transaction flagged by system (isFlaggedFraud: 1)\n"
            # Add more dataset specific rules here if needed
        
        explanation += f"\nOverall Confidence: {confidence:.2f}"
        return explanation


    def _narrative_explanation(self, transaction, detection_result):
        """
        Generates a coherent narrative explanation (RAG-enhanced) using LLM.
        """
        prediction, confidence = detection_result
        transaction_str = transaction.to_json()

        if not prediction:
            if self.llm_service:
                try:
                    return self.llm_service.generate_narrative_explanation(transaction_str, "N/A", "Not Fraudulent")
                except Exception as e:
                    print(f"Error calling LLM for non-fraud narrative: {e}")
                    return "The transaction appears to be legitimate (LLM failed to generate narrative)."
            else:
                return "The transaction appears to be legitimate."

        # Simulate RAG-enhanced narrative generation
        query = f"Suspicious transaction data: {transaction_str}"
        retrieved_docs = self.rag_retriever.retrieve(query, k=1)
        rag_context = retrieved_docs[0] if retrieved_docs else "No relevant documents found."

        if self.llm_service:
            try:
                return self.llm_service.generate_narrative_explanation(transaction_str, rag_context, f"Fraudulent (Confidence: {confidence:.2f})")
            except Exception as e:
                print(f"Error calling LLM for fraud narrative: {e}")
                return (f"This transaction has been flagged as potentially fraudulent with a confidence of {confidence:.2f}. "
                        f"Supporting evidence from our knowledge base:\n'{rag_context[:500]}...' (LLM failed to generate narrative)")
        else:
            narrative = (f"This transaction has been flagged as potentially fraudulent with a confidence of {confidence:.2f}. "
                         f"The transaction exhibits characteristics similar to previously reported fraudulent activities. ")
            if retrieved_docs:
                narrative += f"\n\nSupporting evidence from our knowledge base:\n'{retrieved_docs[0][:500]}...'"
            return narrative
