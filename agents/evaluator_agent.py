from sklearn.metrics import precision_score, confusion_matrix
import random

class EvaluatorAgent:
    """
    An agent that evaluates the performance of the detection and explanation agents.
    """

    def __init__(self):
        """
        Initializes the evaluator agent.
        """
        self.y_true = []
        self.y_pred = []

    def evaluate(self, detection_result, ground_truth):
        """
        Evaluates the detection result and returns a reward.

        Args:
            detection_result (tuple): The result from the detection agent (prediction, confidence).
            ground_truth (int): The actual class of the transaction (1 for fraud, 0 for not fraud).

        Returns:
            float: The reward for the A/B agent.
        """
        prediction, _ = detection_result
        self.y_true.append(ground_truth)
        self.y_pred.append(prediction)

        if prediction == ground_truth:
            return 1.0  # Reward for correct prediction
        else:
            return 0.0  # No reward for incorrect prediction

    def get_metrics(self):
        """
        Calculates and returns the performance metrics.

        Returns:
            dict: A dictionary of performance metrics.
        """
        if not self.y_true:
            return {
                "precision": 0,
                "false_positives": 0,
                "trust_metric": 0,
                "total_transactions": 0,
            }

        tn, fp, fn, tp = confusion_matrix(self.y_true, self.y_pred, labels=[0, 1]).ravel()
        precision = precision_score(self.y_true, self.y_pred, zero_division=0)
        
        return {
            "precision": precision,
            "false_positives": fp,
            "true_positives": tp,
            "false_negatives": fn,
            "true_negatives": tn,
            "trust_metric": random.random(),  # Simulated trust metric
            "total_transactions": len(self.y_true),
        }
