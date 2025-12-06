import numpy as np
from sentence_transformers import SentenceTransformer,util
from sentence_transformers.util import cos_sim
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Union, Dict, Any

class MultiParamRAGEvaluator:
    def __init__(self, state):
        self.state = state
        self.embedder = SentenceTransformer("multi-qa-mpnet-base-dot-v1")
        # Operator mapping (natural to Rego form)
        self.operator_map = {
            "equals": "==",
            "not equals": "!=",
            "greater than": ">",
            "less than": "<",
            "in": "in"
        }

    # -------------------------
    # Utility: embedding similarity
    # -------------------------
    def semantic_similarity(self, a: str, b: str) -> float:
        """Calculate semantic similarity between two texts."""
        emb_a = self.embedder.encode([a], convert_to_numpy=True)
        emb_b = self.embedder.encode([b], convert_to_numpy=True)
        return float(cosine_similarity(emb_a, emb_b)[0][0])

    def batch_semantic_similarity(self, texts: List[str], reference: str) -> List[float]:
        """Calculate semantic similarity between a list of texts and a reference text."""
        if not texts:
            return []

        # Encode all texts at once for efficiency
        text_embeddings = self.embedder.encode(texts, convert_to_numpy=True)
        ref_embedding = self.embedder.encode([reference], convert_to_numpy=True)

        # Calculate similarities
        similarities = cosine_similarity(text_embeddings, ref_embedding)
        return similarities.flatten().tolist()

    # -------------------------
    # Retrieval metrics
    # -------------------------
    def top_k_accuracy(self, retrieved_contexts: List[str], ground_truth: Union[str, List[str]],
                      k: int = None, threshold: float = 0.8) -> float:
        """
        Calculate top-k accuracy for retrieved contexts.

        Args:
            retrieved_contexts: List of retrieved document texts
            ground_truth: Ground truth document(s) - can be single string or list
            k: Number of top results to consider (if None, considers all)
            threshold: Similarity threshold for considering a match

        Returns:
            1.0 if any of the top-k retrieved contexts is relevant, 0.0 otherwise
        """
        if not retrieved_contexts:
            return 0.0

        # Handle single ground truth or multiple ground truths
        if isinstance(ground_truth, str):
            ground_truths = [ground_truth]
        else:
            ground_truths = ground_truth

        # Determine k
        if k is None:
            k = len(retrieved_contexts)
        else:
            k = min(k, len(retrieved_contexts))

        # Check top-k retrieved contexts
        top_k_contexts = retrieved_contexts[:k]

        # Check if any top-k context matches any ground truth
        for context in top_k_contexts:
            for gt in ground_truths:
                if self.semantic_similarity(context, gt) >= threshold:
                    return 1.0

        return 0.0

    def mrr_score(self, retrieved_contexts: List[str], ground_truth: Union[str, List[str]],
                  threshold: float = 0.8) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR) for retrieved contexts.

        Args:
            retrieved_contexts: List of retrieved document texts in ranking order
            ground_truth: Ground truth document(s) - can be single string or list
            threshold: Similarity threshold for considering a match

        Returns:
            Reciprocal rank of the first relevant document, 0.0 if none found
        """
        if not retrieved_contexts:
            return 0.0

        # Handle single ground truth or multiple ground truths
        if isinstance(ground_truth, str):
            ground_truths = [ground_truth]
        else:
            ground_truths = ground_truth

        # Find the rank of the first relevant document
        for rank, context in enumerate(retrieved_contexts, start=1):
            for gt in ground_truths:
                if self.semantic_similarity(context, gt) >= threshold:
                    return 1.0 / rank

        return 0.0

    def extract_values(self, value_field):
        """
        Normalize the value field to a list of strings, regardless of whether it's:
        - a single string or int
        - a list of strings/ints
        - a stringified list (e.g., "[barred, not_barred]")
        """
        if value_field is None:
            return []

        # If it's a list (already parsed), just return stringified elements
        if isinstance(value_field, list):
            return [str(v).lower() for v in value_field]

        # If it's a single value (str/int/float)
        if isinstance(value_field, (str, int, float)):
            val_str = str(value_field).strip()

            # If it looks like a list string, try to parse individual elements
            if val_str.startswith("[") and val_str.endswith("]"):
                return [v.strip().lower() for v in re.findall(r'[\w\.-]+', val_str)]

            # Otherwise, treat it as a single value
            return [val_str.lower()]

        return []

    def compute_faithfulness(self, generated_policy: str, context) -> tuple[float, dict, list]:
      """
      Faithfulness: does the policy reflect the structured context (LLM context)?
      """
      results = {}
      missing = []
      vendor = self.state.vendor
      for param_details in context:
          # Vendor check
          pname = param_details["Attribute"].lower()
          param_scores = {}
          mo_type = param_details["MOType"].lower()
          print("pname, no_type", pname,mo_type)
          if vendor != "Generic":
              vendor_score = 0.25 if vendor and vendor in generated_policy.lower() else 0.0
              if vendor_score == 0.0:
                missing.append(f"{param_details["Attribute"]} vendor missing")
              results["vendor"] = vendor_score
              value = param_details["Value"]
              operator = param_details["Operation"].lower()
          # Name
          param_scores["name"] = 0.25 if pname in generated_policy.lower() else 0.0
          if param_scores["name"] == 0.0:
              missing.append(f"{param_details["Attribute"]} name missing")

          # MO Type
          if len(self.state.parameters) == 1 or vendor == "Generic":
            param_scores["mo_type"] = 0.25 if mo_type in generated_policy.lower() else 0.0
            if param_scores["mo_type"] == 0.0:
              missing.append(f"{param_details["Attribute"]} → mo_type missing")
          if vendor != "Generic":
              value_score = 0.0
              value_items = self.extract_values(value)

              # Match if *any* value appears in the policy
              if value_items:
                matched = all(val in generated_policy.lower() for val in value_items)
                if matched:
                  value_score = 0.25
                else:
                  missing.append("value missing")
              else:
                value_score = 0.0

              param_scores["value"] = value_score

              # Operator (mapped Rego operator also allowed)
              if operator:
                  rego_op = self.operator_map.get(operator, operator)
                  if (operator in generated_policy.lower()) or (rego_op in generated_policy):
                      param_scores["operator"] = 0.25
                  else:
                      param_scores["operator"] = 0.0
                      missing.append(f"operator missing ({operator}/{rego_op})")
              else:
                  param_scores["operator"] = 0.0
          
          results[f"{param_details["Attribute"]}"] = param_scores
          results[f"{param_details["Attribute"]}"]["Missing Fields"] = missing
          print("Results", results)
      # Average across params only
      flat_scores = []
      for k, v in results.items():
          if k != 'vendor':
              # normalize each parameter score to 1.0 max
              if len(self.state.parameters) == 1 and vendor != "Generic":
                param_total = v["name"] + v["mo_type"] + v["value"] + v["operator"]
                param_score = param_total / 1
              elif len(self.state.parameters) > 1 and vendor != "Generic":
                param_total = v["name"] + v["value"] + v["operator"]
                param_score = param_total / 0.75
              else:
                param_total = v["name"] + v["mo_type"]
                param_score = param_total / 0.5
              flat_scores.append(param_score)
              
      print("After flat_scores", flat_scores)
      avg_score = sum(flat_scores) / len(flat_scores) if flat_scores else 0.0
      return avg_score, results


    def compute_relevancy(self, generated_policy: str) -> tuple[float, dict, list]:
        """
        Relevancy: does the policy reflect the user query?
        (uses same structure, but treats user query as reference instead of LLM context)
        """
        results = {}
        missing = []
        param_scores = {}
        vendor = self.state.vendor

        for param in self.state.parameters:
            # Vendor check
            pname = param.param_name.lower()
            mo_type = param.mo_type.lower()
            print("Before entering not generic")
            if vendor != "Generic":
                vendor_score = 0.25 if vendor and vendor in generated_policy.lower() else 0.0
                if vendor_score == 0.0:
                    missing.append("vendor misssing")
                results["vendor"] = vendor_score
                value = str(param.value).lower() if param.value else None
                operator = param.operator.lower() if param.operator else None

            # Name
            param_scores["name"] = 0.25 if pname in generated_policy.lower() else 0.0
            if param_scores["name"] == 0.0:
                missing.append("Parameter name missing")

            # MO Type
            print("Before motype")
            if(len(self.state.parameters) == 1) or vendor == "Generic":
              param_scores["mo_type"] = 0.25 if mo_type in generated_policy.lower() else 0.0
              if param_scores["mo_type"] == 0.0:
                missing.append("mo_type missing")
            if vendor != "Generic":
                value_score = 0.0
                value_items = self.extract_values(value)

                # Match if *any* value appears in the policy
                if value_items:
                  matched = all(val in generated_policy.lower() for val in value_items)
                  if matched:
                    value_score = 0.25
                  else:
                    missing.append("value missing")
                else:
                  value_score = 0.0
                param_scores["value"] = value_score

                # Operator (mapped Rego operator also allowed)
                if operator:
                    rego_op = self.operator_map.get(operator, operator)
                    if (operator in generated_policy.lower()) or (rego_op in generated_policy):
                        param_scores["operator"] = 0.25
                    else:
                        param_scores["operator"] = 0.0
                        missing.append("operator missing ({operator}/{rego_op})")
                else:
                    param_scores["operator"] = 0.0

            results[pname] = param_scores

        print("REsults", results)
        # Average across params only
        flat_scores = []
        for k, v in results.items():
            if k != 'vendor':
                # normalize each parameter score to 1.0 max
                if len(self.state.parameters) == 1 and vendor != "Generic":
                  param_total = v["name"] + v["mo_type"] + v["value"] + v["operator"]
                  param_score = param_total / 1
                elif len(self.state.parameters) > 1 and vendor != "Generic":
                  param_total = v["name"] + v["value"] + v["operator"]
                  param_score = param_total/0.75
                else:
                  param_total = v["name"] +  v["mo_type"] 
                  param_score = param_total/0.5
                flat_scores.append(param_score)
        print("Flat scores",flat_scores)

        avg_score = sum(flat_scores) / len(flat_scores) if flat_scores else 0.0
        results[pname]["Missing Fields"] = missing

        return avg_score, results

    def evaluate_retrieval(self, ground_truth: Union[str, List[str]],
                          retrieved_contexts: List[str],
                          k_values: List[int] = [1, 3, 5, 10],
                          threshold: float = 0.8) -> Dict[str, Any]:
        """
        Comprehensive evaluation of retrieval performance.

        Args:
            ground_truth: Ground truth document(s)
            retrieved_contexts: List of retrieved document texts
            k_values: List of k values to evaluate
            threshold: Similarity threshold for considering a match

        Returns:
            Dictionary with all evaluation metrics
        """
        print("Evaluate_retrieval")
        if not retrieved_contexts or len(retrieved_contexts) == 0:
            return {"error": "No documents were retrieved. Evaluation aborted."}

        results = {}
        print("inside retrieval")
 
        # Calculate MRR (only one value needed)
        results["MRR"] = self.mrr_score(retrieved_contexts, ground_truth, threshold)

        # Calculate metrics for different k values
        for k in k_values:
            if k <= len(retrieved_contexts):
                results[f"Top_{k}_Accuracy"] = self.top_k_accuracy(
                    retrieved_contexts, ground_truth, k, threshold
                )
        print("Retrieval results", results)
        return results

    # -------------------------
    # Main evaluation
    # -------------------------
    def evaluate_generation(self, generated_policy: str, context):
        vendor = self.state.vendor
        faithfulness, faith_details = self.compute_faithfulness(generated_policy, context)
        relevancy, rel_details = self.compute_relevancy(generated_policy)
        gen_metrics = {"Faithfulness" : faithfulness, "Relevancy" : relevancy}
        return gen_metrics, faith_details, rel_details