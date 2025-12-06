import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Union, Dict, Any

class MultiParamRAGEvaluator:
     def __init__(self, state):
         self.state = state
         self.embedder = SentenceTransformer("multi-qa-mpnet-base-dot-v1")

#         # Operator mapping (natural to Rego form)
         self.operator_map = {
             "equals": "==",
             "not equals": "!=",
             "greater than": ">",
             "less than": "<",
             "in": "in"
         }

#     # -------------------------
#     # Utility: embedding similarity
#     # -------------------------
     def semantic_similarity(self, a: str, b: str) -> float:
         """Calculate semantic similarity between two texts."""
         emb_a = self.embedder.encode([a], convert_to_numpy=True)
         emb_b = self.embedder.encode([b], convert_to_numpy=True)
         return float(cosine_similarity(emb_a, emb_b)[0][0])

     def batch_semantic_similarity(self, texts: List[str], reference:
 str) -> List[float]:
         """Calculate semantic similarity between a list of texts and a reference text."""
         if not texts:
             return []

         text_embeddings = self.embedder.encode(texts, convert_to_numpy=True)
         ref_embedding = self.embedder.encode([reference], convert_to_numpy=True)
         similarities = cosine_similarity(text_embeddings, ref_embedding)
         return similarities.flatten().tolist()

#     # -------------------------
#     # Retrieval metrics
#     # -------------------------
     def top_k_accuracy(
         self,
         retrieved_contexts: List[str],
         ground_truth: Union[str, List[str]],
         k: int = None,
         threshold: float = 0.8
     ) -> float:
         if not retrieved_contexts:
             return 0.0

         ground_truths = [ground_truth] if isinstance(ground_truth,
 str) else ground_truth
         k = min(k or len(retrieved_contexts), len(retrieved_contexts))
         top_k_contexts = retrieved_contexts[:k]

         for context in top_k_contexts:
             for gt in ground_truths:
                 if self.semantic_similarity(context, gt) >= threshold:
                     return 1.0
         return 0.0

     def mrr_score(
         self,
         retrieved_contexts: List[str],
         ground_truth: Union[str, List[str]],
         threshold: float = 0.8
     ) -> float:
         if not retrieved_contexts:
             return 0.0
         print("Ground truth", ground_truth)
         ground_truths = [ground_truth] if isinstance(ground_truth,
 str) else ground_truth
         for rank, context in enumerate(retrieved_contexts, start=1):
             for gt in ground_truths:
                 if self.semantic_similarity(context, gt) >= threshold:
                     return 1.0 / rank
         return 0.0

#     # -------------------------
#     # Helper: normalize value field
#     # -------------------------
     def extract_values(self, value_field):
         if value_field is None:
             return []

         if isinstance(value_field, list):
             return [str(v).lower() for v in value_field]

         if isinstance(value_field, (str, int, float)):
             val_str = str(value_field).strip()
             if val_str.startswith("[") and val_str.endswith("]"):
                 return [v.strip().lower() for v in re.findall(r'[\w\.-]+', val_str)]
             return [val_str.lower()]

         return []

     # -------------------------
     # Faithfulness computation
     # -------------------------
     def compute_faithfulness(
         self, generated_policy: str, context: List[Dict[str, Any]]
     ) -> tuple[float, dict, list]:
         results = {}
         vendor = self.state.vendor
         policy_lower = generated_policy.lower() if generated_policy else ""
         missing = []

         # Vendor check
         if vendor != "Generic":
             vendor_score = 0.25 if vendor.lower() in policy_lower else 0.0
             results["vendor"] = {"score": vendor_score}
             if vendor_score == 0.0:
                 missing.append(f"vendor '{vendor}' missing")
         else:
             results["vendor"] = {"score": 0.0}

         # Parameter evaluation
         for param_details in context:
             pname = param_details["Attribute"].lower()
             mo_type = param_details["MOType"].lower()
             value = param_details.get("Value")
             operator = param_details.get("Operation", "").lower()

             param_scores = {"name": 0.0, "mo_type": 0.0, "value": 0.0,
 "operator": 0.0}
             missing_fields = []

             # Name check
             if pname in policy_lower:
                 param_scores["name"] = 0.25
             else:
                 missing_fields.append(f"{pname} name missing")

             # MO Type (only if single param)
             if len(self.state.parameters) == 1:
                 if mo_type in policy_lower:
                     param_scores["mo_type"] = 0.25
                 else:
                     missing_fields.append(f"{pname} mo_type missing")

             # Vendor-specific checks
             if vendor != "Generic":
                 value_items = self.extract_values(value)
                 if value_items:
                     matched = all(val in policy_lower for val in value_items)
                     param_scores["value"] = 0.25 if matched else 0.0
                     if not matched:
                         missing_fields.append(f"{pname} value missing({value_items})")
                 else:
                     missing_fields.append(f"{pname} value missing")

                 if operator:
                     rego_op = self.operator_map.get(operator, operator)
                     if (operator in policy_lower) or (rego_op in policy_lower):
                         param_scores["operator"] = 0.25
                     else:
                         missing_fields.append(f"{pname} operator missing ({operator}/{rego_op})")
                 else:
                     missing_fields.append(f"{pname} operator missing")

             results[pname] = {"scores": param_scores, "MissingFields": missing_fields}

         # Normalize
         flat_scores = []
         for pname, pdata in results.items():
             if pname == "vendor":
                 continue
             v = pdata["scores"]
             total = v["name"] + v["mo_type"] + v["value"] + v["operator"]

             if len(self.state.parameters) == 1 and vendor != "Generic":
                 denom = 1
             elif len(self.state.parameters) > 1 and vendor != "Generic":
                 denom = 0.75
             else:
                 denom = 0.5

             flat_scores.append(total / denom if denom else 0.0)

         avg_score = sum(flat_scores) / len(flat_scores) if flat_scores else 0.0
         all_missing = [m for v in results.values() if "Missing Fields"in v for m in v["Missing Fields"]]

         return avg_score, results, all_missing

     # -------------------------
     # Relevancy computation
     # -------------------------
     def compute_relevancy(self, generated_policy: str) -> tuple[float, dict, list]:
         results = {}
         vendor = self.state.vendor
         policy_lower = generated_policy.lower() if generated_policy else ""
         missing = []

         if vendor != "Generic":
             vendor_score = 0.25 if vendor.lower() in policy_lower else 0.0
             results["vendor"] = {"score": vendor_score}
             if vendor_score == 0.0:
                 missing.append(f"vendor '{vendor}' missing")
         else:
             results["vendor"] = {"score": 0.0}

         for param in self.state.parameters:
             pname = param.param_name.lower()
             mo_type = param.mo_type.lower()
             value = param.value
             operator = (param.operator or "").lower()

             param_scores = {"name": 0.0, "mo_type": 0.0, "value": 0.0,"operator": 0.0}
             missing_fields = []

             if pname in policy_lower:
                 param_scores["name"] = 0.25
             else:
                 missing_fields.append(f"{pname} name missing")

             if len(self.state.parameters) == 1:
                 if mo_type in policy_lower:
                     param_scores["mo_type"] = 0.25
                 else:
                     missing_fields.append(f"{pname} mo_type missing")

             if vendor != "Generic":
                 value_items = self.extract_values(value)
                 if value_items:
                     matched = all(val in policy_lower for val in value_items)
                     param_scores["value"] = 0.25 if matched else 0.0
                     if not matched:
                         missing_fields.append(f"{pname} value missing({value_items})")
                 else:
                     missing_fields.append(f"{pname} value missing")

                 if operator:
                     rego_op = self.operator_map.get(operator, operator)
                     if (operator in policy_lower) or (rego_op in policy_lower):
                         param_scores["operator"] = 0.25
                     else:
                         missing_fields.append(f"{pname} operator missing ({operator}/{rego_op})")
                 else:
                     missing_fields.append(f"{pname} operator missing")

             results[pname] = {"scores": param_scores, "MissingFields": missing_fields}

         flat_scores = []
         for pname, pdata in results.items():
             if pname == "vendor":
                 continue
             v = pdata["scores"]
             total = v["name"] + v["mo_type"] + v["value"] + v["operator"]

             if len(self.state.parameters) == 1 and vendor != "Generic":
                 denom = 1
             elif len(self.state.parameters) > 1 and vendor != "Generic":
                 denom = 0.75
             else:
                 denom = 0.5

             flat_scores.append(total / denom if denom else 0.0)

         avg_score = sum(flat_scores) / len(flat_scores) if flat_scores else 0.0
         all_missing = [m for v in results.values() if "Missing Fields"in v for m in v["Missing Fields"]]

         return avg_score, results, all_missing

     # -------------------------
     # Retrieval Evaluation
     # -------------------------
     def evaluate_retrieval(
         self,
         ground_truth: Union[str, List[str]],
         retrieved_contexts: List[str],
         k_values: List[int] = [1, 3, 5, 10],
         threshold: float = 0.8
     ) -> Dict[str, Any]:
         if not retrieved_contexts:
             return {"error": "No documents were retrieved. Evaluation aborted."}

         results = {}
         results["MRR"] = self.mrr_score(retrieved_contexts,ground_truth, threshold)

         for k in k_values:
             if k <= len(retrieved_contexts):
                 results[f"Top_{k}_Accuracy"] = self.top_k_accuracy(
                     retrieved_contexts, ground_truth, k, threshold
                 )

         return results

     # -------------------------
     # Main Evaluation
     # -------------------------
     def evaluate_generation(self, generated_policy: str, context):
         faithfulness, faith_details, _ = self.compute_faithfulness(generated_policy, context)
         relevancy, rel_details, _ = self.compute_relevancy(generated_policy)
         gen_metrics = {"Faithfulness": faithfulness, "Relevancy": relevancy}
         return gen_metrics, faith_details, rel_details

# file: multi_param_rag_evaluator.py
#import re
#import numpy as np
#from sentence_transformers import SentenceTransformer
#from sklearn.metrics.pairwise import cosine_similarity
#from typing import List, Union, Dict, Any

#class MultiParamRAGEvaluator:
#    def __init__(self, state):
#        self.state = state
#        self.embedder = SentenceTransformer("multi-qa-mpnet-base-dot-v1")
        
        # Operator mapping (natural to Rego form)
#        self.operator_map = {
#            "equals": "==",
#            "not equals": "!=",
#            "greater than": ">",
#            "less than": "<",
#            "in": "in"
#        }

    # -------------------------
    # Utility: embedding similarity
    # -------------------------
#    def semantic_similarity(self, a: str, b: str) -> float:
#        """Calculate semantic similarity between two texts."""
#        emb_a = self.embedder.encode([a], convert_to_numpy=True)
#        emb_b = self.embedder.encode([b], convert_to_numpy=True)
#        return float(cosine_similarity(emb_a, emb_b)[0][0])

#    def batch_semantic_similarity(self, texts: List[str], reference: str) -> List[float]:
#        """Calculate semantic similarity between a list of texts and a reference text."""
#        if not texts:
#            return []
        
#        text_embeddings = self.embedder.encode(texts, convert_to_numpy=True)
#        ref_embedding = self.embedder.encode([reference], convert_to_numpy=True)
#        similarities = cosine_similarity(text_embeddings, ref_embedding)
#        return similarities.flatten().tolist()

    # -------------------------
    # Retrieval metrics
    # -------------------------
#    def top_k_accuracy(
#        self,
#        retrieved_contexts: List[str],
#        ground_truth: Union[str, List[str]],
#        k: int = None,
#        threshold: float = 0.8
#    ) -> float:
#        if not retrieved_contexts:
#            return 0.0
        
#        ground_truths = [ground_truth] if isinstance(ground_truth, str) else ground_truth
#        k = min(k or len(retrieved_contexts), len(retrieved_contexts))
#        top_k_contexts = retrieved_contexts[:k]
        
#        for context in top_k_contexts:
#            for gt in ground_truths:
#                if self.semantic_similarity(context, gt) >= threshold:
#                    return 1.0
#        return 0.0

#    def mrr_score(
#        self,
#        retrieved_contexts: List[str],
#        ground_truth: Union[str, List[str]],
#        threshold: float = 0.8
#    ) -> float:
#        if not retrieved_contexts:
#            return 0.0
        
#        ground_truths = [ground_truth] if isinstance(ground_truth, str) else ground_truth
#        for rank, context in enumerate(retrieved_contexts, start=1):
#            for gt in ground_truths:
#                if self.semantic_similarity(context, gt) >= threshold:
#                    return 1.0 / rank
#        return 0.0

    # -------------------------
    # Helper: normalize value field
    # -------------------------
#    def extract_values(self, value_field):
#        """Extract values and return as list. Safe for string formatting."""
#        if value_field is None:
#            return []
        
#        if isinstance(value_field, list):
#            return [str(v).lower() for v in value_field]
        
#        if isinstance(value_field, (str, int, float)):
#            val_str = str(value_field).strip()
#            if val_str.startswith("[") and val_str.endswith("]"):
#                return [v.strip().lower() for v in re.findall(r'[\w\.-]+', val_str)]
#            return [val_str.lower()]
        
#        return []
    
#    def format_value_list(self, value_list):
#        """Safely format a list of values for display."""
#        if not value_list:
#            return "[]"
#        if len(value_list) == 1:
#            return str(value_list[0])
#        return "[" + ", ".join(str(v) for v in value_list) + "]"

    # -------------------------
    # Faithfulness computation - UPDATED LOGIC
    # -------------------------
#    def compute_faithfulness(
#        self, generated_policy: str, context: List[Dict[str, Any]]
#    ) -> tuple[float, dict, list]:
#        """
#        Faithfulness: Does the generated policy contain information from the retrieved context?
#        Only checks fields that are present in the context.
#        """
#        results = {}
#        vendor = self.state.vendor
#        policy_lower = generated_policy.lower() if generated_policy else ""
#        missing = []
        
        # Vendor check
#        if vendor != "Generic":
#            vendor_score = 0.25 if vendor.lower() in policy_lower else 0.0
#            results["vendor"] = {"score": vendor_score}
#            if vendor_score == 0.0:
#                missing.append(f"vendor '{vendor}' missing")
#        else:
#            results["vendor"] = {"score": 0.0}
        
        # Parameter evaluation - only check what's in context
#        for param_details in context:
#            pname = param_details["Attribute"].lower()
#            mo_type = param_details.get("MOType", "").lower()
#            value = param_details.get("Value")
#            operator = param_details.get("Operation", "")
            
#            param_scores = {"name": 0.0, "mo_type": 0.0, "value": 0.0, "operator": 0.0}
#            missing_fields = []
#            weights_used = []  # Track which fields are actually checked
            
            # Always check name
#            if pname in policy_lower:
#                param_scores["name"] = 1.0
#                weights_used.append("name")
#            else:
#                missing_fields.append(f"{pname} name missing")
#                weights_used.append("name")
            
            # Check MO Type if provided
#            if mo_type:
#                weights_used.append("mo_type")
#                if mo_type in policy_lower:
#                    param_scores["mo_type"] = 1.0
#                else:
#                    missing_fields.append(f"{pname} mo_type '{mo_type}' missing")
            
            # Check Value if provided in context
#            value_items = self.extract_values(value)
#            if value_items:  # Only check if context has values
#                weights_used.append("value")
#                matched = all(val in policy_lower for val in value_items)
#                param_scores["value"] = 1.0 if matched else 0.0
#                if not matched:
#                    missing_fields.append(f"{pname} value missing ({self.format_value_list(value_items)})")
            
            # Check Operator if provided in context
#            if operator:  # Only check if context has operator
#                weights_used.append("operator")
#                operator_lower = operator.lower()
#                rego_op = self.operator_map.get(operator_lower, operator_lower)
#                if (operator_lower in policy_lower) or (rego_op in policy_lower):
#                    param_scores["operator"] = 1.0
#                else:
#                    missing_fields.append(f"{pname} operator missing ({operator}/{rego_op})")
            
#            results[pname] = {
#                "scores": param_scores, 
#                "MissingFields": missing_fields,
#                "weights_used": weights_used  # For debugging
#            }
        
        # Normalize scores based on what was actually checked
#        flat_scores = []
#        for pname, pdata in results.items():
#            if pname == "vendor":
#                continue
            
#            weights = pdata.get("weights_used", [])
#            if not weights:
#                continue
                
            # Calculate score based only on fields that were checked
#            total = sum(pdata["scores"][w] for w in weights)
#            param_score = total / len(weights) if weights else 0.0
#            flat_scores.append(param_score)
        
#        avg_score = sum(flat_scores) / len(flat_scores) if flat_scores else 0.0
#        all_missing = [m for v in results.values() if "MissingFields" in v for m in v["MissingFields"]]
        
#        return avg_score, results, all_missing

    # -------------------------
    # Relevancy computation - UPDATED LOGIC
    # -------------------------
#    def compute_relevancy(self, generated_policy: str) -> tuple[float, dict, list]:
#        """
#        Relevancy: Does the generated policy contain all the required information from user query?
#        Checks all fields from state.parameters (user requirements).
#        """
#        results = {}
#        vendor = self.state.vendor
#        policy_lower = generated_policy.lower() if generated_policy else ""
#        missing = []
        
#        if vendor != "Generic":
#            vendor_score = 0.25 if vendor.lower() in policy_lower else 0.0
#            results["vendor"] = {"score": vendor_score}
#            if vendor_score == 0.0:
#                missing.append(f"vendor '{vendor}' missing")
#        else:
#            results["vendor"] = {"score": 0.0}
        
#        for param in self.state.parameters:
#            pname = param.param_name.lower()
#            mo_type = param.mo_type.lower()
#            value = param.value
#            operator = getattr(param, 'operator', None)
            
#            param_scores = {"name": 0.0, "mo_type": 0.0, "value": 0.0, "operator": 0.0}
#            missing_fields = []
#            weights_used = []
            
            # Always check name
#            weights_used.append("name")
#            if pname in policy_lower:
#                param_scores["name"] = 1.0
#            else:
#                missing_fields.append(f"{pname} name missing")
            
            # Always check mo_type if provided
#            if mo_type:
#                weights_used.append("mo_type")
#                if mo_type in policy_lower:
#                    param_scores["mo_type"] = 1.0
#                else:
#                    missing_fields.append(f"{pname} mo_type '{mo_type}' missing")
            
            # Check value if user provided it
#            value_items = self.extract_values(value)
#            if value_items:
#                weights_used.append("value")
#                matched = all(val in policy_lower for val in value_items)
#                param_scores["value"] = 1.0 if matched else 0.0
#                if not matched:
#                    missing_fields.append(f"{pname} value missing ({self.format_value_list(value_items)})")
            
            # Check operator if user provided it
#            if operator:
#                weights_used.append("operator")
#                operator_lower = str(operator).lower()
#                rego_op = self.operator_map.get(operator_lower, operator_lower)
#                if (operator_lower in policy_lower) or (rego_op in policy_lower):
#                    param_scores["operator"] = 1.0
#                else:
#                    missing_fields.append(f"{pname} operator missing ({operator}/{rego_op})")
            
#            results[pname] = {
#                "scores": param_scores, 
#                "MissingFields": missing_fields,
#                "weights_used": weights_used
#            }
        
        # Normalize scores based on what was checked
#        flat_scores = []
#        for pname, pdata in results.items():
#            if pname == "vendor":
#                continue
            
#            weights = pdata.get("weights_used", [])
#            if not weights:
#                continue
                
#            total = sum(pdata["scores"][w] for w in weights)
#            param_score = total / len(weights) if weights else 0.0
#            flat_scores.append(param_score)
        
#        avg_score = sum(flat_scores) / len(flat_scores) if flat_scores else 0.0
#        all_missing = [m for v in results.values() if "MissingFields" in v for m in v["MissingFields"]]
        
#        return avg_score, results, all_missing

    # -------------------------
    # Retrieval Evaluation
    # -------------------------
#    def evaluate_retrieval(
#        self,
#        ground_truth: Union[str, List[str]],
#        retrieved_contexts: List[str],
#        k_values: List[int] = [1, 3, 5, 10],
#        threshold: float = 0.8
#    ) -> Dict[str, Any]:
#        if not retrieved_contexts:
#            return {"error": "No documents were retrieved. Evaluation aborted."}
        
#        results = {}
#        results["MRR"] = self.mrr_score(retrieved_contexts, ground_truth, threshold)
        
#        for k in k_values:
#            if k <= len(retrieved_contexts):
#                results[f"Top_{k}_Accuracy"] = self.top_k_accuracy(
#                    retrieved_contexts, ground_truth, k, threshold
#                )
        
#        return results

    # -------------------------
    # Main Evaluation
    # -------------------------
#    def evaluate_generation(self, generated_policy: str, context):
#        faithfulness, faith_details, faith_missing = self.compute_faithfulness(generated_policy, context)
#        relevancy, rel_details, rel_missing = self.compute_relevancy(generated_policy)
#        gen_metrics = {
#            "Faithfulness": faithfulness, 
#            "Relevancy": relevancy,
#            "Faithfulness_Missing": faith_missing,
#            "Relevancy_Missing": rel_missing
#        }
#        return gen_metrics, faith_details, rel_details

