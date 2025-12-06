"""
DeepEval Integration for Rego Policy Evaluation
Uses DeepEval's LLM-based metrics to replace manual evaluation
"""

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    GEval
)
from deepeval.models.base_model import DeepEvalBaseLLM
from typing import List, Dict, Any, Optional, Union, Tuple
import json
import time
import re

from deepeval.metrics.answer_relevancy import AnswerRelevancyTemplate
from deepeval.metrics.faithfulness import FaithfulnessTemplate
from deepeval.metrics.g_eval import GEvalTemplate

class CustomAnswerRelevancyTemplate(AnswerRelevancyTemplate):
    @staticmethod
    def generate_prompt(self, input: str, actual_output: str) -> str:
        return f"""
You are an expert evaluator. Assess the **relevance** of the following Rego policy response to the given input.

---

**Input:**
{input}

**Response:**
{actual_output}

---

### Evaluation Criteria:

1. Does the response include a condition that compares `input.MOType` with a value (e.g., "{self.extract_mo_type(input)}")?
2. Does the response compare the input attribute `{self.extract_param_name(input)}` with the corresponding field in the data object?

### Scoring Instructions:

- Start with a score of **1.0**
- Deduct **0.25** for each missing or incorrect check
- Provide a **final score between 0 and 1**, and explain your reasoning

---

### Response Format:

**Score**: <float between 0 and 1>  
**Reasoning**: <your explanation>
"""

    def extract_param_name(self, input: str) -> str:
        # Simple heuristic to extract param_name from input
        match = re.search(r"full name (\w+)", input)
        return match.group(1) if match else "unknown"

    def extract_mo_type(self, input: str) -> str:
        match = re.search(r"MO Type (\w+)", input)
        return match.group(1) if match else "unknown"



class CustomFaithfulnessTemplate(FaithfulnessTemplate):
    @staticmethod
    def generate_prompt(self, test_case):
        return f"""
You are evaluating the faithfulness of a generated Rego policy.

Input Query:
{test_case.input}

Expected Output:
{test_case.expected_output}

Actual Output:
{test_case.actual_output}

Instructions:
Determine whether the actual output is faithful to the input query and expected output.
Specifically, check if the generated Rego code includes both 'cell' and 'mcc' in a meaningful and syntactically correct way.

Respond with a score between 0 and 1, and provide a reason for your score.
"""


class CustomGEvalTemplate(GEvalTemplate):
    @staticmethod
    def format(self, test_case):
        return f"""
You are evaluating the syntactic and structural quality of a generated Rego policy.

Input Query:
{test_case.input}

Expected Output:
A valid Rego policy that includes MOType and attribute in a meaningful way. The code should follow standard Rego syntax and structure, similar to this template:

---
package cellist

default allow := false

cell_obj contains obj if {{
    obj := data.cell[_]
    input["cell"]["<Attribute1>"] == obj["<Attribute1>"]
    input["cell"]["<Attribute2>"] == obj["<Attribute2>"]
}}
---

Actual Output:
{test_case.actual_output}

Instructions:
- Check if the actual output is syntactically valid Rego code.
- Ensure the code uses proper Rego constructs (e.g., `package`, `default`, rule definitions, `:=`, `==`, `some`, etc.).
- Verify that the structure aligns with the expected Rego pattern shown above.
- Confirm that attribute and motype are used correctly in the logic.

Respond with a score between 0 and 1, and provide a reason for your score.
"""

class MistralDeepEvalModel(DeepEvalBaseLLM):
    """
    Fixed wrapper for Mistral with DeepEval.
    Properly handles Pydantic schema objects.
    """
    
    def __init__(self, generator):
        self.generator = generator
        self.model_name = "mistral-7b-instruct-v0.3"
    
    def load_model(self):
        return self.generator.llm_model
    
    def generate(self, prompt: str, schema: Optional[Any] = None) -> Union[Any, Tuple[str, float]]:
        """
        Generate response using Mistral model.
        Properly handles DeepEval's Pydantic schema requirements.
        """
        if schema:
            # DeepEval needs a schema object back
            json_response = self._generate_json_response(prompt, schema)
            
            try:
                # Parse JSON
                parsed_json = json.loads(json_response)
                
                # Try to instantiate the schema with parsed data
                try:
                    return schema(**parsed_json)
                except TypeError as e:
                    # Schema fields don't match - try to map common patterns
                    return self._create_schema_with_field_mapping(schema, parsed_json)
                    
            except json.JSONDecodeError as e:
                print(f"JSON parsing failed: {e}")
                print(f"Response was: {json_response[:200]}")
                # Return fallback schema
                return self._create_fallback_schema(schema)
                
        else:
            # No schema needed - regular generation
            response = self.generator.generate_rego(prompt)
            return response, 0.0
    
    def _generate_json_response(self, prompt: str, schema: Any) -> str:
        """
        Generate JSON response optimized for the given schema.
        """
        # Inspect schema to understand expected fields
        expected_fields = self._get_schema_fields(schema)
        
        # Create example JSON based on expected fields
        example_json = self._create_example_json(expected_fields)
        
        # Enhanced prompt with clear JSON requirements
        json_prompt = f"""You are a JSON generator. You must respond with ONLY valid JSON.

{prompt}

Your response must be a valid JSON object with these fields: {', '.join(expected_fields.keys())}

Example format:
{example_json}

Important rules:
1. Return ONLY the JSON object, no other text
2. Use double quotes for strings
3. No trailing commas
4. Ensure proper escaping

JSON response:"""
        
        # Generate with multiple attempts
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                response = self.generator.generate_rego(json_prompt)
                
                # Clean and extract JSON
                cleaned = self._extract_json(response)
                
                # Validate
                json.loads(cleaned)
                
                return cleaned
                
            except json.JSONDecodeError:
                if attempt < max_attempts - 1:
                    # Add error feedback for next attempt
                    json_prompt += "\n\nPrevious attempt failed. Ensure you return ONLY valid JSON with proper quotes and no trailing commas."
                    continue
                else:
                    # Return minimal valid JSON based on schema
                    return self._create_minimal_json(expected_fields)
        
        return self._create_minimal_json(expected_fields)
    
    def _get_schema_fields(self, schema: Any) -> dict:
        """Extract expected fields from Pydantic schema."""
        fields = {}
        
        # Try to get fields from schema annotations
        if hasattr(schema, '__annotations__'):
            fields = schema.__annotations__.copy()
        elif hasattr(schema, 'model_fields'):
            # Pydantic v2
            fields = {name: field.annotation for name, field in schema.model_fields.items()}
        elif hasattr(schema, '__fields__'):
            # Pydantic v1
            fields = {name: field.type_ for name, field in schema.__fields__.items()}
        
        return fields
    
    def _create_example_json(self, fields: dict) -> str:
        """Create example JSON based on expected fields."""
        example = {}
        
        for field_name, field_type in fields.items():
            type_str = str(field_type).lower()
            
            if 'float' in type_str or 'int' in type_str:
                example[field_name] = 0.8
            elif 'bool' in type_str:
                example[field_name] = True
            elif 'list' in type_str:
                example[field_name] = []
            elif 'dict' in type_str:
                example[field_name] = {}
            else:
                # String or unknown - use string
                example[field_name] = "example value"
        
        return json.dumps(example, indent=2)
    
    def _create_minimal_json(self, fields: dict) -> str:
        """Create minimal valid JSON for given fields."""
        minimal = {}
        
        for field_name, field_type in fields.items():
            type_str = str(field_type).lower()
            
            if 'float' in type_str or 'int' in type_str:
                minimal[field_name] = 0.5
            elif 'bool' in type_str:
                minimal[field_name] = False
            elif 'list' in type_str:
                minimal[field_name] = []
            elif 'dict' in type_str:
                minimal[field_name] = {}
            else:
                minimal[field_name] = "Unable to evaluate"
        
        return json.dumps(minimal)
    
    def _extract_json(self, text: str) -> str:
        """Extract JSON from model output."""
        # Remove markdown code blocks
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        
        # Find JSON object
        start = text.find('{')
        end = text.rfind('}')
        
        if start != -1 and end != -1:
            text = text[start:end + 1]
        
        return text.strip()
    
    def _create_schema_with_field_mapping(self, schema: Any, parsed_json: dict) -> Any:
        """
        Try to create schema object with field mapping for common variations.
        """
        # Get expected fields
        expected_fields = self._get_schema_fields(schema)
        
        # Try common field name variations
        field_mappings = {
            'verdicts': ['verdict', 'verdicts', 'decisions'],
            'reason': ['reason', 'reasoning', 'explanation'],
            'score': ['score', 'rating', 'value'],
            'claims': ['claims', 'claim', 'statements'],
            'truths': ['truths', 'truth', 'facts']
        }
        
        mapped_data = {}
        
        for expected_field in expected_fields.keys():
            # Try direct match first
            if expected_field in parsed_json:
                mapped_data[expected_field] = parsed_json[expected_field]
            else:
                # Try variations
                variations = field_mappings.get(expected_field, [expected_field])
                for variation in variations:
                    if variation in parsed_json:
                        mapped_data[expected_field] = parsed_json[variation]
                        break
        
        try:
            return schema(**mapped_data)
        except:
            # Still failed, return fallback
            return self._create_fallback_schema(schema)
    
    def _create_fallback_schema(self, schema: Any) -> Any:
        """
        Create fallback schema object with safe default values.
        """
        expected_fields = self._get_schema_fields(schema)
        
        # Try different fallback patterns
        fallback_attempts = [
            # Pattern 1: Empty/minimal values
            self._create_empty_values(expected_fields),
            
            # Pattern 2: Common DeepEval patterns
            {'verdicts': [], 'reason': 'Evaluation could not be completed'},
            {'verdict': 'no', 'reason': 'Evaluation could not be completed'},
            {'score': 0.5, 'reason': 'Evaluation could not be completed'},
            {'claims': [], 'truths': []},
            
            # Pattern 3: Just try empty
            {}
        ]
        
        for fallback_data in fallback_attempts:
            try:
                return schema(**fallback_data)
            except:
                continue
        
        # Last resort - raise more informative error
        raise RuntimeError(
            f"Unable to create schema object.\n"
            f"Schema type: {schema}\n"
            f"Expected fields: {expected_fields}\n"
            f"Try using OpenAI model or simplify metrics."
        )
    
    def _create_empty_values(self, fields: dict) -> dict:
        """Create dict with empty/default values for all fields."""
        defaults = {}
        
        for field_name, field_type in fields.items():
            type_str = str(field_type).lower()
            
            if 'float' in type_str or 'int' in type_str:
                defaults[field_name] = 0.5
            elif 'bool' in type_str:
                defaults[field_name] = False
            elif 'list' in type_str:
                defaults[field_name] = []
            elif 'dict' in type_str:
                defaults[field_name] = {}
            else:
                defaults[field_name] = ""
        
        return defaults
    
    async def a_generate(self, prompt: str, schema: Optional[Any] = None) -> Union[Any, Tuple[str, float]]:
        return self.generate(prompt, schema=schema)
    
    def get_model_name(self) -> str:
        return self.model_name

class DeepEvalRegoEvaluator:
    """
    Enhanced evaluator using DeepEval metrics for Rego policy evaluation.
    """
    
    def __init__(self, generator, state, use_local_model: bool = True):
        """
        Args:
            generator: RegoGenerator instance
            state: Your state object
            use_local_model: If True, use your Mistral model for evaluation.
                           If False, use OpenAI (requires OPENAI_API_KEY env var)
        """
        self.generator = generator
        self.state = state
        self.use_local_model = use_local_model
        
        if use_local_model:
            self.eval_model = MistralDeepEvalModel(generator)
        else:
            # DeepEval will use OpenAI by default if no model specified
            self.eval_model = None
    
    def create_test_case(self,
                        query: str,
                        generated_policy: str,
                        context: List[Dict],
                        expected_output: Optional[str] = None,
                        retrieval_context: Optional[List[str]] = None) -> LLMTestCase:
        """
        Create a DeepEval test case from your Rego generation data.
        
        Args:
            query: User query
            generated_policy: Generated Rego policy
            context: Structured context used for generation
            expected_output: Optional ground truth policy
            retrieval_context: Optional retrieved documents
        """
        # Convert structured context to text format for DeepEval
        context_text = self._format_context(context)
        
        return LLMTestCase(
            input=query,
            actual_output=generated_policy,
            expected_output=expected_output,
            context=[context_text] if not retrieval_context else retrieval_context,
            retrieval_context=retrieval_context or [context_text]
        )
    
    def _format_context(self, context: List[Dict]) -> str:
        """Format structured context into readable text."""
        lines = []
        for param in context:
            lines.append(f"Parameter: {param.get('Attribute', 'N/A')}")
            lines.append(f"  MOType: {param.get('MOType', 'N/A')}")
            lines.append(f"  Value: {param.get('Value', 'N/A')}")
            lines.append(f"  Operation: {param.get('Operation', 'N/A')}")
        return "\n".join(lines)
    
    def get_metrics(self, 
                   include_faithfulness: bool = True,
                   include_relevancy: bool = True,
                   include_contextual: bool = True,
                   custom_criteria: Optional[Dict[str, str]] = None) -> List:
        """
        Get DeepEval metrics for evaluation.
        
        Args:
            include_faithfulness: Include faithfulness metric
            include_relevancy: Include answer relevancy metric
            include_contextual: Include contextual metrics (precision, recall)
            custom_criteria: Custom evaluation criteria for G-Eval
                           Example: {
                               "Correctness": "Is the Rego syntax correct?",
                               "Completeness": "Does it include all required fields?"
                           }
        """
        metrics = []

        #custom_template = CustomAnswerRelevancyTemplate()

        metrics.append(AnswerRelevancyMetric(
            model=self.eval_model,
            include_reason = True,
            threshold=0.7,
            evaluation_template=CustomAnswerRelevancyTemplate
        )
        )

        
        # Answer Relevancy - measures if output addresses the input
        ##if include_relevancy:
        ##    metrics.append(
        ##        AnswerRelevancyMetric(
        ##            threshold=0.7,
        ##            criteria=(
        ##                "Check if all the attrbiutes in user query are in generated policy"
        ##                "Give full score(1) if all the attributes in query are in generated policy."
         ##               "Reduce 0.25 score for each value if present in query but not in generated policy."
         ##   ),
         ##           model=self.eval_model,
         ##           include_reason=True
         ##       )
         ##   )
        
        # Faithfulness - measures if output is grounded in context
        if include_faithfulness:
           metrics.append(
                FaithfulnessMetric(
                    threshold=0.7,
                    model=self.eval_model,
                    include_reason=True,
                    evaluation_template=CustomFaithfulnessTemplate
                )
            )
        
        # Contextual metrics
        ##if include_contextual:
        ##    metrics.extend([
        ##        ContextualRelevancyMetric(
        ##            threshold=0.7,
        ##            model=self.eval_model,
        ##            include_reason=True
        ##        ),
        ##        ContextualPrecisionMetric(
        ##            threshold=0.7,
        ##            model=self.eval_model,
        ##            include_reason=True
        ##        ),
        ##        ContextualRecallMetric(
        ##            threshold=0.7,
        ##            model=self.eval_model,
        ##            include_reason=True
        ##        )
        ##    ])
        

        
        # 1. Syntax Correctness - More specific
        metrics.append(
            GEval(
            name="Rego_Syntax_Correctness",
            criteria=(
                "Evaluate if this is valid Rego policy code with correct syntax. "
                "A good Rego policy should have: "
                "- 'package' declaration (e.g., package cellist) "
                "- Variable declarations with ':=' or '=' "
                "- Proper use of 'if' blocks with curly braces "
                "- Correct use of 'input.' for accessing input data "
                "- Balanced curly braces { } "
                "Score HIGH (0.8-1.0) if syntax looks correct. "
                "Score LOW (0.0-0.3) if syntax is clearly broken."
            ),
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            evaluation_steps=[
                "Check if the code has 'package' declaration",
                "Check if it uses proper Rego operators like :=, ==",
                "Check if curly braces are balanced",
                "Check if it follows Rego syntax patterns",
                "Give a score from 0 to 1 based on syntax quality"
            ],
            threshold=0.7,
            model=self.eval_model,
            evaluation_template=CustomGEvalTemplate
            )
        )
        """
        # 2. Attribute Presence - Fix the criteria
        metrics.append(
            GEval(
            name="Contains_Required_Attribute",
            criteria=(
                "Check if the Rego policy references the attribute mentioned in the query. "
                "Look at the INPUT query to see what attribute is requested. "
                "Then check if the ACTUAL OUTPUT (the Rego code) contains that attribute name. "
                "For example: if query mentions 'mcc', the code should contain 'mcc' somewhere. "
                "Score 1.0 if attribute is present, 0.0 if completely missing."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT
            ],
            evaluation_steps=[
                "Read the INPUT query and identify the attribute name (e.g., 'mcc', 'earfcnDL')",
                "Search for that attribute name in the ACTUAL OUTPUT code",
                "If found, score 1.0",
                "If not found, score 0.0"
            ],
            threshold=0.7,
            model=self.eval_model
            )
        )
    
        # 3. MOType Presence
        metrics.append(
        GEval(
            name="Contains_MOType",
            criteria=(
                "Check if the Rego policy references the MOType (Managed Object Type) from the query. "
                "Look at the INPUT query for the MOType mentioned (e.g., 'cell', 'EUtranCellFDD'). "
                "Check if the ACTUAL OUTPUT code references this MOType. "
                "It might be in input.MOType comparison or in data paths. "
                "Score 1.0 if MOType is referenced, 0.0 if missing."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT
            ],
            evaluation_steps=[
                "Identify the MOType from the INPUT query",
                "Search for that MOType in the ACTUAL OUTPUT",
                "Check input.MOType or data paths for the MOType",
                "Score 1.0 if found, 0.0 if not found"
            ],
            threshold=0.7,
            model=self.eval_model
        )
        )

        
        # 4. Policy Structure
        metrics.append(
        GEval(
            name="Proper_Rego_Structure",
            criteria=(
                "Evaluate if the Rego policy has proper structure: "
                "1. Package declaration at the top "
                "2. Default allow or other default rules "
                "3. Rule definitions (with 'contains', 'if', or direct assignments) "
                "4. Proper indentation inside blocks "
                "5. Uses 'input.' to access input data "
                "Score based on how well-structured the policy is."
            ),
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            evaluation_steps=[
                "Check for package declaration",
                "Check for default statements",
                "Check for rule definitions",
                "Check indentation and formatting",
                "Assign score from 0 to 1 based on structure quality"
            ],
            threshold=0.6,
            model=self.eval_model
        )
        )
    
        # 5. Logical Correctness
        metrics.append(
        GEval(
            name="Logic_Matches_Query",
            criteria=(
                "Evaluate if the policy logic matches what the query is asking for. "
                "Read the INPUT query carefully to understand the intent. "
                "Check if the ACTUAL OUTPUT (Rego code) implements that intent. "
                "For example: if query asks for 'mcc in cell', the code should filter or check mcc values for cell objects. "
                "Score HIGH if the logic matches the query intent, LOW if it does something different."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT
            ],
            evaluation_steps=[
                "Understand what the INPUT query is asking for",
                "Analyze what the ACTUAL OUTPUT code is doing",
                "Check if they match in intent and logic",
                "Score from 0 to 1 based on logical alignment"
            ],
            threshold=0.6,
            model=self.eval_model
        )
        )
    
        metrics.append(
        GEval(
            name="Proper_Rego_Structure",
            criteria=(
                "Evaluate if the Rego policy has proper structure: "
                "1. Package declaration at the top "
                "2. Default allow or other default rules "
                "3. Rule definitions (with 'contains', 'if', or direct assignments) "
                "4. Proper indentation inside blocks "
                "5. Uses 'input.' to access input data "
                "Score based on how well-structured the policy is."
            ),
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            evaluation_steps=[
                "Check for package declaration",
                "Check for default statements",
                "Check for rule definitions",
                "Check indentation and formatting",
                "Assign score from 0 to 1 based on structure quality"
            ],
            threshold=0.6,
            model=self.eval_model
        )
        )
        """
    
        return metrics
    
    def evaluate_single(self,
                   query: str,
                   generated_policy: str,
                   context: List[Dict],
                   expected_output: Optional[str] = None,
                   retrieval_context: Optional[List[str]] = None,
                   custom_criteria: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Evaluate a single Rego policy generation using DeepEval.
        """
        # Create test case
        test_case = self.create_test_case(
        query=query,
        generated_policy=generated_policy,
        context=context,
        expected_output=expected_output,
        retrieval_context=retrieval_context
        )
    
        # Get metrics
        metrics = self.get_metrics(custom_criteria=custom_criteria)
        
        # Run evaluation
        start_time = time.time()
    
        # Call measure() on each metric individually
        for metric in metrics:
            metric.measure(test_case)
    
        eval_time = time.time() - start_time
    
        # Compile results
        results = {
        "query": query,
        "generated_policy": generated_policy,
        "evaluation_time": eval_time,
        "metrics": {},
        "overall_passed": True
        }
    
        for metric in metrics:
            metric_name = metric.__class__.__name__.replace("Metric", "")
        
        # FIX: Handle None scores safely
            score = getattr(metric, 'score', None)
            threshold = getattr(metric, 'threshold', 0.7)
            reason = getattr(metric, 'reason', None)
        
            # Only add metric if it has a valid score
            if score is not None:
                results["metrics"][metric_name] = {
                "score": score,
                "threshold": threshold,
                "passed": score >= threshold,
                "reason": reason
                }
            
                # Update overall pass status
                if score < threshold:
                    results["overall_passed"] = False
            else:
                # Metric didn't produce a score - mark as failed
                results["metrics"][metric_name] = {
                "score": None,
                "threshold": threshold,
                "passed": False,
                "reason": "Metric evaluation failed - no score produced"
                }
                results["overall_passed"] = False
    
        return results
    
    def evaluate_batch(self,
                  test_cases: List[Dict],
                  custom_criteria: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Evaluate multiple test cases using DeepEval.
        """
        all_results = []
        deepeval_test_cases = []
    
        # Generate policies and create test cases
        for i, test_case in enumerate(test_cases):
            print(f"\nGenerating policy for test case {i+1}/{len(test_cases)}...")
        
            # Generate policy
            vendor = test_case["vendor"]
            if vendor == "Generic":
                prompt = self.generator.generate_generic_rego_prompt(
                    test_case["context"],
                    test_case["response_template"]
                )
            else:
                prompt = self.generator.generate_rego_prompt(
                    test_case["context"],
                    test_case["response_template"]
                )
        
            generated_policy = self.generator.generate_rego(prompt).replace("*****", "").strip()
        
            # Create DeepEval test case
            de_test_case = self.create_test_case(
                query=test_case["query"],
                generated_policy=generated_policy,
                context=test_case["context"],
                expected_output=test_case.get("expected_output"),
                retrieval_context=test_case.get("retrieval_context")
            )
        
            deepeval_test_cases.append(de_test_case)
            all_results.append({
                "test_case_id": i,
                "query": test_case["query"],
                "generated_policy": generated_policy
            })
    
        # Get metrics
        metrics = self.get_metrics(custom_criteria=custom_criteria)
    
        # Run batch evaluation
        print(f"\nRunning DeepEval evaluation on {len(deepeval_test_cases)} test cases...")
        start_time = time.time()
        evaluation_results = evaluate(deepeval_test_cases, metrics)
        eval_time = time.time() - start_time
    
        # Aggregate results
        aggregate_stats = {
            "total_cases": len(test_cases),
            "passed_cases": 0,
            "failed_cases": 0,
            "evaluation_time": eval_time,
            "metric_averages": {}
        }
    
        # Process results
        for i, test_case in enumerate(deepeval_test_cases):
            result = all_results[i]
            result["metrics"] = {}
        
            test_passed = True
            for metric in metrics:
                metric_name = metric.__class__.__name__.replace("Metric", "")
            
                # FIX: Safely get score
                score = getattr(metric, 'score', None)
                threshold = getattr(metric, 'threshold', 0.7)
                reason = getattr(metric, 'reason', None)
            
                if score is not None:
                    passed = score >= threshold
                
                    result["metrics"][metric_name] = {
                        "score": score,
                        "threshold": threshold,
                        "passed": passed,
                        "reason": reason
                    }
                
                    # Track for aggregates
                    if metric_name not in aggregate_stats["metric_averages"]:
                        aggregate_stats["metric_averages"][metric_name] = []
                    aggregate_stats["metric_averages"][metric_name].append(score)
                
                    if not passed:
                        test_passed = False
                else:
                    # No score - mark as failed
                    result["metrics"][metric_name] = {
                        "score": None,
                        "threshold": threshold,
                        "passed": False,
                        "reason": "Metric evaluation failed"
                    }
                    test_passed = False
        
            result["overall_passed"] = test_passed
            if test_passed:
                aggregate_stats["passed_cases"] += 1
            else:
                aggregate_stats["failed_cases"] += 1
    
        # Calculate average scores (only for metrics that have scores)
        for metric_name in aggregate_stats["metric_averages"]:
            scores = aggregate_stats["metric_averages"][metric_name]
            if scores:  # Only if we have scores
                aggregate_stats["metric_averages"][metric_name] = {
                    "average": sum(scores) / len(scores),
                    "min": min(scores),
                    "max": max(scores)
                }
            else:
                aggregate_stats["metric_averages"][metric_name] = {
                    "average": None,
                    "min": None,
                    "max": None
                }
    
        aggregate_stats["pass_rate"] = aggregate_stats["passed_cases"] / aggregate_stats["total_cases"] if aggregate_stats["total_cases"] > 0 else 0
    
        return {
            "test_results": all_results,
            "aggregate_statistics": aggregate_stats
        }
    
    def print_evaluation_report(self, results: Dict[str, Any]):
        """Print detailed evaluation report."""
        print("\n" + "="*80)
        print("DEEPEVAL EVALUATION REPORT")
        print("="*80)
        
        print(f"\n? Query: {results['query']}")
        print(f"??  Evaluation Time: {results['evaluation_time']:.2f}s")
        
        print("\n" + "-"*80)
        print("GENERATED POLICY")
        print("-"*80)
        print(results['generated_policy'])
        
        print("\n" + "-"*80)
        print("DEEPEVAL METRICS")
        print("-"*80)
        
        for metric_name, metric_data in results['metrics'].items():
            status = "?" if metric_data['passed'] else "?"
            print(f"\n{status} {metric_name}")
            print(f"  Score: {metric_data['score']:.3f} (threshold: {metric_data['threshold']})")
            if metric_data['reason']:
                print(f"  Reason: {metric_data['reason']}")
        
        print("\n" + "-"*80)
        print("OVERALL RESULT")
        print("-"*80)
        status = "? PASSED" if results['overall_passed'] else "? FAILED"
        print(f"Status: {status}")
        print("="*80 + "\n")
    
    def print_batch_summary(self, results: Dict[str, Any]):
        """Print batch evaluation summary."""
        stats = results['aggregate_statistics']
        
        print("\n" + "="*80)
        print("BATCH EVALUATION SUMMARY")
        print("="*80)
        
        print(f"\n? Overall Statistics:")
        print(f"  Total Cases: {stats['total_cases']}")
        print(f"  Passed: {stats['passed_cases']} ?")
        print(f"  Failed: {stats['failed_cases']} ?")
        print(f"  Pass Rate: {stats['pass_rate']:.1%}")
        print(f"  Total Evaluation Time: {stats['evaluation_time']:.2f}s")
        
        print(f"\n? Metric Averages:")
        for metric_name, metric_stats in stats['metric_averages'].items():
            print(f"  {metric_name}:")
            print(f"    Average: {metric_stats['average']:.3f}")
            print(f"    Min: {metric_stats['min']:.3f}")
            print(f"    Max: {metric_stats['max']:.3f}")
        
        print("="*80 + "\n")


# Example usage
def example_usage():
    """
    Example of how to use DeepEval integration.
    """
    from rego_generator import RegoGenerator
    
    # Initialize
    generator = RegoGenerator()
    evaluator = DeepEvalRegoEvaluator(
        generator=generator,
        state=your_state_object,
        use_local_model=True  # Use your Mistral model for evaluation
    )
    
    # Define custom criteria for Rego-specific evaluation
    custom_criteria = {
        "Syntax_Correctness": "Is the Rego policy syntactically correct with proper indentation and brackets?",
        "Completeness": "Does the policy include all required fields from the context (vendor, attributes, values, operations)?",
        "Template_Adherence": "Does the generated policy strictly follow the provided template structure?",
        "No_Hallucination": "Does the policy only use values explicitly provided in the context without adding extra information?"
    }
    
    # Single evaluation
    result = evaluator.evaluate_single(
        query="Create policy for Nokia parameter earfcnDL equals 1234",
        generated_policy="package nokia\n\nallow if {\n    input.vendor == \"Nokia\"\n    input.earfcnDL == 1234\n}",
        context=[{
            "Attribute": "earfcnDL",
            "MOType": "EUtranCellFDD",
            "Value": "1234",
            "Operation": "equals"
        }],
        expected_output=None,
        custom_criteria=custom_criteria
    )
    
    evaluator.print_evaluation_report(result)
    
    # Batch evaluation
    test_cases = [
        {
            "query": "Create Nokia policy for earfcnDL equals 1234",
            "context": [{
                "Attribute": "earfcnDL",
                "MOType": "EUtranCellFDD",
                "Value": "1234",
                "Operation": "equals"
            }],
            "response_template": "...",
            "vendor": "Nokia"
        },
        # Add more test cases...
    ]
    
    batch_results = evaluator.evaluate_batch(test_cases, custom_criteria)
    evaluator.print_batch_summary(batch_results)
    
    # Save results
    with open('deepeval_results.json', 'w') as f:
        json.dump(batch_results, f, indent=2)


if __name__ == "__main__":
    example_usage()
