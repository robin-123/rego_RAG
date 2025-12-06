from typing import List, Dict, Any, Optional
import json
import time

class RegoRAGPipeline:
    """
    Complete RAG pipeline combining retrieval, generation, and evaluation.
    Works with any LLM including Unsloth/Mistral.
    """
    
    def __init__(self, generator, evaluator, retriever=None):
        """
        Args:
            generator: RegoGenerator instance (your Unsloth/Mistral model)
            evaluator: MultiParamRAGEvaluator instance
            retriever: Optional retriever for document retrieval
        """
        self.generator = generator
        self.evaluator = evaluator
        self.retriever = retriever
    
    def run_and_evaluate(self,
                        query: str,
                        context: List[Dict],
                        response_template: str,
                        vendor: str,
                        ground_truth_policy: Optional[str] = None,
                        retrieved_contexts: Optional[List[str]] = None,
                        ground_truth_contexts: Optional[List[str]] = None,
                        k_values: List[int] = [1, 3, 5]) -> Dict[str, Any]:
        """
        Run the complete RAG pipeline and evaluate all metrics.
        
        Args:
            query: User query
            context: Structured context for policy generation
            response_template: Rego template
            vendor: Vendor name (e.g., "Nokia", "Generic")
            ground_truth_policy: Optional reference policy for comparison
            retrieved_contexts: Retrieved documents (if using retrieval)
            ground_truth_contexts: Correct documents that should be retrieved
            k_values: K values for evaluation metrics
            
        Returns:
            Complete evaluation results
        """
        results = {
            "query": query,
            "vendor": vendor,
            "timestamp": time.time(),
            "generation": {},
            "evaluation": {},
            "retrieval_metrics": {},
            "execution_time": {}
        }
        
        # Step 1: Generate Rego policy
        start_time = time.time()
        
        if vendor == "Generic":
            prompt = self.generator.generate_generic_rego_prompt(context, response_template)
        else:
            prompt = self.generator.generate_rego_prompt(context, response_template)
        
        generated_policy = self.generator.generate_rego(prompt)
        
        # Clean up the generated policy (remove ***** markers if present)
        generated_policy = generated_policy.replace("*****", "").strip()
        
        generation_time = time.time() - start_time
        results["execution_time"]["generation"] = generation_time
        results["generation"]["prompt"] = prompt
        results["generation"]["policy"] = generated_policy
        
        # Step 2: Evaluate generation quality
        eval_start = time.time()
        gen_metrics, faith_details, rel_details = self.evaluator.evaluate_generation(
            generated_policy, context
        )
        eval_time = time.time() - eval_start
        results["execution_time"]["generation_evaluation"] = eval_time
        
        results["evaluation"]["generation_metrics"] = {
            "scores": gen_metrics,
            "faithfulness_details": faith_details,
            "relevancy_details": rel_details
        }
        
        # Step 3: Evaluate retrieval (if applicable)
        if retrieved_contexts and ground_truth_contexts:
            retrieval_start = time.time()
            retrieval_metrics = self.evaluator.evaluate_retrieval(
                ground_truth=ground_truth_contexts,
                retrieved_contexts=retrieved_contexts,
                k_values=k_values,
                threshold=0.8
            )
            retrieval_time = time.time() - retrieval_start
            results["execution_time"]["retrieval_evaluation"] = retrieval_time
            results["retrieval_metrics"] = retrieval_metrics
        
        # Step 4: Calculate overall scores
        results["evaluation"]["overall"] = {
            "faithfulness": gen_metrics["Faithfulness"],
            "relevancy": gen_metrics["Relevancy"],
            "average_score": gen_metrics["Overall_Score"],
            "passed": gen_metrics["Faithfulness"] >= 0.7 and gen_metrics["Relevancy"] >= 0.7
        }
        
        # Step 5: Compare with ground truth if provided
        if ground_truth_policy:
            similarity = self.evaluator.semantic_similarity(
                generated_policy, ground_truth_policy
            )
            results["evaluation"]["ground_truth_similarity"] = similarity
        
        return results
    
    def batch_evaluate(self, test_cases: List[Dict]) -> Dict[str, Any]:
        """
        Evaluate multiple test cases and aggregate results.
        
        Args:
            test_cases: List of test case dictionaries with keys:
                - query, context, response_template, vendor
                - Optional: ground_truth_policy, retrieved_contexts, ground_truth_contexts
                
        Returns:
            Aggregated evaluation results
        """
        all_results = []
        aggregate_metrics = {
            "faithfulness_scores": [],
            "relevancy_scores": [],
            "overall_scores": [],
            "mrr_scores": [],
            "passed_count": 0,
            "total_count": 0
        }
        
        for i, test_case in enumerate(test_cases):
            print(f"\n{'='*60}")
            print(f"Evaluating Test Case {i+1}/{len(test_cases)}")
            print(f"{'='*60}")
            
            result = self.run_and_evaluate(
                query=test_case["query"],
                context=test_case["context"],
                response_template=test_case["response_template"],
                vendor=test_case["vendor"],
                ground_truth_policy=test_case.get("ground_truth_policy"),
                retrieved_contexts=test_case.get("retrieved_contexts"),
                ground_truth_contexts=test_case.get("ground_truth_contexts"),
                k_values=test_case.get("k_values", [1, 3, 5])
            )
            
            all_results.append(result)
            
            # Aggregate metrics
            eval_scores = result["evaluation"]["overall"]
            aggregate_metrics["faithfulness_scores"].append(eval_scores["faithfulness"])
            aggregate_metrics["relevancy_scores"].append(eval_scores["relevancy"])
            aggregate_metrics["overall_scores"].append(eval_scores["average_score"])
            
            if result.get("retrieval_metrics") and "MRR" in result["retrieval_metrics"]:
                aggregate_metrics["mrr_scores"].append(result["retrieval_metrics"]["MRR"])
            
            if eval_scores["passed"]:
                aggregate_metrics["passed_count"] += 1
            aggregate_metrics["total_count"] += 1
            
            # Print summary
            print(f"\nGeneration Scores:")
            print(f"  Faithfulness: {eval_scores['faithfulness']:.3f}")
            print(f"  Relevancy: {eval_scores['relevancy']:.3f}")
            print(f"  Overall: {eval_scores['average_score']:.3f}")
            print(f"  Status: {'? PASSED' if eval_scores['passed'] else '? FAILED'}")
        
        # Calculate aggregate statistics
        summary = {
            "test_cases": all_results,
            "aggregate_statistics": {
                "total_cases": aggregate_metrics["total_count"],
                "passed_cases": aggregate_metrics["passed_count"],
                "pass_rate": aggregate_metrics["passed_count"] / aggregate_metrics["total_count"],
                "average_faithfulness": sum(aggregate_metrics["faithfulness_scores"]) / len(aggregate_metrics["faithfulness_scores"]),
                "average_relevancy": sum(aggregate_metrics["relevancy_scores"]) / len(aggregate_metrics["relevancy_scores"]),
                "average_overall_score": sum(aggregate_metrics["overall_scores"]) / len(aggregate_metrics["overall_scores"]),
            }
        }
        
        if aggregate_metrics["mrr_scores"]:
            summary["aggregate_statistics"]["average_mrr"] = sum(aggregate_metrics["mrr_scores"]) / len(aggregate_metrics["mrr_scores"])
        
        return summary
    
    def print_detailed_report(self, results: Dict[str, Any]):
        """Print a detailed evaluation report."""
        print("\n" + "="*80)
        print("DETAILED EVALUATION REPORT")
        print("="*80)
        
        print(f"\n? Query: {results['query']}")
        print(f"? Vendor: {results['vendor']}")
        print(f"??  Generation Time: {results['execution_time']['generation']:.2f}s")
        
        print("\n" + "-"*80)
        print("GENERATED POLICY")
        print("-"*80)
        print(results['generation']['policy'])
        
        print("\n" + "-"*80)
        print("GENERATION METRICS")
        print("-"*80)
        scores = results['evaluation']['generation_metrics']['scores']
        print(f"Faithfulness:  {scores['Faithfulness']:.3f} {'?' if scores['Faithfulness'] >= 0.7 else '?'}")
        print(f"Relevancy:     {scores['Relevancy']:.3f} {'?' if scores['Relevancy'] >= 0.7 else '?'}")
        print(f"Overall Score: {scores['Overall_Score']:.3f}")
        
        print("\n? Faithfulness Details:")
        faith_details = results['evaluation']['generation_metrics']['faithfulness_details']
        for param, scores in faith_details.items():
            if isinstance(scores, dict) and param != 'overall_missing':
                print(f"  {param}:")
                for metric, value in scores.items():
                    if metric != 'missing_fields':
                        print(f"    - {metric}: {value}")
                if scores.get('missing_fields'):
                    print(f"    ??  Missing: {', '.join(scores['missing_fields'])}")
        
        print("\n? Relevancy Details:")
        rel_details = results['evaluation']['generation_metrics']['relevancy_details']
        for param, scores in rel_details.items():
            if isinstance(scores, dict) and param != 'overall_missing':
                print(f"  {param}:")
                for metric, value in scores.items():
                    if metric != 'missing_fields':
                        print(f"    - {metric}: {value}")
                if scores.get('missing_fields'):
                    print(f"    ??  Missing: {', '.join(scores['missing_fields'])}")
        
        if results.get('retrieval_metrics'):
            print("\n" + "-"*80)
            print("RETRIEVAL METRICS")
            print("-"*80)
            for metric, value in results['retrieval_metrics'].items():
                if metric != 'error':
                    print(f"{metric}: {value:.3f}")
        
        print("\n" + "-"*80)
        print("OVERALL RESULT")
        print("-"*80)
        overall = results['evaluation']['overall']
        status = "? PASSED" if overall['passed'] else "? FAILED"
        print(f"Status: {status}")
        print(f"Average Score: {overall['average_score']:.3f}")
        print("="*80 + "\n")


# Example usage function
def example_usage():
    """
    Example of how to use the complete pipeline.
    """
    from rego_generator import RegoGenerator  # Your existing class
    from rag_multiparam import MultiParamRAGEvaluator  # Your existing class
    
    # Initialize components
    generator = RegoGenerator()
    evaluator = MultiParamRAGEvaluator(state=your_state_object)
    pipeline = RegoRAGPipeline(generator, evaluator)
    
    # Single test case
    result = pipeline.run_and_evaluate(
        query="Create policy for Nokia parameter earfcnDL equals 1234",
        context=[{
            "Attribute": "earfcnDL",
            "MOType": "EUtranCellFDD",
            "Value": "1234",
            "Operation": "equals"
        }],
        response_template="""package nokia

allow if {
    input.vendor == "<Vendor>"
    input.<Fullname> == <Value>
}""",
        vendor="Nokia",
        ground_truth_policy=None,  # Optional
        retrieved_contexts=None,   # Optional
        ground_truth_contexts=None # Optional
    )
    
    # Print detailed report
    pipeline.print_detailed_report(result)
    
    # Batch evaluation
    test_cases = [
        {
            "query": "Create policy for Nokia parameter earfcnDL equals 1234",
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
    
    batch_results = pipeline.batch_evaluate(test_cases)
    
    print(f"\n{'='*80}")
    print("BATCH EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"Total Cases: {batch_results['aggregate_statistics']['total_cases']}")
    print(f"Passed: {batch_results['aggregate_statistics']['passed_cases']}")
    print(f"Pass Rate: {batch_results['aggregate_statistics']['pass_rate']:.1%}")
    print(f"Avg Faithfulness: {batch_results['aggregate_statistics']['average_faithfulness']:.3f}")
    print(f"Avg Relevancy: {batch_results['aggregate_statistics']['average_relevancy']:.3f}")
    print(f"Avg Overall Score: {batch_results['aggregate_statistics']['average_overall_score']:.3f}")
    
    # Save results to JSON
    with open('evaluation_results.json', 'w') as f:
        json.dump(batch_results, f, indent=2)
    
    return batch_results


if __name__ == "__main__":
    example_usage()
