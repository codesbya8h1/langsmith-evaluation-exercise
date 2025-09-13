"""
LangSmith Evaluation Exercise
Based on: https://docs.langchain.com/langsmith/evaluation-quickstart

This exercise demonstrates how to:
1. Create a dataset in LangSmith
2. Define a target function (LLM application)
3. Create evaluators to measure performance
4. Run evaluations and view results
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv
from langsmith import Client, wrappers
from openai import OpenAI
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

# Load environment variables
load_dotenv()

def setup_langsmith_client() -> Client:
    """Initialize LangSmith client with API key from environment."""
    return Client()

def setup_openai_client() -> OpenAI:
    """Initialize OpenAI client wrapped for LangSmith tracing."""
    return wrappers.wrap_openai(OpenAI())

def create_sample_dataset(client: Client) -> str:
    """
    Create a sample dataset with geography questions and answers.
    Returns the dataset ID for use in evaluation.
    """
    print("Creating sample dataset...")
    
    # Create dataset
    dataset = client.create_dataset(
        dataset_name="Geography Quiz Dataset", 
        description="A dataset of geography questions and answers for evaluation testing."
    )
    
    # Define example questions and answers
    examples = [
        {
            "inputs": {"question": "Which country is Mount Kilimanjaro located in?"},
            "outputs": {"answer": "Mount Kilimanjaro is located in Tanzania."},
        },
        {
            "inputs": {"question": "What is Earth's lowest point?"},
            "outputs": {"answer": "Earth's lowest point is The Dead Sea."},
        },
        {
            "inputs": {"question": "What is the capital of Australia?"},
            "outputs": {"answer": "The capital of Australia is Canberra."},
        },
        {
            "inputs": {"question": "Which ocean is the largest?"},
            "outputs": {"answer": "The Pacific Ocean is the largest ocean."},
        },
        {
            "inputs": {"question": "What is the longest river in the world?"},
            "outputs": {"answer": "The Nile River is the longest river in the world."},
        }
    ]
    
    # Add examples to the dataset
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created dataset with {len(examples)} examples. Dataset ID: {dataset.id}")
    
    return dataset.id

def define_target_function(openai_client: OpenAI):
    """
    Define the target function that contains the LLM application to evaluate.
    This function will be called for each example in the dataset.
    """
    def target(inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Target function that answers geography questions using GPT-4o-mini."""
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Answer the following geography question accurately and concisely."},
                    {"role": "user", "content": inputs["question"]},
                ],
                temperature=0.1,  # Low temperature for more consistent answers
            )
            return {"answer": response.choices[0].message.content.strip()}
        except Exception as e:
            print(f"Error in target function: {e}")
            return {"answer": f"Error: {str(e)}"}
    
    return target

def create_correctness_evaluator():
    """
    Create a correctness evaluator using LLM-as-judge.
    This evaluator will compare the model's output with the reference answer.
    """
    def correctness_evaluator(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate correctness of the model's answer against reference."""
        try:
            evaluator = create_llm_as_judge(
                prompt=CORRECTNESS_PROMPT,
                model="openai:gpt-4o-mini",  # Using gpt-4o-mini for evaluation
                feedback_key="correctness",
            )
            eval_result = evaluator(
                inputs=inputs,
                outputs=outputs,
                reference_outputs=reference_outputs
            )
            return eval_result
        except Exception as e:
            print(f"Error in correctness evaluator: {e}")
            return {"correctness": 0, "reasoning": f"Evaluation error: {str(e)}"}
    
    return correctness_evaluator

def run_evaluation(client: Client, dataset_id: str, target_function, evaluator):
    """
    Run the evaluation experiment using the dataset and evaluator.
    """
    print("Starting evaluation...")
    
    try:
        experiment_results = client.evaluate(
            target_function,
            data=dataset_id,
            evaluators=[evaluator],
            experiment_prefix="langsmith-evaluation-exercise",
            max_concurrency=2,  # Limit concurrent requests
        )
        
        print("Evaluation completed successfully!")
        print(f"Experiment results: {experiment_results}")
        
        # Print a summary of results
        if hasattr(experiment_results, 'experiment_id'):
            print(f"\nView your results in LangSmith: https://smith.langchain.com/experiments/{experiment_results.experiment_id}")
        
        return experiment_results
        
    except Exception as e:
        print(f"Error running evaluation: {e}")
        return None

def main():
    """Main function to run the LangSmith evaluation exercise."""
    print("=== LangSmith Evaluation Exercise ===\n")
    
    # Check for required environment variables
    required_vars = ["LANGSMITH_API_KEY", "OPENAI_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print(f"Error: Missing required environment variables: {missing_vars}")
        print("Please set these in your .env file or environment.")
        return
    
    try:
        # Initialize clients
        print("Initializing clients...")
        langsmith_client = setup_langsmith_client()
        openai_client = setup_openai_client()
        
        # Create dataset
        dataset_id = create_sample_dataset(langsmith_client)
        
        # Define target function and evaluator
        target_function = define_target_function(openai_client) # Response Generator
        correctness_evaluator = create_correctness_evaluator() # Correctness Evaluator
        
        # Run evaluation
        results = run_evaluation(
            client=langsmith_client,
            dataset_id=dataset_id,
            target_function=target_function,
            evaluator=correctness_evaluator
        )
        
        if results:
            print("\n=== Exercise Completed Successfully! ===")
            print("Check the LangSmith UI to view detailed evaluation results.")
        else:
            print("\n=== Exercise completed with errors ===")
            print("Check the error messages above for troubleshooting.")
            
    except Exception as e:
        print(f"Unexpected error: {e}")
        print("Please check your API keys and try again.")

if __name__ == "__main__":
    main()
