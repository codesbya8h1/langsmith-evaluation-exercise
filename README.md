# LangSmith Evaluation Exercise

This exercise demonstrates how to use LangSmith for evaluating LLM applications, based on the [official LangChain documentation](https://docs.langchain.com/langsmith/evaluation-quickstart).

## Overview

You'll learn how to:
- Create datasets in LangSmith for evaluation
- Define target functions (your LLM application)
- Set up evaluators to measure performance
- Run evaluations and analyze results

## Prerequisites

- Python 3.8 or higher
- OpenAI API key
- LangSmith API key

## Setup Instructions

### 1. Install Dependencies

This project uses [UV](https://github.com/astral-sh/uv) for fast dependency management. If you don't have UV installed:

```bash
# Install UV (macOS/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or using pip
pip install uv
```

Then install the project dependencies:

```bash
uv sync
```

### 2. Configure API Keys

1. Copy the sample environment file:
   ```bash
   cp sample.env .env
   ```

2. Edit the `.env` file and add your API keys:
   ```bash
   # Get your LangSmith API key from: https://smith.langchain.com/settings
   LANGSMITH_API_KEY=your_actual_langsmith_api_key_here
   
   # Get your OpenAI API key from: https://platform.openai.com/api-keys
   OPENAI_API_KEY=your_actual_openai_api_key_here
   ```

### 3. Run the Exercise

Execute the main evaluation script:

```bash
uv run main.py
```

## What the Exercise Does

The script will:

1. **Create a Dataset**: Sets up a "Geography Quiz Dataset" with 5 sample questions and reference answers
2. **Define Target Function**: Creates an LLM application that answers geography questions using GPT-4o-mini
3. **Set up Evaluator**: Uses a correctness evaluator to compare model outputs with reference answers
4. **Run Evaluation**: Executes the evaluation and provides results

## Sample Questions

The exercise includes these geography questions:
- Which country is Mount Kilimanjaro located in?
- What is Earth's lowest point?
- What is the capital of Australia?
- Which ocean is the largest?
- What is the longest river in the world?

## Expected Output

When you run the exercise, you should see:
- Dataset creation confirmation
- Evaluation progress updates
- A link to view detailed results in the LangSmith UI
- Summary of the evaluation results

## Viewing Results

After running the evaluation, you can:
1. Click the provided link to view results in LangSmith UI
2. Explore individual test cases and their scores
3. Compare different evaluation runs
4. Analyze performance patterns

## Understanding the Code

### Key Components

- **`main.py`**: Main script containing all evaluation logic
- **`pyproject.toml`**: Project configuration and dependencies managed by UV
- **Dataset Creation**: `create_sample_dataset()` function sets up test data
- **Target Function**: `define_target_function()` creates the LLM application to evaluate
- **Evaluator**: `create_correctness_evaluator()` sets up LLM-as-judge evaluation
- **Evaluation Run**: `run_evaluation()` executes the complete evaluation pipeline

### Customization Options

You can modify the exercise by:
- Adding more questions to the dataset
- Changing the model used (e.g., from `gpt-4o-mini` to `gpt-4`)
- Adjusting the system prompt for different behavior
- Adding additional evaluators (e.g., for helpfulness, conciseness)
- Modifying the evaluation temperature for consistency

## Troubleshooting

### Common Issues

1. **Missing API Keys**: Ensure both `LANGSMITH_API_KEY` and `OPENAI_API_KEY` are set in your `.env` file
2. **Import Errors**: Run `uv sync` to install all dependencies
3. **Rate Limiting**: The script uses `max_concurrency=2` to avoid hitting API limits
4. **Network Issues**: Check your internet connection and API service status

### Error Messages

- `"Missing required environment variables"`: Check your `.env` file setup
- `"Error in target function"`: Usually indicates OpenAI API issues
- `"Error in correctness evaluator"`: Check LangSmith API connectivity

## Next Steps

After completing this exercise, you can:
- Explore more complex evaluation scenarios
- Create custom evaluators with your own scoring logic
- Set up continuous evaluation pipelines
- Integrate evaluations into your development workflow

## Resources

- [LangSmith Documentation](https://docs.langchain.com/langsmith/)
- [OpenEvals Package](https://github.com/langchain-ai/openevals)
- [LangSmith Python SDK](https://python.langchain.com/docs/langsmith/)
- [OpenAI API Documentation](https://platform.openai.com/docs)

## License

This exercise is provided for educational purposes. Please refer to the respective licenses of LangSmith, OpenAI, and other dependencies.
