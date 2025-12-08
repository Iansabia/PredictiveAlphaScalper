"""
Gemini API wrapper for autonomous trading strategy analysis.

This provides the same interface as claude_code_wrapper.py but uses Google's Gemini API.
"""

import os
import json
from pathlib import Path
from loguru import logger


def invoke_gemini(prompt: str, project_root: Path) -> dict:
    """
    Invoke Gemini API to analyze strategy and suggest improvements.

    Args:
        prompt: The analysis prompt
        project_root: Root directory of the project

    Returns:
        dict: Analysis results and suggested changes
    """
    try:
        import google.generativeai as genai
    except ImportError:
        logger.error("google-generativeai not installed. Run: pip install google-generativeai")
        return {
            "analysis": "Error: Gemini API not available. Install with: pip install google-generativeai",
            "suggested_changes": {"changes": []},
            "urgency": "low",
            "requires_human_approval": False
        }

    # Get API key from environment
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        logger.error("GEMINI_API_KEY not found in environment")
        return {
            "analysis": "Error: GEMINI_API_KEY environment variable not set",
            "suggested_changes": {"changes": []},
            "urgency": "low",
            "requires_human_approval": False
        }

    logger.info("Invoking Gemini API for strategy analysis...")

    try:
        # Configure Gemini
        genai.configure(api_key=api_key)

        # Use Gemini 2.0 Flash (fast and capable)
        model = genai.GenerativeModel('gemini-2.0-flash-exp')

        # Enhanced prompt for structured output
        enhanced_prompt = f"""
{prompt}

IMPORTANT: You must respond with ONLY valid JSON in exactly this format:

{{
    "analysis": "Your detailed multi-paragraph analysis of the trading performance here. Identify trends, issues, and opportunities.",
    "suggested_changes": {{
        "config_file": "config/settings.yaml",
        "changes": [
            {{
                "path": "strategy.adx_threshold",
                "old_value": 25,
                "new_value": 28,
                "reason": "Brief explanation of why this change improves performance"
            }}
        ]
    }},
    "urgency": "low",
    "requires_human_approval": false
}}

Rules:
1. Only suggest changes if there are clear performance issues
2. If performance is good, return empty "changes": []
3. Stay within the safety limits specified in the prompt
4. Provide specific, actionable changes with clear reasoning
5. Set urgency to "high" only for critical issues (consecutive losses, low win rate)
6. Require human approval for changes >20% from current values

Respond with ONLY the JSON, no other text.
"""

        # Generate response
        response = model.generate_content(enhanced_prompt)

        # Parse JSON response
        response_text = response.text.strip()

        # Remove markdown code blocks if present
        if response_text.startswith('```json'):
            response_text = response_text.split('```json')[1]
        if response_text.startswith('```'):
            response_text = response_text.split('```')[1]
        if response_text.endswith('```'):
            response_text = response_text.rsplit('```', 1)[0]

        response_text = response_text.strip()

        result = json.loads(response_text)

        logger.success("Gemini analysis completed successfully")
        logger.info(f"Suggested {len(result.get('suggested_changes', {}).get('changes', []))} changes")

        return result

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Gemini response as JSON: {e}")
        logger.error(f"Response was: {response.text[:500]}")
        return {
            "analysis": f"Error: Gemini returned invalid JSON. Raw response: {response.text[:200]}",
            "suggested_changes": {"changes": []},
            "urgency": "low",
            "requires_human_approval": False
        }

    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return {
            "analysis": f"Error during Gemini analysis: {str(e)}",
            "suggested_changes": {"changes": []},
            "urgency": "low",
            "requires_human_approval": False
        }


def main():
    """CLI entry point for testing Gemini integration."""
    import argparse

    parser = argparse.ArgumentParser(description="Invoke Gemini for strategy analysis")
    parser.add_argument(
        "--prompt-file",
        type=str,
        required=True,
        help="Path to prompt file"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="data/gemini_suggestions.json",
        help="Path to output suggestions file"
    )

    args = parser.parse_args()

    project_root = Path(__file__).parent.parent

    # Read prompt
    with open(args.prompt_file) as f:
        prompt = f.read()

    # Invoke Gemini
    result = invoke_gemini(prompt, project_root)

    # Save results
    output_path = project_root / args.output_file
    output_path.parent.mkdir(exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)

    logger.success(f"Results saved to: {output_path}")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
