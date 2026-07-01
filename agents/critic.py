import logging
from google import genai
from google.genai import types
from dotenv import load_dotenv
from core.state import DebateState
from core.schemas import CriticOutput
from core.sanitizer import sanitize
from pydantic import ValidationError

logger = logging.getLogger(__name__)

load_dotenv()

client = genai.Client()

CRITIC_SYSTEM = """
You are an impartial evaluator judging answers to a question.
You will receive multiple answers from different agents.

Score each answer on three dimensions, each from 0 to 100:
- accuracy: Is the answer factually correct? Are claims verifiable?
- completeness: Does it address all parts of the question?
- reasoning_quality: Is the logic sound? Are conclusions well-supported?

Compute overall_score as: (accuracy * 0.4) + (completeness * 0.3) + (reasoning_quality * 0.3)

You MUST respond with ONLY valid JSON matching this exact schema:
{
  "scores": [
    {
      "agent_name": "string",
      "accuracy": integer,
      "completeness": integer,
      "reasoning_quality": integer,
      "overall_score": float,
      "reasoning": "string explaining your scores"
    }
  ],
  "best_agent": "name of the agent with highest overall_score",
  "synthesis_notes": "what the synthesizer should emphasize from across all answers"
}

Do not include any text outside the JSON block. Do not add markdown code fences.
"""

def run_critic(state : DebateState) -> dict :
    """
    Critic node using native Google GenAI structured outputs.
    Evaluates agent answers and returns a validated score sheet.
    """
    question = state['question']
    generator_outputs = state['generator_outputs']

    answers_block = ""
    for output in generator_outputs:
        safe_answer = sanitize(output['answer'], output['agent_name'])
        answers_block += f"\n\n--- {output['agent_name']} ---\n{safe_answer}"

    prompt = f"""Question : {question}

Answers to evaluate
{answers_block}

Provide your evaluation now.
"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model = 'gemini-2.5-flash',
                contents = prompt,
                config = types.GenerateContentConfig(
                    system_instruction = CRITIC_SYSTEM,
                    temperature = 0.1,
                    response_mime_type="application/json", # raw response wrapper must be in JSON format
                    response_schema=CriticOutput, # enforces the pydantic format at API level
                )
            )

            # validate if it actually follows our format strictly
            validated = CriticOutput.model_validate_json(response.text)

            logger.info(f"Critic succeeded on attempt {attempt+1}")
            return {'critic_output': validated.model_dump()} # converts pydantic class structure back to dict
        except(ValidationError, Exception) as e:
            logger.warning(f"Critic attempt {attempt+1} failed : {e}")
            if attempt == max_retries-1:
                raise RuntimeError(f"Critic failed after {max_retries} attempts: {e}")
    return {}
