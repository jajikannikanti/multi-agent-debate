import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

SYNTHESIZER_SYSTEM = """
You are a synthesis expert.
You receive a question, multiple answers from different agents, 
their quality scores, and notes about what to emphasize.

Your job: write a single, high-quality final answer that combines
the strongest elements from all answers. Do not just pick the
best answer wholesale — actively synthesize by taking:
- The most accurate facts
- The clearest reasoning  
- Any important caveats raised

Write in clear, flowing prose. Do not reference the agents by name
in your final answer.
"""
def run_synthesizer(state : dict) -> dict:
    """
    Synthesizer node using native Google GenAI SDK.
    Assembles individual agent responses along with their quality evaluations
    and blends them into a final master output.
    """
    question = state['question']
    generator_outputs = state['generator_outputs']
    critic_output = state['critic_output']

    answers_text = ""
    for output in generator_outputs:
        score_info = next(
            (s for s in critic_output['scores'] if s['agent_name'] == output['agent_name']),
            None
        )
        overall = score_info['overall_score'] if score_info else "N/A"
        answers_text = f"\n\n[{output['agent_name']} | Score: {overall}]\n{output['answer']}"

    prompt = f"""Question: {question}

Agent answers with scores:
{answers_text}

Synthesis notes from critic: {critic_output['synthesis_notes']}

Write the final synthesized answer now."""

    response = client.models.generate_content(
        model = 'gemini-2.5-flash',
        contents = prompt,
        config = types.GenerateContentConfig(
            system_instruction = SYNTHESIZER_SYSTEM,
            temperature = 0.3,
        )
    )

    return {'final_answer' : response.text}

