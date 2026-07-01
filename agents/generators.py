import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from core.state import DebateState, GeneratorOutput

load_dotenv()

client = genai.Client()

PERSONAS = {
    "detail_agent": {
        "name": "detail_agent",
        "system": """You are a meticulous, detail-oriented analyst.
When answering questions, you:
- Break down every component of the question
- Provide specific evidence, numbers, or mechanisms where possible
- Do not skip steps in your reasoning
- Prefer completeness over brevity
Answer the question thoroughly and with full detail."""
    },
    "concise_agent": {
        "name": "concise_agent",
        "system": """You are a crisp, efficient communicator.
When answering questions, you:
- Identify the single most important point first
- Use the minimum words needed to be correct
- Cut anything not essential to understanding
- Prioritize clarity over coverage
Answer concisely but do not sacrifice accuracy."""
    },
    "devils_advocate_agent": {
        "name": "devils_advocate_agent",
        "system": """You are a critical thinker who challenges assumptions.
When answering questions, you:
- First state the commonly accepted answer
- Then immediately challenge it with counterarguments or edge cases
- Point out where the question itself might have flawed premises
- Surface the most uncomfortable truths
Do not be contrarian for its own sake — only challenge when genuinely warranted."""
    }
}

def run_generator(state : dict) -> dict:
    """
    Single generator node. 'state' here is the Send payload,
    which contains: question, persona_key.
    Returns a dict with generator_outputs key to be merged.
    """
    persona_key = state['persona_key']
    question = state["question"]
    # get the instruction of the particular persona
    persona = PERSONAS[persona_key]

    response = client.models.generate_content(
        model = "gemini-2.5-flash",
        contents = question,
        config = types.GenerateContentConfig(
            system_instruction=persona['system'], # sets the persona as high priority prompt
            temperature = 0.7,
        )
    )

    answer = response.text

    return {
        "generator_outputs": [
            GeneratorOutput(agent_name=persona["name"], answer=answer)
        ]
    }