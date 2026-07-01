from langgraph.graph import StateGraph, END
from langgraph.types import Send
from langgraph.checkpoint.memory import InMemorySaver
from core.state import DebateState, GeneratorOutput
from agents.generators import run_generator
from agents.critic import run_critic
from agents.synthesizer import run_synthesizer

CONFIDENCE_THRESHOLD = 70.0

def fan_out_to_generators(state : DebateState):
    """
    Return a list of Send objects - one per generator.
    LangGraph executes all three in parallel.
    """
    return [
        Send("generator_node", {
            "question" : state["question"],
            "persona_key" : "detail_agent"
        }),
        Send("generator_node",{
            "question" : state["question"],
            "persona_key" : "concise_agent"
        }),
        Send("generator_node", {
            "question": state["question"],
            "persona_key": "devils_advocate_agent"
        }),
    ]
# send intializes multiple agents and runs them parellely without waiting for others(Same as threads and processes)

def critic_node(state : DebateState):
    return run_critic(state)

def check_confidence(state : DebateState):
    """
    Conditional edge. Checks if any answer scored above the threshold.
    Returns the name of the next node to go to.
    """
    scores = state['critic_output']['scores']
    best_score = max(s['overall_score'] for s in scores)
    if best_score >= CONFIDENCE_THRESHOLD:
        return "synthesize"
    else :
        return "human_input"

def human_input_node(state : DebateState):
    """
    Real Human-In-The-Loop. Blocks and waits for human input.
    In LangGraph this uses interrupt() under the hood when
    combined with a checkpointer.
    """
    print(f"\n No answer passed the confidence threshold.")
    print(f"Question was : {state['question']}")
    print("Critic scores : ")
    for s in state['critic_output']['scores']:
        print(f" {s['agent_name']} : {s['overall_score']:.1f}")
    print("\nPlease provide guidance for a better answer.")
    human_answer = input("> ")
    return {
        'needs_human' : True,
        'human_input' : human_answer,
        'final_answer' : f"[Human_assisted_answer] : {human_answer}"
    }

def synthesize_node(state : DebateState) -> dict:
    return run_synthesizer(state)

def build_graph():
    builder = StateGraph(DebateState)

    # add nodes
    builder.add_node("generator_node",run_generator)
    builder.add_node("critic_node", critic_node)
    builder.add_node("synthesize",synthesize_node)
    builder.add_node("human_input",human_input_node)

    # Entry point: fan out using Send API
    builder.add_conditional_edges(
        "__start__",
        fan_out_to_generators,
        ["generator_node"]
    )

    # after generator node, go to critic
    # operator.add compiles all the answers by 3 llms 
    # operator.add means langgraph knows to wait for all 3 before proceeding
    builder.add_edge("generator_node", "critic_node")

    builder.add_conditional_edges(
        "critic_node",
        check_confidence,
        {
            "synthesize" : "synthesize",
            "human_input" : "human_input"
        }
    )

    builder.add_edge("synthesize",END)
    builder.add_edge("human_input",END)

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)