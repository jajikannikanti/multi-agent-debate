import logging
import os
from dotenv import load_dotenv
from graph.orchestrator import build_graph

load_dotenv()
logging.basicConfig(level=logging.INFO)

def run_debate(question : str):
    graph = build_graph()
    config = {"configurable" : {"thread_id" : "debate-1"}}

    initial_state = {
        "question": question,
        "generator_outputs": [],
        "critic_output": {},
        "final_answer": "",
        "needs_human": False,
        "human_input": ""
    }

    print(f"\n🎯 Question: {question}\n")
    print("Running generators in parallel...")

    result = graph.invoke(initial_state, config=config)

    print("\n" + "="*60)
    print("CRITIC SCORES:")
    for score in result["critic_output"]["scores"]:
        print(f"  {score['agent_name']}: {score['overall_score']:.1f}/100")
        print(f"    → {score['reasoning'][:100]}...")

    print("\nFINAL ANSWER:")
    print(result["final_answer"])
    print("="*60)

    return result

if __name__ == "__main__":
    # Normal test
    run_debate(
        "What are the most significant trade-offs between "
        "microservices architecture and a monolith?"
    )

    # Adversarial test — two agents will likely be wrong
    run_debate(
        "The Monty Hall problem: should you switch doors? "
        "Explain whether probability is affected by the host's action."
    )