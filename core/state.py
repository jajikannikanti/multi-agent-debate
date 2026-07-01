from typing import TypedDict, Annotated
import operator
# typeddict allows you to use specifc values with fixed data types

class GeneratorOutput(TypedDict):
    agent_name : str # the agent name that gave the response
    answer : str # the answer given by the particular agent

class DebateState(TypedDict):
    question : str
    generator_outputs: Annotated[list[GeneratorOutput], operator.add]
    # annotated with operator.add so that outputs dont override each other
    # appending to the list 
    critic_output : dict 
    # only the latest critic output is needed, previous ones are discarded 
    final_answer : str
    # the final answer is uploaded as a string so user can view
    needs_human : bool
    # Human-In-The-Loop approach, if agent is struck or human approval is needed, then used
    human_input : str
    # stores what the human typed

# debatestate is the main state here, like it is holds all the important info (multi-agent)
# GeneratorOutput is a helper class like it stores individual agent outputs