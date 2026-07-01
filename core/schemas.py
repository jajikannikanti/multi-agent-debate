from pydantic import BaseModel, field_validator

class AnswerScore(BaseModel):
    agent_name : str
    accuracy : int          # 0 to 100
    completeness : int      # 0 to 100
    reasoning_quality : int # 0 to 100
    overall_score : float   # computed average 
    reasoning : str         # explains why it gave the particular score

    @field_validator("accuracy", "completeness","reasoning_quality")
    @classmethod # class method becoz pydantic handles all the data before creating an object
    def must_be_0_to_100(cls, v):
        if not (0 <= v <= 100):
            raise ValueError(f"Score {v} out of range. Must be 0-100.")
        return v

class CriticOutput(BaseModel):
    scores : list[AnswerScore] # list of all the answer scores from all agents
    best_agent : str # the agent which won this debate round
    synthesis_notes : str # the critic outputs advice on what parts to taken from each other to get a better answer,
    # like even if for example agent1 won, there might be points worth taking from other agents response

# this whole part (code) is necessary becoz the llm might not output the results that meets our expected version
# we have critic_output field in debatestate of state.py file, in that part llm might output a different, invalid JSON schema
# so, pydantic basically forces llm to ouput the response in above format so that langgraph wont crash due to poorly formatted response
# and we use this pydantic mostly when we are not outputting llm's response directly to user, but we are passing to a node