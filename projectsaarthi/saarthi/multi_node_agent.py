from typing import TypedDict
from click import prompt
from contracts import EvaluationResult
from langgraph.graph import StateGraph, START, END
from llm_gateway import call_llm_result

# 1. Define shared State
class AgentState(TypedDict):
    objective: str
    plan: str

    response: str
    evaluation: str
    planning_complete: bool
    reasoning_complete: bool
    evaluation_complete: bool
    reasoning_attempts: int
    max_reasoning_attempts: int
    quality_score: float
    quality_threshold: float
    quality_accepted: bool

    improvement_attempts: int
    max_improvement_attempts: int
    best_response: str
    best_quality_score: float
    best_evaluation: str


# 2. Planning nodeok
def planning_node(state: AgentState):
    print("Executing planning node...")

    prompt = f"""
    Objective: {state['objective']}

    You are a planning agent, not an execution agent.

    Create a concise execution strategy.

    Rules:
    - Maximum 5 steps.
    - Maximum 100 words.
    - Do not execute the objective.
    - Do not generate the final deliverable.
    - Return only the execution plan.
    """

    result = call_llm_result(prompt, max_tokens=500)

    return {
        "plan": result.content,
        "planning_complete": result.is_complete
    }
# 3. Reasoning node
def reasoning_node(state: AgentState):
    print("Executing reasoning node...")

    prompt = f"""
    Objective: {state['objective']}
    Plan: {state['plan']}

    Execute the plan and produce the requested deliverable.
    """

    attempt = state["reasoning_attempts"]

    token_budget = 2000 + (attempt * 1000)

    print(f"Attempt: {attempt + 1}")
    print(f"Token budget: {token_budget}")

    result = call_llm_result(
        prompt,
        max_tokens=token_budget
    )

    return {
        "response": result.content,
        "reasoning_complete": result.is_complete,
        "reasoning_attempts": attempt + 1
    }
# 4. Evaluation node
def evaluation_node(state: AgentState):
    print("Executing evaluation node...")

    schema = EvaluationResult.model_json_schema()

    prompt = f"""
    Objective: {state['objective']}
    Plan: {state['plan']}
    Response: {state['response']}

    Evaluate the response against the objective.

    Return only valid JSON matching this schema:

    {schema}

    Rules:
    - Score each dimension from 0 to 100.
    - Be critical and evidence-based.
    - Maximum 3 gaps.
    - Maximum 3 recommendations.
    - Keep each recommendation concise.
    - Do not include markdown or additional commentary.
    """

    result = call_llm_result(prompt, max_tokens=1500)

    if not result.is_complete:
        return {
            "evaluation": result.content,
            "evaluation_complete": False,
            "quality_score": 0.0,
            "quality_accepted": False
        }

    try:
        evaluation = EvaluationResult.model_validate_json(
            result.content
        )

        quality_score = evaluation.overall_score
        quality_threshold = state["quality_threshold"]

        quality_accepted = quality_score >= quality_threshold

        print(f"Overall score: {quality_score}")
        print(f"Quality threshold: {quality_threshold}")
        print(f"Quality accepted: {quality_accepted}")

        evaluation_json = evaluation.model_dump_json(indent=4)

        updates = {
            "evaluation": evaluation_json,
            "evaluation_complete": True,
            "quality_score": quality_score,
            "quality_accepted": quality_accepted
        }

        if quality_score > state["best_quality_score"]:

            updates["best_response"] = state["response"]
            updates["best_quality_score"] = quality_score
            updates["best_evaluation"] = evaluation_json

            print(f"New best score: {quality_score}")

        else:
            print(
                f"Best score retained: "
                f"{state['best_quality_score']}"
            )

        return updates

    except ValueError as error:
        print(f"Evaluation validation failed: {error}")

        return {
            "evaluation": result.content,
            "evaluation_complete": False,
            "quality_score": 0.0,
            "quality_accepted": False
        }
# Improvement node
def improvement_node(state: AgentState):
    print("Executing improvement node...")

    attempt = state["improvement_attempts"] + 1

    print(f"Improvement attempt: {attempt}")

    prompt = f"""
    Objective: {state['objective']}
    Original plan: {state['plan']}
    Current response: {state['response']}
    Evaluation feedback: {state['evaluation']}

    Improve the current response using the
    evaluation feedback.

    Rules:
    - Address relevant gaps and recommendations.
    - Preserve correct and useful content.
    - Follow the original objective and constraints.
    - Do not introduce unsupported information.
    - Return only the improved deliverable.
    """

    result = call_llm_result(prompt, max_tokens=2000)

    return {
        "response": (
            result.content
            if result.is_complete
            else state["response"]
        ),
        "reasoning_complete": result.is_complete,
        "improvement_attempts": attempt,
        "evaluation_complete": False,
        "quality_score": 0.0,
        "quality_accepted": False
    }
# Finalization node
def finalization_node(state: AgentState):
    print("Executing finalization node...")

    if state["best_quality_score"] >= 0:

        print("Selecting best evaluated response")

        return {
            "response": state["best_response"],
            "evaluation": state["best_evaluation"],
            "quality_score": state["best_quality_score"],
            "evaluation_complete": True,
            "reasoning_complete": True,
            "quality_accepted": (
                state["best_quality_score"]
                >= state["quality_threshold"]
            )
        }

    print("No valid evaluated response available")

    return {
        "quality_accepted": False
    }
# Routing function
# Routing functions

def route_after_planning(state: AgentState) -> str:
    if state["planning_complete"]:
        return "reasoning"

    return "end"


def route_after_reasoning(state: AgentState) -> str:
    if state["reasoning_complete"]:
        return "evaluation"

    if state["reasoning_attempts"] < state["max_reasoning_attempts"]:
        return "retry"

    return "end"
def route_after_evaluation(state: AgentState) -> str:
    if not state["evaluation_complete"]:
        return "end"

    if state["quality_accepted"]:
        return "end"

    if state["improvement_attempts"] < state["max_improvement_attempts"]:
        return "improve"

    return "end"
# 5. Build graph
builder = StateGraph(AgentState)

builder.add_node("planning", planning_node)
builder.add_node("reasoning", reasoning_node)
builder.add_node("evaluation", evaluation_node)
builder.add_node("improvement", improvement_node)
builder.add_node("finalization", finalization_node)

# 6. Connect edges
# 6. Connect edges
builder.add_edge(START, "planning")

builder.add_conditional_edges(
    "planning",
    route_after_planning,
    {
        "reasoning": "reasoning",
        "end": END
    }
)

builder.add_conditional_edges(
    "reasoning",
    route_after_reasoning,
    {
        "evaluation": "evaluation",
        "retry": "reasoning",
        "end": END
    }
)

builder.add_conditional_edges(
    "evaluation",
    route_after_evaluation,
    {
        "improve": "improvement",
        "end": "finalization"
    }
)

builder.add_edge("improvement", "evaluation")
builder.add_edge("finalization", END)
#  7. Compile graph
agent = builder.compile()


# 8. Execute graph
if __name__ == "__main__":
    initial_state = {
        "objective": "Explain RAG in five bullet points, using a maximum of 100 words.",
        "plan": "",
        "response": "",
        "evaluation": "",

        "planning_complete": False,
        "reasoning_complete": False,
        "evaluation_complete": False,

        "reasoning_attempts": 0,
        "max_reasoning_attempts": 3,

        "quality_score": 0.0,
        "quality_threshold": 100.0,
        "quality_accepted": False,

        "improvement_attempts": 0,
        "max_improvement_attempts": 2,

        "best_response": "",
        "best_quality_score": -1.0,
        "best_evaluation": ""
    }

    result = agent.invoke(initial_state)

    for key, value in result.items():
        print(f"\n--- {key.upper()} ---")
        print(value)