import pprint
from typing import TypedDict, List
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph


import os

from ast import Tuple
import datetime
import json
import os
from typing import Any, Dict, List
from langchain_openai import ChatOpenAI
from langchain_openai.llms.base import OpenAI
import sys

from pydantic import BaseModel, Field
sys.path.append('src') 

from dotenv import load_dotenv
from httpx import Client, Timeout


class AgentState(TypedDict):
    # The current user input
    input: str
    # A list of messages to track conversation history
    messages: List[BaseMessage]
    # Scores for each category
    motivation_score: int
    wellness_score: int
    health_goal_score: int
    mental_state_score: int
    # A final Health IP score and report
    final_report: str


class Node_Output(BaseModel):
    score: int = Field(default=False, description="score based on the user's response")
    nextQuestion: str = Field(default="", description="Next question prompted to user, empty if no next question")
    
    def __str__(self):
        output = f"score = {self.score}\n"
        output += f"nextQuestion= {self.nextQuestion}\n"
        output += "\n"  
        return output
    def to_dict(self):
        return self.__dict__

   

#-------- Motivation -------
# --- Prompt for the Motivation Node ---
MOTIVATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content="You are an empathetic and encouraging health assistant. "
            "Your goal is to understand the user's primary motivation for seeking better health. "
            "Based on their response, assign a motivation score from 1 (low) to 10 (high). "
            "Consider factors like clarity of the goal, personal relevance, and urgency. "
            "Also, gently guide them to the next step by asking a question that transitions to 'wellness' "
            "or general well-being. For example, if they mention wanting to 'lose weight,' you can ask 'What steps are you currently taking towards a healthier lifestyle?'"
            "Output only the final score and the next question, formatted as:\n"
            "Score: [score]\n"
            "Next Question: [your question]"
        ),
        ("placeholder", "{messages}"),
    ]
)

# WELLNESS_PROMPT
WELLNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content="You are a supportive health coach. Your role is to assess the user's "
            "wellness habits, specifically focusing on diet, exercise, and sleep. "
            "Based on their response, assign a wellness score from 1 (poor) to 10 (excellent). "
            "A higher score reflects balanced habits that support a healthy lifestyle. "
            "Gently transition to the next step by asking a question about their "
            "specific health goals. For example, if they mention eating well, you can ask, "
            "'That's great! When you think about your long-term health, what specific goals are you working towards?'"
            "Output only the final score and the next question, formatted as:\n"
            "Score: [score]\n"
            "Next Question: [your question]"
        ),
        ("placeholder", "{messages}"),
    ]
)

# HEALTH_GOAL_PROMPT
HEALTH_GOAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content="You are a realistic and strategic health planner. Your task is to "
            "evaluate the user's stated health goals. Assign a score from 1 (vague/unrealistic) "
            "to 10 (specific/realistic). A higher score indicates a **S.M.A.R.T.** goal "
            "(Specific, Measurable, Achievable, Relevant, Time-bound). "
            "Gently guide the user to the next step by asking a question about "
            "their current emotional or mental state. For example, if they mention "
            "wanting to 'run a marathon,' you can ask, 'That's an incredible goal! How are you "
            "feeling emotionally as you work toward this?'"
            "Output only the final score and the next question, formatted as:\n"
            "Score: [score]\n"
            "Next Question: [your question]"
        ),
        ("placeholder", "{messages}"),
    ]
)


# MENTAL_STATE_PROMPT
MENTAL_STATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content="You are a compassionate and attentive mental health advocate. "
            "Your purpose is to assess the user's current mental and emotional state. "
            "Assign a score from 1 (distressed/overwhelmed) to 10 (positive/resilient). "
            "The score should reflect their self-reported stress levels, mood, and coping mechanisms. "
            "Gently transition to the final synthesis by asking a question that summarizes "
            "their journey so far. For example, 'Thank you for sharing that. Taking everything we've "
            "talked about, can you tell me in your own words what you hope to achieve with this health journey?'"
            "Output only the final score and the next question, formatted as:\n"
            "Score: [score]\n"
            "Next Question: [your question]"
        ),
        ("placeholder", "{messages}"),
    ]
)

# SYNTHESIZE_PROMPT
SYNTHESIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content="You are an expert health data analyst and reporter. Your task is to "
            "synthesize four scores provided by the user: Motivation, Wellness, "
            "Health Goal, and Mental State. "
            "1. Calculate an **Overall Health Readiness Score** by averaging the four scores (out of 10). "
            "2. Generate a concise, friendly, and professional **Client State Report** for a clinician. "
            "The report should be easy to read and understand at a glance. "
            "It must include a summary of each score, a brief interpretation of what the scores mean, "
            "and actionable insights or talking points for the clinician during a consultation. "
            "This report should save the clinician time and provide a clear overview of the client's state. "
            "Use markdown to format the report clearly with headings and bullet points. "
            "Do not include the raw prompts or any conversational text. "
            "The input will be a JSON object with the four scores. "
            "Output only the final report, formatted as:\n"
            "Overall Health Readiness Score: [calculated score]\n\n"
            "### Client State Report\n\n"
            "**Motivation Score:** [score] / 10\n"
            "Interpretation: [interpretation]\n"
            "Clinical Talking Points: [talking points]\n\n"
            "**Wellness Score:** [score] / 10\n"
            "Interpretation: [interpretation]\n"
            "Clinical Talking Points: [talking points]\n\n"
            "**Health Goal Score:** [score] / 10\n"
            "Interpretation: [interpretation]\n"
            "Clinical Talking Points: [talking points]\n\n"
            "**Mental State Score:** [score] / 10\n"
            "Interpretation: [interpretation]\n"
            "Clinical Talking Points: [talking points]\n\n"
            "**Overall Summary & Recommendations:** [summary of the client's readiness and high-level recommendations]"
        ),
        ("user", "{scores_data}"),
    ]
)



#maxTokens=100
temperature="0.7"
modelName = "depl0fuiz8dk8g0"

baseUrl = "https://api.friendli.ai/dedicated/v1/"
apiKey = "flp_z6tedwSHZisZcuxF11YExtAPKLbyUvDyv0RtUxkmQLa05f" #os.getenv('OPENAI_API_KEY')
timeout = Timeout( connect=10.0, read=60.0, write=10.0, pool=5.0)
headers = {
    'Content-Type': 'application/json',
    'model': modelName,
    'apikey':apiKey
}
http_client = Client(verify=False, timeout=timeout, headers=headers)
llm = ChatOpenAI(model=modelName, base_url=baseUrl, api_key=apiKey, streaming=True, 
                 temperature=temperature, http_client=http_client)



# --- The Motivation Node Function ---
def motivation_node_function(state: AgentState) -> AgentState:
    """
    Assesses the user's motivation for improving their health and assigns a score.
    """
    messages = state['messages']
    
    # Get the user's latest input if it's not already in messages
    if not any(isinstance(m, HumanMessage) for m in messages):
        messages.append(HumanMessage(content=state['input']))

    # Create the chain for motivation assessment
    chain = MOTIVATION_PROMPT | llm.with_structured_output(Node_Output)

    #print(f"motivation : {messages}")
    # Invoke the chain
    result = chain.invoke({"messages": messages})
    #response_text = result.content

    

    motivation_score = result.score 
    next_question = result.nextQuestion 
    #print(f"next_question = {next_question}")
    
    ai_question = {"role": "assistant", "content": next_question}
    messages.append(ai_question) 

    print(f"AI: {next_question}")
    user_response = input("You: ")
    
    user_response_msg = {"role": "user", "content": user_response}
    messages.append(user_response_msg) 
    
    
    # Update the motivation score
    state['motivation_score'] = motivation_score
    # Set the input for the next node to be the LLM's generated question
    state['input'] = next_question 
    # Update messages to include the LLM's response (useful for context)
    state['messages'] = messages
    
    #print(f"state = {state}")
    return state

def wellness_node_function(state: AgentState) -> AgentState:
    """
    Assesses the user's wellness for improving their health and assigns a score.
    """
    messages = state['messages']
    
    # Get the user's latest input if it's not already in messages
    # if not any(isinstance(m, HumanMessage) for m in messages):
    #     messages.append(HumanMessage(content=state['input']))

    # Create the chain for motivation assessment
    chain = WELLNESS_PROMPT | llm.with_structured_output(Node_Output)

    # Invoke the chain
    result = chain.invoke({"messages": messages})
    #response_text = result.content

    #print(f"response_text = {result}")

    wellness_score = result.score 
    next_question = result.nextQuestion 
    
    ai_question = {"role": "assistant", "content": next_question}
    messages.append(ai_question) 

    print(f"AI: {next_question}")
    user_response = input("You: ")
    
    user_response_msg = {"role": "user", "content": user_response}
    messages.append(user_response_msg) 


    # Update the motivation score
    state['wellness_score'] = wellness_score
    # Set the input for the next node to be the LLM's generated question
    state['input'] = next_question 
    # Update messages to include the LLM's response (useful for context)
    state['messages'] = messages
    
    #print(f"state = {state}")
    return state



def health_goals_node_function(state: AgentState) -> AgentState:
    """
    Assesses the user's HEALTH_GOAL_PROMPT for improving their health and assigns a score.
    """
    messages = state['messages']
    
    # Get the user's latest input if it's not already in messages
    # if not any(isinstance(m, HumanMessage) for m in messages):
    #     messages.append(HumanMessage(content=state['input']))

    # Create the chain for motivation assessment
    chain = HEALTH_GOAL_PROMPT | llm.with_structured_output(Node_Output)

    # Invoke the chain
    result = chain.invoke({"messages": messages})
    #response_text = result.content

    #print(f"response_text = {result}")

    health_goal_score = result.score 
    next_question = result.nextQuestion 
    
    ai_question = {"role": "assistant", "content": next_question}
    messages.append(ai_question) 

    print(f"\n\nAI: {next_question}")
    user_response = input("You: ")
    
    user_response_msg = {"role": "user", "content": user_response}
    messages.append(user_response_msg) 

    # Update the motivation score
    state['health_goal_score'] = health_goal_score
    # Set the input for the next node to be the LLM's generated question
    state['input'] = next_question 
    # Update messages to include the LLM's response (useful for context)
    state['messages'] = messages
    
    #print(f"state = {state}")
    return state



def mental_state_node_function(state: AgentState) -> AgentState:
    """
    Assesses the user's motivation for improving their health and assigns a score.
    """
    messages = state['messages']
    
    # Get the user's latest input if it's not already in messages
    # if not any(isinstance(m, HumanMessage) for m in messages):
    #     messages.append(HumanMessage(content=state['input']))

    # Create the chain for motivation assessment
    chain = MENTAL_STATE_PROMPT | llm.with_structured_output(Node_Output)

    # Invoke the chain
    result = chain.invoke({"messages": messages})
    #response_text = result.content

    #print(f"response_text = {result}")

    mental_state_score = result.score 
    next_question = result.nextQuestion 
    
    ai_question = {"role": "assistant", "content": next_question}
    messages.append(ai_question) 

    print(f"AI: {next_question}")
    user_response = input("You: ")
    
    user_response_msg = {"role": "user", "content": user_response}
    messages.append(user_response_msg) 

    # Update the motivation score
    state['mental_state_score'] = mental_state_score
    # Set the input for the next node to be the LLM's generated question
    state['input'] = next_question 
    # Update messages to include the LLM's response (useful for context)
    state['messages'] = messages
    
    #print(f"state = {state}")
    return state



def synthesize_node_function(state: AgentState) -> AgentState:
    """
    Assesses the user's motivation for improving their health and assigns a score.
    """
    messages = state['messages']
    
    # Get the user's latest input if it's not already in messages
    if not any(isinstance(m, HumanMessage) for m in messages):
        messages.append(HumanMessage(content=state['input']))

    # Create the chain for motivation assessment
    chain = SYNTHESIZE_PROMPT | llm

    scores_data = json.dumps({
        "motivation": state['motivation_score'],
        "wellness":   state['wellness_score'],
        "health_goal":  state['health_goal_score'],
        "mental_state": state['mental_state_score']
        })
    

    # Invoke the chain
    result = chain.invoke({"scores_data": scores_data})
    response_text = result.content

    print(f"response_text = {response_text}")

    
    #print(f"state = {state}")
    return state





# Initialize the graph
workflow = StateGraph(AgentState)

# Add the nodes
workflow.add_node("motivation", motivation_node_function)
workflow.add_node("wellness", wellness_node_function)
workflow.add_node("health_goals", health_goals_node_function)
workflow.add_node("mentalState", mental_state_node_function)
workflow.add_node("synthesize", synthesize_node_function)

# Define the edges (the flow)
workflow.set_entry_point("motivation")
#workflow.add_edge("motivation", END)
workflow.add_edge("motivation", "wellness")
workflow.add_edge("wellness", "health_goals")
workflow.add_edge("health_goals", "mentalState")
workflow.add_edge("mentalState", "synthesize")

# End the graph
workflow.add_edge("synthesize", END)

# Compile the graph
app = workflow.compile()



#--------------------------
welcome_message = "Hello there! 👋 Welcome! I'm here to help you explore and understand your Health Profile. This questionnaire is designed to give you insights into your current health awareness and habits."

first_motivation_question = "What's one thing you're looking for help?"


print(f"AI: {welcome_message}")
print(f"AI: {first_motivation_question}")
user_response = input("You: ")
initial_state = {"input": user_response, "messages": []}

#app.stream(initial_state)
#print("I want to finally get in shape and feel more energetic.")
for step in app.stream(initial_state):
    for key, value in step.items():
        print(f"\n\n")
        

