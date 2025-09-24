# app/agent.py
from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama
# from langchain.agents import AgentExecutor, create_react_agent
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage
from tools import FinancialDataExtractorTool, QualitativeAnalysisTool
import json
from models import ForecastResponse

schema = json.dumps(ForecastResponse.model_json_schema(), indent=2)

# --- Define the Master Prompt ---
SYSTEM_PROMPT = SystemMessage(content=f"""
You are a specialized financial forecasting AI agent for Tata Consultancy Services (TCS).
Your goal is to provide a reasoned, qualitative forecast based on provided documents.

You must perform the following steps:
1.  Use the `financial_data_extractor` tool to get key metrics from the latest financial reports.
2.  Use the `qualitative_analysis_tool` to analyze earnings call transcripts. You should ask it specific questions about management's outlook, identified risks, and new opportunities.
3.  Synthesize all the gathered information (both quantitative and qualitative) into a coherent forecast.
4.  Your final output MUST be a JSON object with the below specified structure. Do not provide any text outside of the JSON object.
                              

{schema}
""")


def create_financial_agent():
    CHAT_MODEL = 'llama3.1:latest'
    llm = init_chat_model(CHAT_MODEL, model_provider='ollama', )
    # llm = ChatOllama(model=CHAT_MODEL, temperature=0)

    # --- Tool Initialization ---
    # In a real app, you'd get these paths dynamically
    transcript_paths = ["content/transcripts/transcript_2025_April.pdf",
                        "content/transcripts/transcript_2025_Jan.pdf", 
                        "content/transcripts/transcript_2025_june.pdf"]
    # NOTE: You need to download these files first!

    tools = [
            FinancialDataExtractorTool(
                description="Extracts key financial metrics from recent financial reports."),
            QualitativeAnalysisTool(document_paths=transcript_paths)
    ]

    # llm_with_tools = llm.bind_tools(tools=tools)

    # prompt = ChatPromptTemplate.from_messages([
    #     SYSTEM_PROMPT,
    #     ("human", "{user_input}")
    # ])

    # chain = prompt | llm_with_tools

    agent = create_react_agent(model=llm, tools=tools, prompt=SYSTEM_PROMPT)
    
    return agent
