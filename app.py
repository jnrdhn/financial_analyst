# app/main.py
from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session

from agent import create_financial_agent
from models import ForecastRequest, ForecastResponse
from tools import load_text_from_pdf
from db import get_db, log_request_response

app = FastAPI(title="TCS Financial Forecasting Agent")

# Create the agent once when the app starts
tcs_agent = create_financial_agent()

# Let's assume you have a way to get the text of the latest report
# This is a simplification. A real app might take a file upload or URL.

@app.post("/generate-forecast", response_model=ForecastResponse)
def generate_forecast(request: ForecastRequest, db: Session = Depends(get_db)):
    
    # Construct a detailed input prompt for the agent
    # This guides the agent on what to do with the tools and data.
    agent_input = f"""
    Analyze the financial data and qualitative information to generate a forecast for TCS.
        
    Your task is: {request.task} 
    
    Please use your tools to analyze the reports and the available earnings transcripts 
    and then provide the final JSON forecast.
    """

    # Invoke the agent
    # response = tcs_agent.invoke({"user_input": agent_input})
    response = tcs_agent.invoke({"messages": [{"role": "user", "content": agent_input}]})

    print(f"this is the response.",response)
    
    # The agent's final output is in the 'content' attribute
    final_json_output = getattr(response, "content", None)
    if final_json_output is None:
        final_json_output = {}

    # Log the interaction
    log_request_response(db, request.task, final_json_output)
    
    return final_json_output