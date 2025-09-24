from fastapi import FastAPI
from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

app = FastAPI()
CHAT_MODEL = 'llama3.1:latest'
model = init_chat_model(CHAT_MODEL, model_provider='ollama')
@app.get("/")
async def root():
    return {"message": "Welcome to FastAPI + LangChain!"}

@app.get("/forecast")
async def complete_text(prompt: str):
    jsonParser = JsonOutputParser()
    prompt_template = PromptTemplate(template="Provide a json object with keys name, city, dob, for a fictional person", input_variables=[], output_parser=jsonParser)
    prompt_str = prompt_template.format()
    
    completion = model.invoke(prompt_str)
    content = completion.content
    if isinstance(content, list):
        content = "".join(str(item) for item in content)
    parsed = jsonParser.parse(content)
    print(parsed)
    return parsed

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


