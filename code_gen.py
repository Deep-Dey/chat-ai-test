import re
from langchain.agents import initialize_agent, AgentType
from langchain_experimental.tools import PythonREPLTool
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")

tools = [
    PythonREPLTool()
]

agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    # agent=AgentType.OPENAI_FUNCTIONS,
    verbose=False
)

# result = agent.invoke({"input": "Write a function to compute fibonacci(10)"})
# print(type(result), result)
# <class 'dict'> {'input': 'Write a function to compute fibonacci(10)', 'output': '55'}

prompt = "Write a function to compute fibonacci(10)"
raw = llm.predict(
    f"Write only valid Python code (no explanation) for this task:\n{prompt}"
)
print('------------------------------')
code = re.sub(r"^```[a-zA-Z]*\n?|```$", "", raw, flags=re.MULTILINE).strip()

saved_code = compile(code, "<string>", "exec")
exec_locals = {}
exec(saved_code, {}, exec_locals)

print("\n=== EXECUTION RESULT ===")
print(exec_locals.get("result"))