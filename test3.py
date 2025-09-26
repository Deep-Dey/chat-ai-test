from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool
import pandas as pd
import sqlite3

# ===== Setup =====
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Memory (per session)
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# ===== File Handler =====
class FileManager:
    def __init__(self):
        self.file_data = None
        self.file_type = None

    def load_file(self, file_path: str):
        if file_path.endswith(".csv"):
            self.file_data = pd.read_csv(file_path)
            self.file_type = "csv"
        elif file_path.endswith(".xlsx") or file_path.endswith(".xls"):
            xl = pd.ExcelFile(file_path)
            if len(xl.sheet_names) > 1:
                return f"Multiple sheets found: {xl.sheet_names}. Please specify a sheet."
            else:
                self.file_data = xl.parse(xl.sheet_names[0])
                self.file_type = "excel"
        else:
            raise ValueError("Unsupported file type")
        return f"{self.file_type} loaded with {len(self.file_data)} rows."

file_manager = FileManager()

# ===== SQL Executor =====
def execute_sql(sql: str, db_path="example.db"):
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql(sql, conn)
        return df.head().to_string()
    except Exception as e:
        return str(e)
    finally:
        conn.close()

# ===== Tools =====
tools = [
    Tool(
        name="Generate Python",
        func=lambda q: llm.predict(f"Write Python code to solve: {q}"),
        description="Use when user wants Python code."
    ),
    Tool(
        name="Generate SQL",
        func=lambda q: llm.predict(f"Write SQL query for: {q}"),
        description="Use when user wants SQL code only."
    ),
    Tool(
        name="SQL then Python",
        func=lambda q: f"SQL:\n{llm.predict(f'Write SQL query for: {q}')}\n\nPython:\n{llm.predict(f'Write Python code to process SQL result for: {q}')}",
        description="Use when user wants SQL executed then Python code."
    ),
    Tool(
        name="File Question",
        func=lambda q: llm.predict(f"File data: {file_manager.file_data.head().to_dict()}\n\nWrite Python code to solve: {q}"),
        description="Use when question is about uploaded CSV/Excel file."
    ),
    Tool(
        name="Generic Q&A",
        func=lambda q: llm.predict(q),
        description="Use when question is not related to DB or files."
    )
]

# ===== Agent =====
agent = initialize_agent(
    tools,
    llm,
    agent="chat-conversational-react-description",
    memory=memory,
    verbose=True
)

# ===== Example Chat Session =====
def chat_session():
    print("Session started. Type 'exit' to quit.")
    while True:
        q = input("You: ")
        if q.lower() == "exit":
            break
        ans = agent.run(q)
        print("Agent:", ans)

# Example usage:
file_manager.load_file("C:/Users/dibye/Downloads/customers-10000.csv")
chat_session()
