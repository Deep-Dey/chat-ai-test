import re
import json
import pandas as pd
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.utilities import SQLDatabase
from langchain_experimental.tools import PythonREPLTool
import urllib
import time

from dotenv import load_dotenv
from sqlalchemy import CursorResult, Engine, Row, Sequence, create_engine, text

load_dotenv()

config: dict = {
    'mysql_user': 'qubitnexus',
    'mysql_password': urllib.parse.quote('P@$$w0rd@qubitnexus'),
    'mysql_host': '18.191.239.100',
    'mysql_db': 'claim_servey_db',
}
engine: Engine = create_engine(
    f'''postgresql+psycopg2://{config['mysql_user']}:{config['mysql_password']}@{config['mysql_host']}/{config['mysql_db']}'''
)


def run_query_and_format(sql: str, db: Engine) -> pd.DataFrame:
    with db.engine.connect() as conn:
        result: CursorResult[any] = conn.execute(text(sql))
        rows: Sequence[Row] = result.fetchall()
        columns: dict = result.keys()
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def summarize_data(df: pd.DataFrame, max_rows=5) -> dict:
    if df.empty:
        return {'columns': [], 'sample_rows': [], 'row_count': 0}
    return {
        'columns': list(df.columns),
        'sample_rows': df.head(max_rows).to_dict(orient='records'),
        'row_count': len(df),
        'data_link': 'https://abc.csv'
    }


# 1. Setup LLM + Database
llm = ChatOpenAI(model='gpt-4o', temperature=0)
db = SQLDatabase(engine)
schema_info = db.get_table_info()


# 2. SQL Query Generator (returns query only)
sql_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that generates only SQL queries."),
        (
            "human",
            "Database schema:\n{schema}\n\n"
            "User question: {question}\nHistory: {history}\n\n"
            "Write ONLY the SQL query without explanation.",
        ),
    ]
)
generate_query = sql_prompt | llm | StrOutputParser()


# 3. Python Code Generator
python_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Generate Python code ONLY."),
        (
            "human",
            "User question: {question}\nHistory: {history}\n"
            "Available datasets:\n{available_data}\n"
            "Choose the right one and write Python code to process it."
            "Use the data_link to load the data which is a file instead of using some sample data."
            "If Python code is needed to process/visualize this data, output only the code and insted of showing it save it as png as the same name as the key of the dataset that is been used for visualization.",
        ),
    ]
)
generate_python_code = python_prompt | llm | StrOutputParser()

python_executor = PythonREPLTool()


# 4. Router (decide sql / python / both)
decision_prompt = PromptTemplate.from_template(
    """
    You are a strict router. Classify the user's question and estimate confidence.

    Definitions:
    - sql: The question can be answered purely with an SQL query over the database (filters, joins, aggregations, sorting, grouping, window functions).
    - python: The question requires Python code for visualization (e.g., plot/graph/chart), saving images, or analytics beyond what SQL alone provides.
    - both: The question clearly requires fetching data from the database with SQL AND then additional processing/visualization in Python.

    Guidance:
    - Prefer sql when it asks to show/list/count/filter/aggregate data from tables.
    - Prefer python when it explicitly asks to visualize/plot/graph or to perform advanced analysis.
    - Choose both only when BOTH steps are explicitly or strongly implied (e.g., "get X from the DB and then plot/analyze it").

    Output strictly as compact JSON on one line with keys: route, confidence, follow_up_question.
    - route: one of "sql", "python", "both" (lowercase)
    - confidence: a float between 0 and 1 indicating how certain you are in the chosen route
    - follow_up_question: a short clarifying question to ask the user when confidence is low

    Example:
    {{"route":"sql","confidence":0.92,"follow_up_question":"Do you want me to just retrieve the rows or also plot them?"}}

    Question: {question}
    """
)
route_decision = decision_prompt | llm | StrOutputParser()


# 5. Orchestration
def process_user_question(full_question, history, route_override: str | None = None, clarification: str | None = None):
    # If user provided clarification, append it to the question for better routing
    routed_question = (
        f"{full_question}\nClarification: {clarification}" if clarification else full_question
    )

    # Support explicit user override of route to bypass uncertainty
    if route_override in {"sql", "python", "both"}:
        decision_raw = json.dumps({
            "route": route_override,
            "confidence": 1.0,
            "follow_up_question": None,
        })
    else:
        decision_raw = route_decision.invoke({'question': routed_question})
    route = None
    confidence = 1.0
    follow_up = None
    try:
        parsed = json.loads(decision_raw)
        route = str(parsed.get('route', '')).strip().lower()
        confidence = float(parsed.get('confidence', 1.0))
        follow_up = parsed.get('follow_up_question')
    except Exception:
        # Backward compatibility: if not JSON, treat as plain route string
        route = str(decision_raw).strip().lower()
    print(f"Routing decision: route={route}, confidence={confidence:.2f}")

    # If confidence is low, return a clarification request instead of executing
    CONFIDENCE_THRESHOLD = 0.7
    if route not in {"sql", "python", "both"} or confidence < CONFIDENCE_THRESHOLD:
        return {
            'id': time.time_ns(),
            'decision': route or 'unknown',
            'question': full_question,
            'confidence': confidence,
            'needs_clarification': True,
            'follow_up': follow_up
                or 'To proceed, should I query the database (sql), generate analysis/plots (python), or do both?'
        }

    decision = route
    result = {}

    if decision == 'sql':
        sql_text = generate_query.invoke(
            {
                'schema': schema_info,
                'question': full_question,
                'history': ''.join(
                    [
                        f'''Question: {val['question']}\nAnswer: {val['answer']}\n'''
                        for val in history
                    ]
                ),
            }
        )
        print('\nGenerated SQL Query:\n', sql_text)
        sql = re.sub(r"^```[a-zA-Z]*\n?|```$", '', sql_text, flags=re.MULTILINE).strip()
        data = run_query_and_format(sql, engine)
        result = {
            'id': time.time_ns(),
            'decision': decision,
            'question': full_question,
            'answer': sql_text,
            'sql': sql,
            'data': data,
            'summary': summarize_data(data),
        }

    elif decision == 'python':
        available_data = {
            data['id']: data['summary'] for data in history if 'summary' in data
        }
        python_code = generate_python_code.invoke(
            {
                'question': full_question,
                'history': ''.join(
                    [
                        f'Question: {val['question']}\nAnswer: {val['answer']}\n'
                        for val in history
                    ]
                ),
                'available_data': available_data,
            }
        )
        print('\nGenerated Python Code:\n', python_code)
        python_script = re.sub(
            r"^```[a-zA-Z]*\n?|```$", '', python_code, flags=re.MULTILINE
        ).strip()

        # python_result = python_executor.run(python_code)
        result = {
            'id': time.time_ns(),
            'decision': decision,
            'question': full_question,
            'answer': python_code,
            'python': python_script,
            # 'output': python_result
        }

    elif decision == 'both':
        pass
        # sql_text = generate_query.invoke(
        #     {
        #         "schema": schema_info,
        #         "question": full_question,
        #         "history": "".join(
        #             [
        #                 f"Question: {val['question']}\nAnswer: {val['answer']}\n"
        #                 for val in history
        #             ]
        #         ),
        #     }
        # )
        # print("\nGenerated SQL Query:\n", sql_text)

        # # You can execute sql_text yourself with db.run(sql_text)
        # sql_result = "<your execution here>"

        # python_code = generate_python_code.invoke(
        #     {"question": full_question, "history": history, "data": sql_result}
        # )
        # print("\nGenerated Python Code:\n", python_code)

        # python_result = python_executor.run(python_code)

        # result = {"sql": sql_text, "python": python_code, "output": python_result}

    return result


if __name__ == '__main__':
    history = []

    # question = 'plot a bar graph on the servay data'
    # response = process_user_question(question, history='')
    # print('\nFinal Response:\n', response)
    # history.append(response)

    question = 'Customers'
    response = process_user_question(question, history='')
    # If router is uncertain, ask user and proceed based on answer
    if isinstance(response, dict) and response.get('needs_clarification'):
        prompt = response.get('follow_up') or 'Please clarify your intent'
        user_input = input(f"{prompt} (type sql/python/both or free-text clarification): ")
        choice = user_input.strip().lower()
        if choice in {"sql", "python", "both"}:
            response = process_user_question(question, history='', route_override=choice)
        else:
            response = process_user_question(question, history='', clarification=user_input)
    print('\nFinal Response:\n', response)
    history.append(response)

    question = 'Generate code to make a bar chart for the property claims data'
    response = process_user_question(question, history)
#     saved_code = compile(response['python'], '<string>', 'exec')
#     if response['decision'] == 'python':
#         exec_locals = {}
#         exec(saved_code, {}, exec_locals)
#     history.append(response)
