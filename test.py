import re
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
    'mysql_password': urllib.parse.quote(''),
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
    You are a router. Decide if the user question requires:
    - "sql" → database query
    - "python" → data processing/analysis code
    - "both" → needs database query + Python processing
    Question: {question}
    Answer with only one word: sql, python, or both.
    """
)
route_decision = decision_prompt | llm | StrOutputParser()


# 5. Orchestration
def process_user_question(full_question, history):
    decision = route_decision.invoke({'question': full_question})
    print(f'Routing decision: {decision}')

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

    question = 'Show me survey table records'
    response = process_user_question(question, history='')
    print('\nFinal Response:\n', response)
    history.append(response)

    question = 'generate Python code to plot a bar chart on the data.'
    response = process_user_question(question, history)
    saved_code = compile(response['python'], '<string>', 'exec')
    if response['decision'] == 'python':
        exec_locals = {}
        exec(saved_code, {}, exec_locals)
    history.append(response)
