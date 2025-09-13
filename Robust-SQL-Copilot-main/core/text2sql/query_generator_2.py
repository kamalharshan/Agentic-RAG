import sys
sys.dont_write_bytecode = True

import os
import logging
import asyncio
import nest_asyncio
import pandas as pd
from typing import List
from pydantic import BaseModel, Field
from difflib import get_close_matches
import google.generativeai as genai
from core.text2sql.sql_connectors import SQLConnector
from core.text2sql.vectorestores import QdrantVectorStore
from core.text2sql.add_context import AddTableContext
from core.text2sql.text_splitter import Schema2Chunks

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

nest_asyncio.apply()

# ----------------- Pydantic Models -----------------
class SQLqueryFormat(BaseModel):
    requirements: str = Field(description="Describe the user requirements in detail")
    step_by_step_plan: str = Field(description="Step by step plan with relevant tables to generate SQL or fix errors")
    query_type: str = Field(description="The type of SQL query", examples=["intermediate_query", "final_query", "explanation"])
    list_of_intermediate_query: List[str] = Field(description="One or more intermediate queries")
    final_query: str = Field(description="Accurate query to answer the question, or empty string")
    explanation: str = Field(description="Explain if schema is insufficient to answer")


class SQLColumnValue(BaseModel):
    column: str = Field(description="The column name from the SQL query")
    value: List[str] = Field(description="The values from the user question for the WHERE clause")


class ColumnAndValue(BaseModel):
    column_and_values: List[SQLColumnValue] = Field(description="Columns and their categorical values (ignore dates)")


# Example SQL syntax reference
example_syntax = {
    "MySQL": "SELECT column_name FROM database_name.table_name WHERE condition;\n",
    "PostgreSQL": 'SELECT column_name FROM "schema_name"."table_name" WHERE condition;\nSELECT DISTINCT column_name FROM "schema_name"."table_name";\n',
    "Snowflake": "SELECT column_name FROM schema_name.table_name WHERE condition;\n",
    "SQL Server": "SELECT column_name FROM schema_name.table_name WHERE condition;\n",
}

# ----------------- Main Class -----------------
class Text2SQL(QdrantVectorStore, SQLConnector, AddTableContext, Schema2Chunks):
    def __init__(
        self,
        model_name="gemini-2.5-pro",
        api_key=None,
        db_type=None,
        host=None,
        port=None,
        username=None,
        password=None,
        database=None,
        db_location=None,
        db_url="http://qdrant:6333",
        dense_model="sentence-transformers/all-MiniLM-L6-v2",
        sparse_model="prithivida/Splade_PP_en_v1",
        hybrid=True,
        override_existing_index=False,
        max_attempts=5,
        add_additional_context=True,
    ) -> None:

        self.api_key = os.getenv("GEMINI_API_KEY") or api_key
        if not self.api_key:
            raise ValueError("Please set your GEMINI_API_KEY")

        genai.configure(api_key=self.api_key)

        # Initialize Qdrant Vector Store
        self.collection_name = f"{self._deterministic_uuid(content=f'{host,port,username,password,database}')}_collection"
        if not db_url:
            db_location = self._deterministic_uuid(content=f"{host,port,username,password,database}")
            QdrantVectorStore.__init__(self, db_location=db_location, collection_name=self.collection_name,
                                       dense_model=dense_model, sparse_model=sparse_model, hybird=hybrid)
        else:
            QdrantVectorStore.__init__(self, url=db_url, collection_name=self.collection_name,
                                       dense_model=dense_model, sparse_model=sparse_model, hybird=hybrid)

        # Initialize SQL connector
        SQLConnector.__init__(self, db_type, host, port, username, password, database)

        # Context + schema handling
        AddTableContext.__init__(self, model_name, api_key=self.api_key)
        Schema2Chunks.__init__(self, model_name)

        self.model_name = model_name
        self.max_attempts = max_attempts
        self.override_existing_index = override_existing_index
        self.add_additional_context = add_additional_context

        self.db_type, self.host, self.port, self.username, self.password, self.database = (
            db_type,
            host,
            port,
            username,
            password,
            database,
        )

        self.model = genai.GenerativeModel(model_name)

        self.__connect_to_db()

    def __connect_to_db(self):
        logging.info("Connecting to database...")
        func_name = f"connect_to_{self.db_type}"
        func = getattr(self, func_name)
        func(self.host, self.port, self.username, self.password, self.database)

        if (not self.client_qdrant.collection_exists(self.collection_name)
            or self.client_qdrant.count(self.collection_name).count == 0
            or self.override_existing_index):

            filtred_data = self.schema_description
            common_cols = self.extract_table_relationships(filtred_data)

            if self.add_additional_context:
                documents, ids, metadata = [], [], []
                data_points = asyncio.run(self.process_all_schema(filtred_data, common_cols))

                for key in data_points.keys():
                    documents.extend(data_points[key]["chunks"])
                    metadata.extend(
                        [
                            {
                                "table_id": data_points[key]["ids"][0],
                                "text_data": data_points[key]["text_data"],
                                "relationships": data_points[key]["relationships"],
                                "common_columns": data_points[key]["common_columns"],
                            }
                        ]
                        * len(data_points[key]["chunks"])
                    )

                logging.info("Adding schema details to VectorDB...")
            else:
                ids = []
                schemas = self.schema_data_to_train.to_dict(orient="records")
                documents, metadata = self.split_text(schemas, common_cols)
                logging.info("Adding schema details to VectorDB...")

            return self.add_documents_to_schema_details(documents, ids, metadata)

    # ---------------- Gemini Query ----------------
    def TextAgent(self, messages, format_model):
        """Call Gemini and validate response with Pydantic model"""
        full_prompt = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in messages])

        response = self.model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0,
                max_output_tokens=4000,
                response_mime_type="application/json",
            ),
        )

        try:
            data = format_model.model_validate_json(response.text)
            return data.model_dump()
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return {"error": str(e), "raw_output": response.text}

    # ---------------- SQL Helpers ----------------
    def execute_inertmediate_query(self, user_question, sub_query):
        intermediate_results = "Below are the outputs of intermediate queries.\n\n"

        try:
            df = self.run_sql_query(sub_query)
            if df.shape[0] >= 50:
                try:
                    messages = [
                        {"role": "system", "content": "You are a helpful assistant"},
                        {"role": "user", "content": self.prepare_user_prompt_to_get_column_and_value(user_question, sub_query)},
                    ]
                    col_val = self.TextAgent(messages, ColumnAndValue)
                    df = self.reorder_dataframe(df, col_val)
                except Exception as e:
                    logger.error(f"Error reordering df: {str(e)}")

            intermediate_results += f"Intermediate Query : {sub_query}\n"
            intermediate_results += "Output :\n" + df.iloc[:50, :].to_markdown()
            intermediate_results += "\n\n******************************************\n\n"

        except Exception as e:
            intermediate_results = f"SQL execution error: {e}"
        return intermediate_results

    def prepare_user_prompt_to_get_column_and_value(self, query, sql_query):
        return (
            "You are given a user question and an intermediate SQL query. "
            "Extract the column name from the SQL query and the value from the question.\n\n"
            f"User Question: {query}\n\nIntermediate Query: {sql_query}"
        )

    def reorder_dataframe(self, df, column_and_values):
        print("************************ Re-ordering ***********************************")
        final_df = []
        for i in column_and_values.get("column_and_values", []):
            column = i["column"]
            if column in df.columns:
                closest_matchs = []
                for value in i["value"]:
                    standardized_value = value.replace("_", " ").title()
                    closest_match = get_close_matches(standardized_value, df[column], n=1, cutoff=0.6)
                    if closest_match:
                        closest_matchs.append(closest_match[0])

                if closest_matchs:
                    filtred_df = df[df[column].isin(closest_matchs)].iloc[:5, :]
                    final_df.append(filtred_df)

        if final_df:
            reordered_df = pd.concat(final_df + [df]).reset_index(drop=True)
            return reordered_df.iloc[: len(df), :]
        return df

    def get_sql_query_type(self, query):
        query = query.strip().lower()
        if query.startswith(("select", "with", "(select")):
            return "SELECT"
        elif query.startswith("insert"):
            return "INSERT"
        elif query.startswith("update"):
            return "UPDATE"
        elif query.startswith("delete"):
            return "DELETE"
        elif query.startswith("create"):
            return "CREATE"
        elif query.startswith("drop"):
            return "DROP"
        return "UNKNOWN"
