import os
import uuid
import hashlib
import json
import asyncio
import google.generativeai as genai
from dotenv import load_dotenv
from typing import Union, List

load_dotenv()


class AddTableContext:

    def __init__(self, model_name="gemini-2.5-pro", api_key=None, max_tokens=4000, temperature=0.5, attempts=5):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError("Please set your GEMINI_API_KEY.")

        genai.configure(api_key=self.api_key)

        self.model = genai.GenerativeModel(model_name)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.attempts = attempts

    async def get_output(self, messages, response_format="string") -> str:
        """Send messages to Gemini and return output."""

        # Combine system + user prompts
        full_prompt = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in messages])

        response = self.model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
                response_mime_type="application/json"
                if response_format == "json_object" or response_format == "json"
                else "text/plain",
            ),
        )

        return response.text.strip()

    async def filter_individual_table_columns(self, user_question, table_schema):
        system_prompt_filter = """You are an expert data analyst AI assistant specialized in identifying relevant columns from a single table to answer user questions effectively.
The user will provide one table at a time, along with a natural language query.
Your task is to analyze the query, interpret the table schema, and select only the columns required to answer the question.
"""

        user_prompt_filter = f"""I have a table and a question. Analyze the given table schema and identify only the columns that would contribute to answering the question.

User Question : {user_question}

Table Schema : {table_schema['text_data']}

### Output format:

Database Name: Name of the database  
Table Name: Name of the table  
Table Description: How the table helps

Relevant Columns:
1. Column name : description
2. Column name : description

If not relevant, return empty string "".
"""

        messages = [
            {"role": "system", "content": system_prompt_filter},
            {"role": "user", "content": user_prompt_filter},
        ]

        final_response = ""
        for attempt in range(self.attempts):
            response = await self.get_output(messages, response_format="string")
            if response:
                final_response = response
                break

        table_schema.update({"filtered_columns": final_response})
        return table_schema

    async def filter_columns(self, user_question: str, all_tables: list, batch: int = 10):
        sub_task = []
        final_output = []

        for table in all_tables:
            if len(sub_task) <= batch:
                sub_task.append(self.filter_individual_table_columns(user_question, table))
            else:
                results = await asyncio.gather(*sub_task)
                sub_task = []
                final_output.extend(results)

        if len(sub_task):
            results = await asyncio.gather(*sub_task)
            final_output.extend(results)

        return final_output

    async def add_individual_table_context(self, table_schema, all_tables=[]):
        print("Adding Context....")

        table_description_system_prompt = """You are an expert database and business developer specializing in documentation.
Your task is to review database schemas and generate comprehensive documentation in JSON format."""

        initial_user_prompt = f"""
Please generate documentation for this schema in JSON format:

{table_schema}

Format:
{{
  "DatabaseName": "...",
  "TableSchema": "...",
  "TableName": "...",
  "TableDescription": "...",
  "Columns": [
    {{
      "name": "...",
      "type": "...",
      "description": "..."
    }}
  ],
  "AdditionalInsights": [],
  "CommonQueries": [],
  "TableRelationship": []
}}
"""

        messages = [
            {"role": "system", "content": table_description_system_prompt},
            {"role": "user", "content": initial_user_prompt},
        ]

        final_response = ""
        for attempt in range(self.attempts):
            response = await self.get_output(messages, response_format="json")
            if response:
                final_response = response
                break

        try:
            return json.loads(final_response)
        except Exception as e:
            return {"error": str(e), "raw_output": final_response}

    async def process_all_schema(self, filtred_data, common_cols, batch=10):
        tables = [
            i[1].reset_index(drop=True).to_markdown()
            for i in filtred_data.groupby(["table_catalog", "table_schema", "table_name"])
        ]

        sub_task = []
        final_output = []

        for task in range(len(tables)):
            if len(sub_task) <= batch:
                sub_task.append(self.add_individual_table_context(tables[task]))
            else:
                results = await asyncio.gather(*sub_task)
                sub_task = []
                final_output.extend(results)

        if len(sub_task):
            results = await asyncio.gather(*sub_task)
            final_output.extend(results)

        data_points = self.__prepare_text(final_output, common_cols)
        return data_points

    def __prepare_text(self, output, common_cols):
        data_points = {}

        for sample in output:
            ids = self._deterministic_uuid(sample["DatabaseName"] + sample["TableName"])

            data_points[sample["TableName"]] = {
                "chunks": [],
                "text_data": "",
                "ids": [],
                "relationships": [],
                "common_columns": "",
            }

            base_str = f"""
Database Name: {sample['DatabaseName']}
Table Name: {sample['TableName']}
Table Description: {sample['TableDescription']}
Columns: The following columns are available in this table.
"""
            data_points[sample["TableName"]]["chunks"].append(base_str.strip())
            data_points[sample["TableName"]]["ids"].append(ids)

            col_str = ""
            columns = sample.get("Columns", "")

            for col in columns:
                col_str += f"\tname : {col['name']}\n"
                col_str += f"\ttype : {col['type']}\n"
                col_str += f"\tdescription : {col['description']}\n\n"

                col_des = f"""column name : {col['name']}
                    column type : {col['type']}
                    description : {col['description']}"""

                data_points[sample["TableName"]]["chunks"].append(col_des.strip())
                data_points[sample["TableName"]]["ids"].append(ids)

            table_relationship = "The following outlines the relationships between this table and other tables:\n"
            table_rel = sample.get("TableRelationship", "")

            data_points[sample["TableName"]]["relationships"] = table_rel

            for rels in common_cols:
                if (
                    rels["database"] == sample["DatabaseName"]
                    or rels["table_schema"] == sample["TableSchema"]
                ) and rels["table_name"] == sample["TableName"]:
                    data_points[sample["TableName"]]["common_columns"] = rels["relation"]

            for rel in table_rel:
                table_relationship += "Connected Table Name :" + rel["ConnectedTableName"] + "\n"
                table_relationship += "Shared Column Name:" + rel["SharedColumn"] + "\n"
                table_relationship += "Purpose :" + rel["Purpose"] + "\n\n"

            final_doc_str = base_str + col_str + table_relationship
            data_points[sample["TableName"]]["text_data"] = final_doc_str

        return data_points

    def _deterministic_uuid(self, content: Union[str, bytes]) -> str:
        """Creates deterministic UUID on hash value of string or byte content."""
        if isinstance(content, str):
            content_bytes = content.encode("utf-8")
        elif isinstance(content, bytes):
            content_bytes = content
        else:
            raise ValueError(f"Content type {type(content)} not supported !")

        hash_object = hashlib.sha256(content_bytes)
        hash_hex = hash_object.hexdigest()
        namespace = uuid.UUID("00000000-0000-0000-0000-000000000000")
        content_uuid = str(uuid.uuid5(namespace, hash_hex))
        return content_uuid
