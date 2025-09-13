import sys
sys.dont_write_bytecode = True

import os
import requests
import base64
from typing import List
from pydantic import BaseModel, Field
from concurrent.futures import ThreadPoolExecutor

import google.generativeai as genai
from google.generativeai import types

# Load API key
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    raise ValueError("Please set GEMINI_API_KEY in your environment.")
genai.configure(api_key=gemini_key)

# Initialize Gemini model
vision_model = genai.GenerativeModel("gemini-2.5-pro")

# ---------- Describe Plots Tool ----------
class DescribePlots(BaseModel):
    """
    Use this tool to get insights from visuals and store them in a text file.
    """

    reasoning: List[str] = Field(description="Why you are using this tool")
    plots_path: str = Field(..., description="A folder path that contains all the visuals")
    project_folder_path: str = Field(description="Provide the main project folder path to save the visual insights")

    def get_insights(self, plot, question):
        print("*Getting Insights From*:", plot)

        image_path = os.path.join(self.plots_path, plot)
        with open(image_path, "rb") as f:
            image_data = f.read()

        # Prepare request
        response = vision_model.generate_content(
            [
                types.Part.from_text(question),
                types.Part.from_data(mime_type="image/png", data=image_data),
            ],
            generation_config=types.GenerationConfig(
                temperature=0.4,
                max_output_tokens=2048,
            ),
        )

        insights = response.text
        return f"Plot: {plot}\nInsights:\n{insights}\n\n------------------------------------------\n\n"

    def run(self):
        question = "You are provided with a plot from a data analysis. Extract all important actionable insights that can help improve the business."
        result_text = ""

        try:
            all_plots = os.listdir(self.plots_path)

            with ThreadPoolExecutor() as executor:
                futures = [
                    executor.submit(self.get_insights, plot, question)
                    for plot in all_plots
                ]
                results = [future.result() for future in futures]

            for result in results:
                result_text += result

            with open(f"{self.project_folder_path}/visual_insights.txt", "w", encoding="utf-8") as f:
                f.write(result_text)

            return "All the visual insights are stored in visual_insights.txt file"

        except Exception as e:
            return f"An error occurred while executing: {str(e)}"


# ---------- Image Generator Tool ----------
class ImageGenerator(BaseModel):
    """
    Use this tool to create an illustration based on a description and store it in the `illustrations` folder
    """

    reasoning: List[str] = Field(description="Why you are using this tool")
    image_description: str = Field("Describe the illustration you want")
    target_folder: str = Field(description="Provide the folder path to store the images. Default folder: `illustrations`")
    file_name: str = Field(description="File name with proper extension", examples=["image.png"])

    def run(self):
        response = vision_model.generate_content(
            self.image_description,
            generation_config=types.GenerationConfig(
                temperature=0.6,
                max_output_tokens=512,
            )
        )

        # Gemini returns base64 image data in candidates[0].content.parts
        image_part = None
        for part in response.candidates[0].content.parts:
            if part.inline_data and part.inline_data.data:
                image_part = part.inline_data.data
                break

        if not image_part:
            return "Failed to generate image."

        image_bytes = base64.b64decode(image_part)

        os.makedirs(self.target_folder, exist_ok=True)
        file_path = os.path.join(self.target_folder, self.file_name)

        with open(file_path, "wb") as f:
            f.write(image_bytes)

        return file_path
