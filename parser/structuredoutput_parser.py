from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import ResponseSchema, StructuredOutputParser

load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task = "text-generation"
)

model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name = "fact_1", description = "Fact 1 of the topic"),
    ResponseSchema(name = "fact_2", description = "Fact 2 of the topic"),
    ResponseSchema(name = "fact_3", description = "Fact 3 of the topic")

]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = "Give me 3 facts about {topic} /n {format_instructions}",
    input_variables = ["topic"],
    partial_variables = {"format_instructions" : parser.get_format_instructions()}
)
# using chain method

chain = template | model | parser

result = chain.invoke({"topic": "black hole"})

print(result)

# # using invoke method
# prompt = template.invoke({"topic": "black hole"})

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)

# print(final_result)