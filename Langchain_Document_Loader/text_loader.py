from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task = "text-generation"
)

model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template="Write a summary for the following poem - \n {poem}.",
    input_variables=["poem"]
)

parser = StrOutputParser()

loader = TextLoader("D:\programming\python programming\Langchain\Langchain_runnables\Langchain_Document_Loader\cricket.txt", encoding="utf-8")

docs = loader.load()

print(type(docs))

print(len(docs))

print(type(docs[0]))

chain = prompt | model | parser

print(chain.invoke({"poem" : docs[0].page_content}))