from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel


load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task = "text-generation"
)

model1 = ChatHuggingFace(llm=llm)


llm1= HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task = "text-generation"
)

model2 = ChatHuggingFace(llm=llm1)

prompt1 = PromptTemplate(
    template = "Generate short and simple notes from the following text \n {topic}.",
    input_variables = ["topic"]
)

prompt2 = PromptTemplate(
    template = "Generate 5 short question and answers from the following text \n {topic}.",
    input_variables = ["topic"]
)

prompt3 = PromptTemplate(
    template = "Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz ->  {quiz}.",
    input_variables = ["notes", "quiz"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "notes": prompt1 | model1 | parser,
    "quiz": prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain 

text = """Machine Learning Paragraph:

Machine learning is a branch of artificial intelligence (AI) that enables computers to learn from data and improve their performance without being explicitly programmed. It uses algorithms to identify patterns, make predictions, and solve problems based on past experiences. Machine learning is widely used in applications such as recommendation systems, speech recognition, image classification, fraud detection, and self-driving cars. There are three main types of machine learning: supervised learning, unsupervised learning, and reinforcement learning. As technology advances, machine learning continues to play a vital role in improving efficiency, automation, and decision-making across various industries, making it one of the most important fields in modern computer science.
"""
result = chain.invoke({"topic": text})

print(result)

chain.get_graph().print_ascii()

 
