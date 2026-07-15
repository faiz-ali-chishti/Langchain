from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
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
    template="Answer the following question \n {question} from the following text - \n {text}.",
    input_variables=["question", "text"]
)

parser = StrOutputParser()

url = "https://www.flipkart.com/hp-14-ai-pc-intel-core-ultra-7-155h-16-gb-512-gb-ssd-windows-11-home-14-ep1151tu-14-gr1036tu-14-ep1151tu-thin-light-laptop/p/itm4c681812b88bf?pid=COMHF8G932EYZAJF&lid=LSTCOMHF8G932EYZAJF2KONCB&marketplace=FLIPKART&store=6bo%2Fb5g&srno=b_1_1&otracker=browse&fm=organic&iid=60bd2eae-8892-448f-a961-89eb914f4a68.COMHF8G932EYZAJF.SEARCH&ppt=clp&ppn=goat-sale-store&ssid=gese8cedg00000001783168077996&ov_redirect=true"

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser

print(chain.invoke({"question" : "What is the product that we are talking about?", "text" : docs[0].page_content}))

