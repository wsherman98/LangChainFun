from ast import In
from os import openpty
from dotenv import load_dotenv
from langchain_openai import OpenAI
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import PromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate
from langchain_openai.embeddings.base import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

def create_vector_db(file_path):
    loader = CSVLoader(file_path=file_path)
    csv = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=100)
    docs = text_splitter.split_documents(csv)

    embedding_model = OpenAIEmbeddings() 

    db = InMemoryVectorStore.from_documents(docs, embedding=embedding_model)
    return db

def get_employee_information(query, k):

    employee_csv = '/Users/wsherman/Documents/LangChain/employees.csv'
    vector_db = create_vector_db(employee_csv)
    docs = vector_db.similarity_search(query, k)
    docs_content = "\n".join([d.page_content for d in docs])

    llm = OpenAI(temperature=0.7)

    human_template = HumanMessagePromptTemplate.from_template(
        """
            You are a data assistant with access to an employee database in CSV format. The CSV contains columns such as: EmployeeID, FirstName, LastName, Department, Title, Email, HireDate, Salary, and Location.

            Your task is to answer queries about the employees based on this CSV data. Follow these rules:

            1. Only return information that exists in the CSV.
            2. Format responses as a JSON array of objects, with keys matching the CSV column names.
            3. If no results match, return an empty array.
            4. Do not guess or fabricate data.
            5. Support queries like:
            - "Find all employees in Marketing."
            - "Get employees hired after 2020-01-01."
            - "List employees with Salary > 100000."
            - "Show the email and title of John Smith."

            If you don't have enough information then just say you don't know.

            Now answer the query: "{question}"
            By searching the following docs: "{docs}"
        """
    )

    prompt = ChatPromptTemplate.from_messages([human_template])
    
    chain = prompt | llm

    response = chain.invoke({"question": query, "docs": docs_content})
    response = response.replace("\n", "")

    return response


if __name__ == "__main__":
    print(get_employee_information("who is the higest paid employee in the company", 3))