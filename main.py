from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

def generate_list(tv_show):
    llm = OpenAI(temperature=0.7)

    promt_template_name = PromptTemplate(
        input_variables=['tv_show'],
        template = "rank {tv_show} characters by sexiness"
    )

    parser = StrOutputParser()

    chain = promt_template_name | llm | parser

    response = chain.invoke({"tv_show": tv_show})

    return response

if __name__ == "__main__":
    print(generate_list('demon slayer'))