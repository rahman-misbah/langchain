from collections.abc import Iterator

import trafilatura
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import BitsAndBytesConfig

# Load model
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype="float16", bnb_4bit_quant_type="nf4"
)

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-3B-Instruct",
    task="text-generation",
    model_kwargs={"quantization_config": quantization_config},
    pipeline_kwargs={"return_full_text": False, "max_new_tokens": 4096},
)

model = ChatHuggingFace(llm=llm)


# WebLoader
class WebLoader(BaseLoader):
    def __init__(self, urls: list[str]):
        self.urls = urls

    def lazy_load(self) -> Iterator[Document]:
        for url in self.urls:
            html = trafilatura.fetch_url(url)
            text = trafilatura.extract(html, output_format="markdown") if html else None
            if text:
                yield Document(page_content=text, metadata={"source": url})


# Prompts
analyzer_prompt = ChatPromptTemplate(
    [
        (
            "system",
            "You are a master portfolio analyzer for B.Sc students. Analyze the user's portfolio and point out strengths and weaknesses",
        ),
        ("human", "{portfolio_text}"),
    ]
)

# Parsers
str_parser = StrOutputParser()

# Test
loader = WebLoader(["https://mrahman.tech/"])
docs = loader.load()

chain = analyzer_prompt | model | str_parser
result = chain.invoke({"portfolio_text": docs[0].page_content})

print(result)
