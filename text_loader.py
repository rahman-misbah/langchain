from collections.abc import Iterator
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from transformers import BitsAndBytesConfig

load_dotenv()

# Load model
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype="float16", bnb_4bit_quant_type="nf4"
)

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    model_kwargs={"quantization_config": quantization_config},
    pipeline_kwargs={"return_full_text": False},
)

model = ChatHuggingFace(llm=llm)

# Setup other entities
str_parser = StrOutputParser()

prompt_template = ChatPromptTemplate(
    [("human", "Generate a summary of the following text:\n{text}")]
)


# TextLoader
class TextLoader(BaseLoader):
    def __init__(
        self, file_path: str | Path, encoding: str = "utf-8", errors: str = "strict"
    ) -> None:
        self.file_path = str(file_path)
        self.encoding = encoding
        self.errors = errors

    def lazy_load(self) -> Iterator[Document]:
        with open(self.file_path, encoding=self.encoding, errors=self.errors) as f:
            text = f.read()

        yield Document(page_content=text, metadata={"source": self.file_path})


# Test
loader = TextLoader("sample_text.txt")
docs = loader.load()

chain = prompt_template | model | str_parser
result = chain.invoke({"text": docs[0].page_content})

print(result)
