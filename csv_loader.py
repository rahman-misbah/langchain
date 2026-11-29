import csv
from collections.abc import Iterator
from pathlib import Path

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


# CSVLoader
class CSVLoader(BaseLoader):
    def __init__(
        self,
        file_path: str | Path,
        content_columns: tuple[str, ...] | None = None,
        metadata_columns: tuple[str, ...] = (),
        encoding: str = "utf-8",
    ):
        self.file_path = str(file_path)
        self.content_columns = content_columns
        self.metadata_columns = tuple(metadata_columns)
        self.encoding = encoding

    def lazy_load(self) -> Iterator[Document]:
        with open(self.file_path, newline="", encoding=self.encoding) as f:
            for i, row in enumerate(csv.DictReader(f)):
                cols = self.content_columns or [
                    c for c in row if c not in self.metadata_columns
                ]
                text = "\n".join(f"{c}: {row[c]}" for c in cols)
                meta = {"source": {self.file_path}, "row": i}
                meta |= {c: row[c] for c in self.metadata_columns}
                yield Document(page_content=text, metadata=meta)


# Prompt
analyzer_template = ChatPromptTemplate(
    [
        (
            "system",
            "You are an expert CSV analyzer. Your job is to extract insights from the rows given to you",
        ),
        ("human", "CSV Row(s):\n{csv_text}"),
    ]
)

# Parser
str_parser = StrOutputParser()

# Test
loader = CSVLoader("sample_csv.csv", metadata_columns=["id", "category"])
docs = loader.load()

chain = analyzer_template | model | str_parser
result = chain.invoke({"csv_text": docs[0].page_content})

print(docs[0])
print(result)
