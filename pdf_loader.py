from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from transformers import BitsAndBytesConfig

# Load Model
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype="float16", bnb_4bit_quant_type="nf4"
)

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-3B-Instruct",
    task="text-generation",
    model_kwargs={"quantization_config": quantization_config},
    pipeline_kwargs={"return_full_text": False},
)

model = ChatHuggingFace(llm=llm)

# Setup other entities
loader = PyMuPDF4LLMLoader("sample_pdf.pdf")
str_parser = StrOutputParser()
template = ChatPromptTemplate(
    [("system", "Generate a summary of the user's message"), ("human", "{text}")]
)

# Test
docs = loader.load()
text = "\n\n".join([doc.page_content for doc in docs])

chain = template | model | str_parser

print(chain.invoke({"text": text}))
