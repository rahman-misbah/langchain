from operator import attrgetter
from typing import Annotated, Literal

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from pydantic import BaseModel, Field
from transformers import BitsAndBytesConfig

# Load model
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype="float16", bnb_4bit_quant_type="nf4"
)

llm = HuggingFacePipeline.from_model_id(
    model_id="microsoft/Phi-3-mini-4k-instruct",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 1024, "return_full_text": False},
    model_kwargs={"quantization_config": quantization_config},
)

model = ChatHuggingFace(llm=llm)


# Query response model
class Sentiment(BaseModel):
    sentiment: Annotated[
        Literal["positive", "negative"],
        Field(title="Sentiment", description="Sentiment of the review"),
    ]


# Parsers
sentiment_parser = PydanticOutputParser(pydantic_object=Sentiment)
str_parser = StrOutputParser()

# Attribute getter
get_sentiment = attrgetter("sentiment")

# Prompts
sentiment_template = ChatPromptTemplate(
    [
        (
            "system",
            "You are an expert sentiment analyzer. Analyze the user's review's sentiment while following these strict instructions:\n{format_instructions}",
        ),
        ("human", "{review}"),
    ],
    partial_variables={
        "format_instructions": sentiment_parser.get_format_instructions()
    },
)

positive_sentiment_template = ChatPromptTemplate(
    [
        (
            "system",
            "You are a customer experience expert. The customer has expressed positive sentiment. Write a short reply to the customer's review",
        ),
        ("human", "{review}"),
    ]
)

negative_sentiment_template = ChatPromptTemplate(
    [
        (
            "system",
            "You are a customer experience expert. The customer has expressed negative sentiment. Write a short apology and reassure the customer",
        ),
        ("human", "{review}"),
    ]
)

# Chain
positive_chain = positive_sentiment_template | model | str_parser
negative_chain = negative_sentiment_template | model | str_parser


def route(x):
    if x["sentiment"] == "positive":
        return positive_chain
    return negative_chain


chain = (
    RunnableParallel(
        {
            "sentiment": sentiment_template | model | sentiment_parser | get_sentiment,
            "review": RunnablePassthrough(),
        }
    )
    | route
)

# Test

result = chain.invoke({"review": "This phone is absolutely amazing!"})
print(result)

chain.get_graph().print_ascii()
