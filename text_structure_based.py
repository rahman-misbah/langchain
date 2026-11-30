from langchain_text_splitters import RecursiveCharacterTextSplitter

from text_loader import TextLoader

loader = TextLoader("sample_md.md")
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)

docs = loader.load()
chunks = splitter.split_documents(docs)

print("Chunks:", len(chunks))
print(chunks[0], chunks[1], chunks[2])
