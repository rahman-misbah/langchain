from langchain_text_splitters import CharacterTextSplitter

from text_loader import TextLoader

loader = TextLoader("sample_md.md")
splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=20, separator="")

docs = loader.load()

# Splitting text
# chunks = splitter.split_text(docs[0].page_content)
# print("Text Splitting")
# print(type(chunks), len(chunks))
# print(type(chunks[0]), chunks[0])

# Splitting documents
chunks = splitter.split_documents(docs)

print("\n\nDocument Splitting")
print("Chunk List:", type(chunks), len(chunks))
print("Chunk Type:", type(chunks[0]))
print("Chunks:", chunks[0], chunks[1])
