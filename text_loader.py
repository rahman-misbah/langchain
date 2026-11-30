from collections.abc import Iterator
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class TextLoader(BaseLoader):
    def __init__(
        self, file_path: str | Path, encoding: str = "utf-8", errors: str = "strict"
    ) -> None:
        self.file_path = Path(file_path)
        self.encoding = str(encoding)
        self.errors = str(errors)

    def lazy_load(self) -> Iterator[Document]:
        with open(self.file_path, encoding=self.encoding, errors=self.errors) as f:
            text = f.read()
        yield Document(page_content=text, metadata={"source": str(self.file_path)})
