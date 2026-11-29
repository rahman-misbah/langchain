from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

Loader = Callable[[Path], Iterator[Document]]


class TextLoader(BaseLoader):
    def __init__(
        self, file_path: str | Path, encoding: str = "utf-8", errors: str = "strict"
    ):
        self.file_path = str(file_path)
        self.encoding = encoding
        self.errors = errors

    def lazy_load(self):
        with open(self.file_path, encoding=self.encoding, errors=self.errors) as f:
            text = f.read()
        yield Document(page_content=text, metadata={"source": self.file_path})


class DirectoryLoader(BaseLoader):
    def __init__(
        self,
        dir_path: str | Path,
        loaders: dict[str | Path, Loader],
        glob: str = "**/*",
        exclude: Iterable[str] = (),
    ) -> None:
        self.dir_path = Path(dir_path)
        self.glob = glob
        self.exclude = tuple(exclude)
        self.loaders = loaders

    def _iter_files(self) -> Iterator[Path]:
        for file in sorted(self.dir_path.glob(self.glob)):
            # Skip folders
            if not file.is_file():
                continue

            rel_file = file.relative_to(self.dir_path)  # file relative to self.dir_path

            # Skip hidden files
            if any(part.startswith(".") for part in rel_file.parts):
                continue

            # Skip exluded files
            if any(rel_file.match(pattern) for pattern in self.exclude):
                continue

            # Skip files that don't have a parser
            if rel_file.suffix not in self.loaders:
                continue

            yield file

    def lazy_load(self):
        for file in self._iter_files():
            loader = self.loaders[file.suffix](file)

            yield from loader.lazy_load()


# Test
loaders_dict = {".txt": TextLoader, ".pdf": PyMuPDF4LLMLoader}
dir_loader = DirectoryLoader("test_dir", loaders_dict)

docs = dir_loader.load()

print(len(docs))

for doc in docs:
    print(f"{type(doc)}, {doc.metadata}")
