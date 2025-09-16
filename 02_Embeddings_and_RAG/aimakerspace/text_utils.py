import os
from typing import List
import PyPDF2
import pdfplumber


class TextFileLoader:
    def __init__(self, path: str, encoding: str = "utf-8"):
        self.documents = []
        self.path = path
        self.encoding = encoding

    def load(self):
        if os.path.isdir(self.path):
            self.load_directory()
        elif os.path.isfile(self.path):
            if self.path.endswith(".txt"):
                self.load_file()
            elif self.path.endswith(".pdf"):
                self.load_pdf_file()
            else:
                raise ValueError(
                    "Provided file is neither a .txt nor .pdf file."
                )
        else:
            raise ValueError(
                "Provided path is neither a valid directory nor a supported file (.txt or .pdf)."
            )

    def load_file(self):
        with open(self.path, "r", encoding=self.encoding) as f:
            self.documents.append(f.read())

    def load_pdf_file(self):
        """Load text content from a PDF file using pdfplumber for better text extraction."""
        try:
            with pdfplumber.open(self.path) as pdf:
                text_content = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_content += page_text + "\n"
                if text_content.strip():
                    self.documents.append(text_content.strip())
                else:
                    print(f"Warning: No text content found in PDF file: {self.path}")
        except Exception as e:
            print(f"Error reading PDF file {self.path}: {str(e)}")
            # Fallback to PyPDF2 if pdfplumber fails
            try:
                with open(self.path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text_content = ""
                    for page in pdf_reader.pages:
                        text_content += page.extract_text() + "\n"
                    if text_content.strip():
                        self.documents.append(text_content.strip())
                    else:
                        print(f"Warning: No text content found in PDF file: {self.path}")
            except Exception as e2:
                print(f"Error reading PDF file with PyPDF2 {self.path}: {str(e2)}")

    def load_directory(self):
        for root, _, files in os.walk(self.path):
            for file in files:
                file_path = os.path.join(root, file)
                if file.endswith(".txt"):
                    with open(file_path, "r", encoding=self.encoding) as f:
                        self.documents.append(f.read())
                elif file.endswith(".pdf"):
                    self.load_pdf_from_path(file_path)

    def load_pdf_from_path(self, pdf_path: str):
        """Load text content from a PDF file given its path."""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                text_content = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_content += page_text + "\n"
                if text_content.strip():
                    self.documents.append(text_content.strip())
                else:
                    print(f"Warning: No text content found in PDF file: {pdf_path}")
        except Exception as e:
            print(f"Error reading PDF file {pdf_path}: {str(e)}")
            # Fallback to PyPDF2 if pdfplumber fails
            try:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text_content = ""
                    for page in pdf_reader.pages:
                        text_content += page.extract_text() + "\n"
                    if text_content.strip():
                        self.documents.append(text_content.strip())
                    else:
                        print(f"Warning: No text content found in PDF file: {pdf_path}")
            except Exception as e2:
                print(f"Error reading PDF file with PyPDF2 {pdf_path}: {str(e2)}")

    def load_documents(self):
        self.load()
        return self.documents


class CharacterTextSplitter:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        assert (
            chunk_size > chunk_overlap
        ), "Chunk size must be greater than chunk overlap"

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> List[str]:
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunks.append(text[i : i + self.chunk_size])
        return chunks

    def split_texts(self, texts: List[str]) -> List[str]:
        chunks = []
        for text in texts:
            chunks.extend(self.split(text))
        return chunks


if __name__ == "__main__":
    loader = TextFileLoader("data/KingLear.txt")
    loader.load()
    splitter = CharacterTextSplitter()
    chunks = splitter.split_texts(loader.documents)
    print(len(chunks))
    print(chunks[0])
    print("--------")
    print(chunks[1])
    print("--------")
    print(chunks[-2])
    print("--------")
    print(chunks[-1])
