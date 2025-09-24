# Required libraries:
# fitz (PyMuPDF): for reading text from PDF files.
# re: for using regular expressions to find text patterns.
# os: for working with files and folders.
# pandas: for displaying the extracted data in a clean table.
# typing: for clearer code using type hints.
import fitz  # PyMuPDF
import pypdf
import re
import os
from typing import List, Dict, Any, Optional
from langchain.tools import BaseTool
from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


def extract_text_from_pdf(pdf_path: str) -> str:
    """Opens a PDF file and reads all the text inside."""
    try:
        # Open the PDF and loop through each page to get text.
        doc = fitz.open(pdf_path)
        full_text = ""
        for page in doc:
            full_text += page.get_text("text")
        doc.close()
        return full_text
    except Exception as e:
        # Handle cases where the PDF can't be read.
        print(f"Error reading {pdf_path}: {e}")
        return ""


def clean_value(value: Optional[str]) -> Optional[float]:
    """Removes commas from a number string and converts it to a float."""
    if value:
        return float(value.replace(',', ''))
    return None


def extract_financial_metrics(text: str, filename: str) -> Dict[str, Any]:
    """Finds and extracts key financial numbers from the PDF's text."""

    # A dictionary to hold the data we find.
    metrics = {
        "filename": filename,
        "period_end_date": None,
        "consolidated_revenue": None,
        "standalone_revenue": None,
        "consolidated_profit_shareholders": None,
        "standalone_profit": None,
        "consolidated_eps": None,
        "standalone_eps": None,
        "interim_dividend": None,
        "special_dividend": None,
        "final_dividend": None,
    }

    # --- REGEX PATTERNS (SEARCH PATTERNS) ---
    # These patterns help us find the exact lines and numbers we need.
    date_pattern = re.compile(
        r'(?:quarter|year|nine-month period) ended (\w+\s\d{1,2},\s\d{4})')
    revenue_pattern = re.compile(r'Revenue from operations\s+([\d,]+)')
    con_profit_pattern = re.compile(r'Shareholders of the Company\s+([\d,]+)')
    std_profit_pattern = re.compile(r'PROFIT FOR THE PERIOD\s+([\d,]+)')
    eps_pattern = re.compile(
        r'Earnings per equity share:-\sBasic and diluted\s.*?([\d\.]+)')
    interim_dividend_pattern = re.compile(
        r'(?:interim|third interim) dividend of (?:INR\s*)?([\d\.]+) per equity share', re.IGNORECASE)
    special_dividend_pattern = re.compile(
        r'special dividend of (?:INR\s*)?([\d\.]+) per equity share', re.IGNORECASE)
    final_dividend_pattern = re.compile(
        r'final dividend of (?:INR\s*)?([\d\.]+) per equity share', re.IGNORECASE)

    # --- EXTRACTION LOGIC ---
    # Use the patterns to search the text and fill our metrics dictionary.

    date_match = date_pattern.search(text)
    if date_match:
        metrics["period_end_date"] = date_match.group(1)

    # Revenue and EPS lines usually appear twice (consolidated then standalone).
    revenue_matches = revenue_pattern.findall(text)
    if len(revenue_matches) >= 1:
        metrics["consolidated_revenue"] = clean_value(revenue_matches[0])
    if len(revenue_matches) >= 2:
        metrics["standalone_revenue"] = clean_value(revenue_matches[1])

    # To get profits right, split the doc into consolidated and standalone parts first.
    consolidated_text = text
    standalone_text = text
    if "Audited Standalone" in text:
        parts = re.split("Audited Standalone", text, maxsplit=1)
        if len(parts) > 1:
            consolidated_text = parts[0]
            standalone_text = "Audited Standalone" + parts[1]

    # Search for profit numbers in their respective sections.
    con_profit_match = con_profit_pattern.search(consolidated_text)
    if con_profit_match:
        metrics["consolidated_profit_shareholders"] = clean_value(
            con_profit_match.group(1))

    std_profit_match = std_profit_pattern.search(standalone_text)
    if std_profit_match:
        metrics["standalone_profit"] = clean_value(std_profit_match.group(1))

    eps_matches = eps_pattern.findall(text)
    if len(eps_matches) >= 1:
        metrics["consolidated_eps"] = clean_value(eps_matches[0])
    if len(eps_matches) >= 2:
        metrics["standalone_eps"] = clean_value(eps_matches[1])

    # Search for any announcements about dividends.
    interim_match = interim_dividend_pattern.search(text)
    if interim_match:
        metrics["interim_dividend"] = clean_value(interim_match.group(1))

    special_match = special_dividend_pattern.search(text)
    if special_match:
        metrics["special_dividend"] = clean_value(special_match.group(1))

    final_match = final_dividend_pattern.search(text)
    if final_match:
        metrics["final_dividend"] = clean_value(final_match.group(1))

    return metrics


def process_pdfs_in_batch(folder_path: str) -> List[Dict[str, Any]]:
    """Goes through a folder and runs the extraction process on every PDF."""
    all_metrics = []
    if not os.path.isdir(folder_path):
        print(f"Error: Folder not found at '{folder_path}'")
        return []

    # Sort files to process them in a consistent order.
    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(folder_path, filename)
            print(f"Processing {filename}...")
            report_text = extract_text_from_pdf(pdf_path)
            if report_text:
                metrics = extract_financial_metrics(report_text, filename)
                all_metrics.append(metrics)

    return all_metrics


def generate_text_report(data: List[Dict[str, Any]]) -> str:
    """Formats the extracted data into a readable text summary."""
    report_string = "--- Financial Metrics Summary ---\n\n"
    for item in data:
        report_string += f"\n"
        report_string += f"Report for: {item.get('filename', 'N/A')} :\n"
        report_string += f"\n"
        report_string += f"Period End Date:                 {item.get('period_end_date', 'N/A')}\n"
        report_string += f"Consolidated Revenue:            {item.get('consolidated_revenue', 'N/A')}\n"
        report_string += f"Standalone Revenue:              {item.get('standalone_revenue', 'N/A')}\n"
        report_string += f"Consolidated Profit (Shareholders): {item.get('consolidated_profit_shareholders', 'N/A')}\n"
        report_string += f"Standalone Profit:               {item.get('standalone_profit', 'N/A')}\n"
        report_string += f"Consolidated EPS:                {item.get('consolidated_eps', 'N/A')}\n"
        report_string += f"Standalone EPS:                  {item.get('standalone_eps', 'N/A')}\n"

        # Only add dividend lines if a dividend was found.
        if item.get('interim_dividend') is not None:
            report_string += f"Interim Dividend:                {item['interim_dividend']}\n"
        if item.get('special_dividend') is not None:
            report_string += f"Special Dividend:                {item['special_dividend']}\n"
        if item.get('final_dividend') is not None:
            report_string += f"Final Dividend:                  {item['final_dividend']}\n"

        report_string += "\n"

    return report_string


def load_text_from_pdf(filepath: str) -> str:
    reader = pypdf.PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# Tool 1 Definition
class FinancialDataExtractorTool(BaseTool):
    name: str = "financial_data_extractor"  # <-- ADDED : str
    description: str = """                # <-- ADDED : str
    Useful for extracting key financial metrics from all PDF reports located in a specific folder.
    The input to this tool must be a single string representing the path to the folder 
    containing the quarterly financial report PDFs.
    For example: 'app/documents'
    """

    def _run(self) -> str:
        """The method the agent will actually execute."""
        print(f"--- Agent called FinancialDataExtractorTool ---")
        try:
            # 1. Run your core logic
            extracted_data = process_pdfs_in_batch("content/reports")

            if not extracted_data:
                return "No data was extracted. Please check the folder path and PDF files."

            # 2. Generate the text summary
            text_report = generate_text_report(extracted_data)

            # 3. Return the result as a string for the agent to observe
            return text_report
        
        except Exception as e:
            # It's good practice to handle potential errors
            return f"An error occurred while processing the financial reports: {e}"

    def _arun(self, reports_folder: str):
        # LangChain requires this for async operations. If you don't need it, just raise an error.
        raise NotImplementedError("This tool does not support async execution.")






# Tool 2 Definition
class QualitativeAnalysisTool(BaseTool):
    name: str = "qualitative_analysis_tool"  # <-- ADDED : str
    description: str = """                   # <-- ADDED : str
    Performs semantic search and analysis on a collection of earnings call transcripts.
    Useful for understanding management sentiment, forward-looking statements, risks, 
    and opportunities. Input should be a specific question about the qualitative outlook.
    """
    
    _retriever = None # Class-level retriever

    def __init__(self, document_paths: list[str]):
        super().__init__()
        # This setup should be done once when the app starts
        if QualitativeAnalysisTool._retriever is None:
            self._setup_rag(document_paths)

    def _setup_rag(self, paths: list[str]):
        print("Setting up RAG pipeline...")
        documents = [load_text_from_pdf(p) for p in paths]
        full_text = "\n---\n".join(documents)
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = text_splitter.split_text(full_text)
        
        embeddings = OllamaEmbeddings(model="embeddinggemma:300m")
        vectorstore = FAISS.from_texts(texts=chunks, embedding=embeddings)
        QualitativeAnalysisTool._retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        print("RAG pipeline setup complete.")

    def _run(self, query: str) -> str:
        CHAT_MODEL = 'llama3.1:latest'
        # llm = init_chat_model(CHAT_MODEL, model_provider='ollama')
        llm = ChatOllama(model=CHAT_MODEL, temperature=0)
        
        template = """
        You are an expert financial analyst. Answer the user's question based ONLY on the 
        following context from earnings call transcripts. If the context does not contain the
        answer, state that you cannot find the information in the provided documents.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
        prompt = ChatPromptTemplate.from_template(template)

        def log_context(x):
            print("--- Retrieved Context for RAG ---")
            print(x)
            print("---------------------------------")
            return x

        # RAG Chain
        rag_chain = (
            {"context": self._retriever , "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        
        return rag_chain.invoke(query)

    def _arun(self, query: str):
        raise NotImplementedError("Async not implemented yet")
